"""Admin page (administrators only; everyone else never sees the entry, and the API answers 403 regardless):
server health, the offline retrieval evaluation, and the index reconcile."""
import streamlit as st

from copilot.ui import state
from copilot.ui.api_client import ApiClientError
from copilot.ui.render import evaluation_rows, md_escape
from copilot.ui.widgets import show_error

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


def render(config, client, who) -> None:
    st.subheader("Administration")
    if who.role != "admin":                                  # never reached through the menu; also guards a stale page value
        st.error("Only administrators can use this page.")
        return
    for kind, text in state.pop_flash():
        getattr(st, kind, st.info)(text)
    _health(client)
    st.divider()
    _evaluation(client)
    st.divider()
    _reconcile(client)


def _health(client) -> None:
    st.markdown("#### Server health")
    try:
        h = client.health()
    except ApiClientError as exc:
        show_error(exc, context="Health could not be read")
        return
    st.dataframe([{"item": k, "value": "-" if v is None else str(v)} for k, v in h.items()], hide_index=True, width="stretch")
    if not h.get("gemini_key_configured"):
        st.warning("No Gemini key is configured on the server: chat will fail. (Only a yes/no is shown; the key itself never leaves the server.)")


def _evaluation(client) -> None:
    st.markdown("#### Retrieval evaluation (offline, no AI model calls)")
    st.caption("Compares dense, keyword, hybrid and hybrid+rerank search on the sample documents in an isolated copy. "
               "Takes about a minute with the real models. The sample documents and questions are written by the project author, "
               "so the absolute numbers are optimistic; compare the modes with each other.")
    modes = st.multiselect("Modes", MODES, default=list(MODES), key="eval-modes")
    if st.button("Run evaluation", key="eval-run", disabled=not modes):
        try:
            with st.spinner("Running the evaluation..."):
                result = client.run_evaluation(list(modes))
        except ApiClientError as exc:
            show_error(exc, context="The evaluation did not run")
        else:
            st.session_state["eval-result"] = result
    result = st.session_state.get("eval-result")
    if result:
        left, right, third = st.columns(3)
        left.metric("Questions", result.get("n_questions"))
        right.metric("Access leaks", result.get("acl_leaks"))
        third.metric("Seconds", result.get("runtime_s"))
        st.dataframe(evaluation_rows(result.get("modes", {})), hide_index=True, width="stretch")
        files = result.get("report_files") or []
        if files:
            st.caption("Reports written on the server: " + ", ".join(f"`{md_escape(f)}`" for f in files))
        if result.get("note"):
            st.caption(md_escape(result["note"]))


def _reconcile(client) -> None:
    st.markdown("#### Search index repair")
    st.caption("Compares the vector index with the database and repairs differences. Safe to run at any time.")
    if st.button("Check and repair index", key="reconcile-run"):
        try:
            report = client.reconcile()
        except ApiClientError as exc:
            show_error(exc, context="The check did not run")
            return
        st.session_state["reconcile-result"] = report
    report = st.session_state.get("reconcile-result")
    if report:
        clean = not (report.get("missing") or report.get("extra") or report.get("rebuilt"))
        (st.success if clean else st.warning)(
            f"Expected {report.get('expected')} vectors, found {report.get('actual')}. Added {report.get('added')}, "
            f"removed {report.get('removed')}, rebuilt: {'yes' if report.get('rebuilt') else 'no'} "
            f"({report.get('duration_ms')} ms).")
        for note in report.get("notes") or []:
            st.caption(md_escape(note))
