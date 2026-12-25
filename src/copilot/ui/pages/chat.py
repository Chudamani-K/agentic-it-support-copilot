"""Chat page: one conversation (thread) at a time, answers with citations, outcome badges, feedback and the decision trace."""
import streamlit as st

from copilot.ui import state
from copilot.ui.api_client import ApiClientError
from copilot.ui.messages import friendly
from copilot.ui.render import (abstain_label, citations_markdown, md_escape, outcome_badge, safe_answer_markdown,
                               trace_rows)
from copilot.ui.widgets import show_error

MAX_QUESTION_CHARS = 2000


def render(config, client, who) -> None:
    head, action = st.columns([5, 1])
    head.subheader("Chat")
    head.caption(f"Conversation `{state.thread_id()}`. The assistant sees only documents your role may read, "
                 "and remembers facts you tell it about yourself (see the Memory page).")
    if action.button("New chat", key="new-chat", width="stretch"):
        state.new_chat()
        st.rerun()

    retry = st.session_state.pop("_retry_question", None)
    items = state.messages()
    if retry and len(items) >= 2 and items[-1].get("kind") == "error":
        del items[-2:]                                         # the failed question and its error are replaced by the retry

    for index, message in enumerate(items):
        _render_message(client, message, index)

    prompt = st.chat_input(f"Ask an IT support question (up to {MAX_QUESTION_CHARS} characters)",
                           max_chars=MAX_QUESTION_CHARS) or retry
    if prompt:
        _ask(client, prompt.strip()[:MAX_QUESTION_CHARS])


def _ask(client, question: str) -> None:
    if not question:
        return
    state.add_message({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(safe_answer_markdown(question))
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the documents and writing an answer..."):
                response = client.chat(question, state.thread_id())
        except ApiClientError as exc:
            if exc.status == 401:
                show_error(exc)                       # signs out and reruns
            info = friendly(exc)
            message = {"role": "assistant", "kind": "error", "question": question, "text": info.text(),
                       "retryable": info.retryable, "level": "warning" if info.retryable else "error"}
            state.add_message(message)
            _render_message(client, message, len(state.messages()) - 1, inside_bubble=True)
            return
        message = {"role": "assistant", "kind": "answer", "response": response, "feedback": None}
        state.add_message(message)
        _render_message(client, message, len(state.messages()) - 1, inside_bubble=True)


def _render_message(client, message: dict, index: int, inside_bubble: bool = False) -> None:
    if message["role"] == "user":
        with st.chat_message("user"):
            st.markdown(safe_answer_markdown(message["content"]))
        return
    if inside_bubble:
        _assistant_body(client, message, index)
    else:
        with st.chat_message("assistant"):
            _assistant_body(client, message, index)


def _assistant_body(client, message: dict, index: int) -> None:
    if message.get("kind") == "error":
        getattr(st, message.get("level", "error"))(message["text"])
        if message.get("retryable") and index == len(state.messages()) - 1:
            if st.button("Try again", key=f"retry-{index}"):
                st.session_state["_retry_question"] = message["question"]
                st.rerun()
        return
    r = message["response"]
    outcome = r.get("outcome", "answered")
    badge = outcome_badge(outcome)
    reason = abstain_label(r.get("abstain_reason"))
    st.markdown(badge + (f"  because {md_escape(reason)}" if reason and outcome != "answered" else ""))
    st.markdown(safe_answer_markdown(r.get("answer", "")))
    citations = citations_markdown(r.get("citations") or [])
    if citations:
        with st.expander(f"Sources ({len(citations)})", expanded=True):
            for line in citations:
                st.markdown(line)
    _caption(r)
    rid = r.get("request_id", "")
    _feedback(client, message, rid, index)
    if rid and st.toggle("Show decision trace", key=f"trace-{index}-{rid}"):
        _trace(client, rid)


def _caption(r: dict) -> None:
    usage, memory = r.get("usage") or {}, r.get("memory") or {}
    bits = [f"Request `{md_escape(r.get('request_id', ''))}`"]
    if usage.get("llm_calls") is not None:
        bits.append(f"{usage.get('llm_calls')} model call(s)")
    if r.get("models"):
        bits.append("model " + ", ".join(md_escape(m) for m in r["models"]))
    if memory.get("used"):
        bits.append(f"used {memory['used']} remembered fact(s)")
    if memory.get("written"):
        bits.append(f"saved/changed {memory['written']} fact(s) about you")
    st.caption(" · ".join(bits))


def _feedback(client, message: dict, rid: str, index: int) -> None:
    if not rid:
        return
    if message.get("feedback"):
        st.caption("Thanks, your feedback was recorded (" + ("helpful" if message["feedback"] == 1 else "not helpful") + ").")
        return
    comment = st.text_input("Optional comment", key=f"fb-comment-{index}-{rid}", max_chars=1000,
                            placeholder="What was good or wrong? (do not paste passwords)")
    up, down, _ = st.columns([2, 2, 1])
    for label, rating, key in (("👍 Helpful", 1, f"fb-up-{index}-{rid}"), ("👎 Not helpful", -1, f"fb-down-{index}-{rid}")):
        if (up if rating == 1 else down).button(label, key=key):
            try:
                client.feedback(rid, rating, comment)
            except ApiClientError as exc:
                show_error(exc, context="Feedback was not saved")
                return
            message["feedback"] = rating
            st.rerun()


def _trace(client, rid: str) -> None:
    audits = st.session_state.setdefault("audits", {})
    if rid not in audits:
        try:
            audits[rid] = client.audit(rid)
        except ApiClientError as exc:
            show_error(exc, context="The decision trace is not available")
            return
    a = audits[rid]
    facts = {"route": a.get("route"), "retrieval mode": a.get("retrieval_mode"), "evidence check": a.get("grade_verdict"),
             "query rewrites": a.get("rewrite_count"), "web search": a.get("external_decision"),
             "answer check": a.get("validation_result"), "corrections": a.get("correction_count"),
             "outcome": a.get("outcome"), "model calls": a.get("llm_calls"), "latency ms": a.get("latency_ms")}
    st.dataframe([{"decision": k, "value": "-" if v is None else str(v)} for k, v in facts.items()], hide_index=True,
                 width="stretch")
    rows = trace_rows(a.get("trace") or [])
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Recorded by the server for this request. It lists steps, decisions and chunk ids, never document text.")
