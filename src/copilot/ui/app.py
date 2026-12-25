"""The Streamlit app: sign-in, a role-aware sidebar (API health, who you are, the pages you may use) and the selected page.

Run through `scripts/streamlit_app.py` (see `scripts/run_ui.py`). Streamlit executes `main()` again on every interaction.
"""
import streamlit as st

from copilot import __version__
from copilot.ui import state
from copilot.ui.api_client import ApiClientError
from copilot.ui.config import UiConfig, UiConfigError, load_config
from copilot.ui.messages import friendly
from copilot.ui.pages import admin, chat, documents, login, memory

PAGES = {"Chat": chat, "Documents": documents, "Memory": memory, "Admin": admin}
ROLE_LABELS = {"employee": "Employee", "it_staff": "IT staff", "admin": "Administrator"}


def pages_for(role: str) -> list[str]:
    """The menu entries to show. This only hides what the person cannot use; the API refuses anything else regardless."""
    return ["Chat", "Documents", "Memory"] + (["Admin"] if role == "admin" else [])


def main(config: UiConfig | None = None) -> None:
    st.set_page_config(page_title="IT Support Copilot", page_icon="🛠️", layout="wide")
    try:
        config = config or load_config()
    except UiConfigError as exc:
        st.error(f"The UI is misconfigured: {exc}")
        return
    if not state.signed_in():
        _sidebar_health(config, signed_in=False)
        login.render(config, state.make_client)
        return
    who = state.identity()
    client = state.client_for_session(config)
    allowed = pages_for(who.role)
    with st.sidebar:
        st.markdown("### IT Support Copilot")
        st.markdown(f"**{who.user_id}**  \n{ROLE_LABELS.get(who.role, who.role)} · department {who.department}")
        if st.session_state.get("page") not in allowed:
            st.session_state["page"] = "Chat"
        st.radio("Page", allowed, key="page", label_visibility="collapsed")
        if st.button("Sign out", key="sign-out", width="stretch"):
            state.sign_out()
            st.rerun()
    _sidebar_health(config, signed_in=True)
    PAGES[st.session_state["page"]].render(config, client, who)


def _sidebar_health(config: UiConfig, *, signed_in: bool) -> None:
    """A small status line from GET /health (no token needed, no secrets in it)."""
    try:
        h = state.make_client(config, None).health()
    except ApiClientError as exc:
        text = f":red[API unreachable at {config.api_host}]" if exc.code in ("unreachable", "timeout") else f":red[API error: {friendly(exc).headline}]"
    else:
        ok = h.get("status") == "ok"
        text = (f":green[API ok]" if ok else ":orange[API degraded]") + (
            f" · v{h.get('version')} · {h.get('documents_indexed')} documents · AI key {'set' if h.get('gemini_key_configured') else 'MISSING'}")
    with st.sidebar:
        st.caption(text)
        if not signed_in:
            st.caption(f"UI v{__version__} → {config.api_host}")
