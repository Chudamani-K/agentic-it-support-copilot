"""Small shared widgets: error display and the two-step confirmation used before anything is deleted.

`file_input` is the single place the file uploader is created, so tests (Streamlit's AppTest cannot drive an uploader) can
replace it with a stand-in. Nothing here ever saves an uploaded file: `UploadedFile.getvalue()` is read into memory and
sent straight to the API.
"""
from typing import Any

import streamlit as st

from copilot.ui import state
from copilot.ui.api_client import ApiClientError
from copilot.ui.messages import friendly


def show_error(exc: ApiClientError, *, context: str = "") -> None:
    """Render an API error in plain words. A 401 means the token is no longer accepted: drop the session and sign in again."""
    info = friendly(exc)
    if info.sign_out:
        state.sign_out("Your session ended because the API no longer accepts your token. Please sign in again.")
        st.rerun()
    prefix = f"{context}: " if context else ""
    if exc.status == 429 or exc.code in ("server_busy", "llm_rate_limited", "llm_unavailable", "llm_timeout", "timeout"):
        st.warning(prefix + info.text())
    else:
        st.error(prefix + info.text())


def file_input(label: str, extensions: tuple[str, ...], key: str | None = None) -> Any:
    return st.file_uploader(label, type=list(extensions), accept_multiple_files=False, key=key,
                            help="The file is read into memory and sent to the API; the UI never writes it to disk.")


def confirm_flow(key: str, trigger_label: str, prompt: str, confirm_label: str) -> bool:
    """A two-step button: first click shows the warning with Confirm / Cancel. Returns True exactly once, on Confirm."""
    flag = f"_confirm_{key}"
    if not st.session_state.get(flag):
        if st.button(trigger_label, key=f"{key}-ask"):
            st.session_state[flag] = True
            st.rerun()
        return False
    st.warning(prompt)
    yes, no = st.columns(2)
    if yes.button(confirm_label, key=f"{key}-yes", type="primary"):
        st.session_state.pop(flag, None)
        return True
    if no.button("Cancel", key=f"{key}-no"):
        st.session_state.pop(flag, None)
        st.rerun()
    return False
