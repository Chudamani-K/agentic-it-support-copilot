"""Session state: who is signed in, the current conversation, one-shot messages.

The bearer token lives in exactly one place, `st.session_state["_api_token"]`: server-side memory of this browser session.
It is never written to disk, a URL, a cookie, a log line or a widget's default value, and no page ever displays it. Signing
out (or a 401 from the API) clears the whole session state. A browser refresh starts a new Streamlit session, which also
drops it: the person signs in again. Streamlit session state is NOT a security boundary (docs/PHASE1_ARCHITECTURE.md §15):
the API checks every call; the UI only decides what to show.
"""
import uuid
from typing import Any, Callable

import streamlit as st

from copilot.ui.api_client import ApiClient, Identity
from copilot.ui.config import UiConfig

TOKEN_KEY = "_api_token"
IDENTITY_KEY = "_identity"
MAX_MESSAGES = 200

# Tests install a fake here (a callable (config, token) -> client). Production uses the real ApiClient.
_client_factory: Callable[[UiConfig, str | None], Any] | None = None


def set_client_factory(factory: Callable[[UiConfig, str | None], Any] | None) -> None:
    global _client_factory
    _client_factory = factory


def make_client(config: UiConfig, token: str | None = None) -> Any:
    return (_client_factory or ApiClient)(config, token)


def client_for_session(config: UiConfig) -> Any:
    """A client carrying this session's token (or none before sign-in)."""
    return make_client(config, st.session_state.get(TOKEN_KEY))


def signed_in() -> bool:
    return bool(st.session_state.get(TOKEN_KEY)) and isinstance(st.session_state.get(IDENTITY_KEY), Identity)


def identity() -> Identity | None:
    value = st.session_state.get(IDENTITY_KEY)
    return value if isinstance(value, Identity) else None


def sign_in(token: str, who: Identity) -> None:
    st.session_state.clear()
    st.session_state[TOKEN_KEY] = token
    st.session_state[IDENTITY_KEY] = who
    new_chat()


def sign_out(reason: str | None = None) -> None:
    st.session_state.clear()
    if reason:
        flash("warning", reason)


def new_thread_id() -> str:
    return "ui-" + uuid.uuid4().hex[:16]              # matches the API's thread id rule: letters, digits, '.', '_', ':', '-'


def new_chat() -> None:
    st.session_state["thread_id"] = new_thread_id()
    st.session_state["messages"] = []
    st.session_state["audits"] = {}


def thread_id() -> str:
    if "thread_id" not in st.session_state:
        new_chat()
    return st.session_state["thread_id"]


def messages() -> list[dict]:
    if "messages" not in st.session_state:
        new_chat()
    return st.session_state["messages"]


def add_message(message: dict) -> None:
    items = messages()
    items.append(message)
    del items[:-MAX_MESSAGES]


def flash(kind: str, text: str) -> None:
    """A message shown once on the next run (after a rerun triggered by a button)."""
    st.session_state.setdefault("_flash", []).append((kind, text))


def pop_flash() -> list[tuple[str, str]]:
    return st.session_state.pop("_flash", [])
