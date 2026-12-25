"""Memory page: what the assistant has saved about the signed-in person, with deletion. Only the caller's own facts exist
for the API, so there is nothing here that depends on the UI for isolation."""
import streamlit as st

from copilot.ui import state
from copilot.ui.api_client import ApiClientError
from copilot.ui.render import md_escape, safe_answer_markdown
from copilot.ui.widgets import confirm_flow, show_error


def render(config, client, who) -> None:
    st.subheader("What I remember about you")
    st.caption("Facts you told me about yourself in chat (device, operating system, tools, preferences). Only you can see them. "
               "Deleting a fact erases its text for good. Passwords, keys and contact details are never saved.")
    for kind, text in state.pop_flash():
        getattr(st, kind, st.info)(text)
    try:
        data = client.memory()
    except ApiClientError as exc:
        show_error(exc, context="Your saved facts could not be loaded")
        return
    facts = data.get("facts", [])
    if not facts:
        st.info("Nothing is saved about you yet. Tell me about your device or operating system while asking a question, "
                "and I may remember it.")
    for fact in facts:
        text_col, button_col = st.columns([6, 1])
        text_col.markdown(f"**{fact['position']}.** {md_escape(fact['text'])}  \n"
                          f":gray[{md_escape(fact['category'])} · updated {md_escape(fact['updated_at'])}]")
        if button_col.button("Delete", key=f"memory-delete-{fact['id']}"):
            try:
                client.delete_memory(fact["id"])
            except ApiClientError as exc:
                show_error(exc, context="That fact was not deleted")
                continue
            state.flash("success", "Deleted that fact.")
            st.rerun()
    st.divider()
    with st.form("forget-form", clear_on_submit=True):
        phrase = st.text_input("Forget something by describing it", max_chars=120,
                               placeholder="for example: that I use a MacBook")
        go = st.form_submit_button("Forget it")
    if go:
        if len((phrase or "").strip()) < 3:
            st.error("Describe what to forget (at least 3 characters).")
        else:
            try:
                result = client.forget(phrase=phrase.strip())
            except ApiClientError as exc:
                show_error(exc, context="Nothing was forgotten")
            else:
                state.flash("success" if result.get("deleted") else "info", safe_answer_markdown(result.get("message", "")))
                st.rerun()
    if facts and confirm_flow("forget-all", "Forget everything about me...",
                              "Delete all saved facts about you? Their text is erased and this cannot be undone.",
                              "Yes, forget everything"):
        try:
            result = client.forget(everything=True)
        except ApiClientError as exc:
            show_error(exc, context="Nothing was forgotten")
        else:
            state.flash("success", safe_answer_markdown(result.get("message", "Done.")))
            st.rerun()
