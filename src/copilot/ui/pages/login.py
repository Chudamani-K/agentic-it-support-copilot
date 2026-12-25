import streamlit as st

from copilot.ui import state
from copilot.ui.api_client import ApiClientError
from copilot.ui.messages import friendly


def render(config, make_client) -> None:
    st.title("IT Support Copilot")
    st.write("Sign in with a demo API token. Your role (employee, IT staff, administrator) comes from the token, "
             "not from anything you choose here.")
    for kind, text in state.pop_flash():
        getattr(st, kind, st.info)(text)
    with st.form("signin", clear_on_submit=True):          # clear_on_submit: the typed token is not kept in the widget
        token = st.text_input("API token", type="password", autocomplete="off",
                              help="Get one with:  scripts\\api_token.py --role employee --copy  (it goes to your clipboard, never to the screen)")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        token = (token or "").strip()
        if not token:
            st.error("Paste your token first.")
            return
        try:
            who = make_client(config, token).me()
        except ApiClientError as exc:
            if exc.status == 401:
                st.error("That token was not accepted. Check that you copied all of it and that it belongs to this API.")
            else:
                st.error(friendly(exc).text())
            return
        state.sign_in(token, who)
        st.rerun()
    st.caption("Demo authentication only: tokens are random strings from the API's local users file. "
               "This is not enterprise sign-in. The token stays in this browser session's server memory until you sign out.")
