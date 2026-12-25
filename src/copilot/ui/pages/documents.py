"""Documents page. Everyone sees the list the API returns for their role (the API filters by role and department);
administrators also get upload and delete. The controls are hidden for other roles, but the API is what refuses them."""
import streamlit as st

from copilot.ui import state
from copilot.ui.api_client import ApiClientError, UploadResult
from copilot.ui.messages import describe
from copilot.ui.render import md_escape
from copilot.ui.widgets import confirm_flow, file_input, show_error

ACCESS_LEVELS = ("public", "internal", "confidential")
BASE_COLUMNS = (("document_name", "Name"), ("version", "Version"), ("file_type", "Type"), ("category", "Category"),
                ("department", "Department"), ("access_level", "Access"), ("status", "Status"), ("chunk_count", "Chunks"),
                ("page_count", "Pages"), ("indexed_at", "Indexed at"))
ADMIN_COLUMNS = (("uploaded_by", "Uploaded by"), ("secrets_redacted", "Secrets redacted"), ("flagged_chunks", "Flagged chunks"),
                 ("error_message", "Error"))


def render(config, client, who) -> None:
    st.subheader("Documents")
    for kind, text in state.pop_flash():
        getattr(st, kind, st.info)(text)
    admin = who.role == "admin"
    include_all = st.checkbox("Also show failed and in-progress uploads", key="docs-include-all") if admin else False
    try:
        listing = client.list_documents(include_all=include_all)
    except ApiClientError as exc:
        show_error(exc, context="The document list could not be loaded")
        return
    docs = listing.get("documents", [])
    st.caption(f"{len(docs)} document(s) visible to your role ({md_escape(who.role)}, department {md_escape(who.department)}). "
               "Visibility is decided by the server.")
    columns = BASE_COLUMNS + (ADMIN_COLUMNS if admin else ())
    if docs:
        st.dataframe([{label: d.get(key) for key, label in columns} for d in docs], hide_index=True, width="stretch")
    else:
        st.info("No documents are visible to you yet.")
    if admin:
        st.divider()
        _upload(config, client, docs)
        st.divider()
        _delete(client, docs)


# ------------------------------------------------------------------------------------------------------ upload
def _upload(config, client, docs: list[dict]) -> None:
    st.markdown("#### Upload a document")
    st.caption("PDF, DOCX or TXT. Secret-looking values (passwords, keys, tokens) are removed before anything is stored, "
               "and the original file is never saved: only a cleaned copy is kept.")
    nonce = st.session_state.get("upload_nonce", 0)
    replace_options = [None] + sorted({d["document_id"] for d in docs})
    names = {d["document_id"]: f"{d['document_name']} (version {d['version']}, {d['document_id']})" for d in docs}
    with st.form("upload-form", clear_on_submit=False):
        uploaded = file_input("File", config.allowed_extensions, key=f"upload-file-{nonce}")
        department = st.text_input("Department", value="all", max_chars=40,
                                   help="Who it belongs to: 'all' for everyone, or a department such as 'it' or 'hr'.")
        access_level = st.selectbox("Access level", ACCESS_LEVELS, index=1,
                                    help="public: everyone; internal: its department (or all); confidential: IT staff and admins of the department.")
        category = st.text_input("Category (optional)", max_chars=60)
        replaces = st.selectbox("This replaces an existing document (new version)", replace_options,
                                format_func=lambda v: "No, this is a new document" if v is None else names[v])
        submitted = st.form_submit_button("Upload and index", type="primary")
    if not submitted:
        return
    if uploaded is None:
        st.error("Choose a file first.")
        return
    data = uploaded.getvalue()                       # bytes in memory; never written to disk by the UI
    extension = uploaded.name.rsplit(".", 1)[-1].lower() if "." in uploaded.name else ""
    if extension not in config.allowed_extensions:
        st.error("Unsupported file type. Use " + ", ".join(e.upper() for e in config.allowed_extensions) + ".")
        return
    if len(data) > config.max_upload_mb * 1024 * 1024:
        st.error(f"That file is larger than {config.max_upload_mb} MB.")
        return
    try:
        with st.spinner("Uploading, removing secrets and indexing..."):
            result = client.upload_document(uploaded.name, data, getattr(uploaded, "type", None),
                                            department=(department or "all").strip().lower() or "all",
                                            access_level=access_level, category=(category or "").strip() or None,
                                            replaces_document_id=replaces)
    except ApiClientError as exc:
        show_error(exc, context="The upload failed")
        return
    finally:
        del data
    _show_result(result)
    if result.status == "indexed":
        st.session_state["upload_nonce"] = nonce + 1       # a new, empty uploader: the old file is released
        state.flash("success", _summary(result))
        st.rerun()


def _summary(r: UploadResult) -> str:
    text = f"Indexed {md_escape(r.document_name)} as version {r.version} ({r.chunk_count} chunks)."
    if r.secrets_redacted:
        text += f" {r.secrets_redacted} secret-looking value(s) were redacted before storing."
    if r.flagged_chunks:
        text += f" {r.flagged_chunks} chunk(s) looked like instructions aimed at an AI and were flagged."
    return text


def _show_result(r: UploadResult) -> None:
    ref = f" Reference: {md_escape(r.request_id)}" if r.request_id else ""
    if r.status == "indexed":
        st.success(_summary(r))
    elif r.status == "duplicate":
        st.info(f"The identical content is already indexed ({md_escape(r.document_id)}), so nothing changed.")
    elif r.status == "possible_new_version":
        st.warning(f"A document with the same name already exists ({md_escape(r.candidate_document_id)}). "
                   "If this is a newer version of it, choose it under 'This replaces an existing document' and upload again. "
                   "Otherwise rename the file." + ref)
    else:
        headline, advice = describe(r.error_code, "The document could not be indexed.")
        detail = f" ({md_escape(r.message)})" if r.message else ""
        st.error(f"{headline} {advice}{detail}{ref}".replace("  ", " ").strip())


# ------------------------------------------------------------------------------------------------------ delete
def _delete(client, docs: list[dict]) -> None:
    st.markdown("#### Delete a document")
    ids = sorted({d["document_id"] for d in docs})
    if not ids:
        st.caption("Nothing to delete.")
        return
    labels = {d["document_id"]: f"{d['document_name']} ({d['document_id']})" for d in docs}
    chosen = st.selectbox("Document", ids, format_func=lambda i: labels[i], key="delete-choice")
    if confirm_flow(f"delete-{chosen}", "Delete this document...",
                    f"Delete {labels[chosen]} and all of its versions? Its text and vectors are removed and it can no "
                    "longer be found. This cannot be undone.", "Yes, delete permanently"):
        try:
            client.delete_document(chosen)
        except ApiClientError as exc:
            show_error(exc, context="The document was not deleted")
            return
        state.flash("success", f"Deleted {labels[chosen]}.")
        st.rerun()
