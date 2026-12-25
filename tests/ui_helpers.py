"""Test doubles for the UI. A FakeApi stands in for the backend behind `ApiClient`'s interface (same method names, same
return shapes, same ApiClientError for failures), so the Streamlit pages are driven by AppTest with no network and no model.
`ApiClient` itself is tested separately against the real FastAPI app (tests/ui/test_ui_api_client.py)."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from copilot.ui import state
from copilot.ui.api_client import ApiClientError, Identity, UploadResult

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "scripts" / "streamlit_app.py")

TOKENS = {"emp": "itc_ui_test_employee_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
          "staff": "itc_ui_test_it_staff_BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB",
          "admin": "itc_ui_test_admin_CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC"}
IDENTITIES = {"emp": Identity("demo-employee", "employee", "sales"), "staff": Identity("demo-it", "it_staff", "it"),
              "admin": Identity("demo-admin", "admin", "it")}
DOCS = [
    {"document_id": "doc_aaaaaaaaaaaaaaaa", "version": 1, "document_name": "vpn_connection_guide.txt", "file_type": "txt",
     "category": "Network", "department": "all", "access_level": "internal", "status": "indexed", "page_count": None,
     "chunk_count": 6, "uploaded_at": "2026-12-10T10:00:00Z", "indexed_at": "2026-12-10T10:00:05Z", "uploaded_by": None,
     "error_message": None, "secrets_redacted": None, "flagged_chunks": None},
    {"document_id": "doc_bbbbbbbbbbbbbbbb", "version": 2, "document_name": "password_policy.txt", "file_type": "txt",
     "category": "Security", "department": "all", "access_level": "public", "status": "indexed", "page_count": 3,
     "chunk_count": 5, "uploaded_at": "2026-12-10T10:01:00Z", "indexed_at": "2026-12-10T10:01:05Z", "uploaded_by": None,
     "error_message": None, "secrets_redacted": None, "flagged_chunks": None},
]
ADMIN_FIELDS = {"uploaded_by": "demo-admin", "secrets_redacted": 1, "flagged_chunks": 0, "error_message": None}


def chat_response(answer="To connect, open GlobalConnect and press Connect [C1].", outcome="answered", request_id="0123456789abcdef",
                  citations=None, abstain_reason=None, llm_calls=4, memory=None):
    if citations is None:
        citations = [{"id": "C1", "source_type": "internal", "document_id": "doc_aaaaaaaaaaaaaaaa",
                      "document": "vpn_connection_guide.txt", "section": "Connecting from Windows", "page": None,
                      "chunk_id": "doc_aaaaaaaaaaaaaaaa:v1:0002"}]
    return {"request_id": request_id, "thread_id": None, "outcome": outcome, "answer": answer, "abstain_reason": abstain_reason,
            "citations": citations, "usage": {"llm_calls": llm_calls, "input_tokens": 100, "output_tokens": 20},
            "memory": memory or {"used": 0, "written": 0, "action": None}, "models": ["scripted-model"]}


def error(status, code, message="server text", request_id="feedfacefeedface", retry_after=None, details=None):
    return ApiClientError(status, code, message, request_id=request_id, retry_after=retry_after, details=details)


class FakeApi:
    """One fake server. `client(config, token)` is what `state.make_client` calls."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.tokens = dict((TOKENS[k], IDENTITIES[k]) for k in TOKENS)
        self.docs = [dict(d) for d in DOCS]
        self.facts = [{"id": 11, "position": 1, "category": "device_os", "text": "Uses Windows 11", "created_at": "t", "updated_at": "2026-12-10"},
                      {"id": 14, "position": 2, "category": "device", "text": "Has a ThinkPad X1", "created_at": "t", "updated_at": "2026-12-11"}]
        self.chat_replies: list = [chat_response()]
        self.errors: dict[str, list] = {}                # method name -> exceptions to raise on the next calls
        self.upload_result = UploadResult(201, "indexed", document_name="new.txt", document_id="doc_cccccccccccccccc", version=1,
                                          chunk_count=3, secrets_redacted=2, flagged_chunks=1, request_id="aaaabbbbccccdddd")
        self.audit_body = {"request_id": "0123456789abcdef", "user_id": "demo-employee", "role": "employee", "route": "internal_it",
                           "retrieval_mode": "hybrid_rerank", "grade_verdict": "sufficient", "rewrite_count": 0,
                           "external_decision": "not needed", "validation_result": "passed", "correction_count": 0,
                           "outcome": "answered", "llm_calls": 4, "latency_ms": 5200, "error": None,
                           "trace": [{"node": "classify", "duration_ms": 120.5, "summary": {"route": "internal_it", "llm_called": True}},
                                     {"node": "private_retrieve", "duration_ms": 640.0,
                                      "summary": {"candidates": 22, "evidence": [{"id": "C1"}, {"id": "C2"}]}}]}
        self.eval_result = {"run_id": "r1", "kind": "retrieval", "n_questions": 54, "acl_leaks": 0, "runtime_s": 37.0,
                            "report_files": ["data/eval_reports/retrieval_x.json"], "note": "optimistic",
                            "modes": {"hybrid_rerank": {"overall": {"mrr": 0.977, "hit@1": 0.955, "recall@1": 0.943, "recall@3": 0.989,
                                                                   "recall@5": 0.989, "ndcg@5": 0.974},
                                                         "n_ranked_questions": 44, "latency_ms": {"mean": 600, "p50": 572, "p95": 900}}}}
        self.health_body = {"status": "ok", "version": "0.9.0", "auth_mode": "demo-bearer-token", "db_ok": True, "schema_version": 5,
                            "documents_indexed": 9, "chunks": 51, "faiss_vectors": 51, "memory_enabled": True,
                            "gemini_key_configured": True, "tavily_key_configured": True}

    def client(self, config, token):
        return FakeClient(self, token)

    def install(self) -> "FakeApi":
        state.set_client_factory(self.client)
        return self

    def names(self) -> list[str]:
        return [c[0] for c in self.calls]


class FakeClient:
    def __init__(self, api: FakeApi, token: str | None) -> None:
        self.api, self.token = api, token

    # -------------------------------------------------------------------------------------------- helpers
    def _enter(self, name: str, *args, auth=True, admin=False):
        self.api.calls.append((name, *args))
        queue = self.api.errors.get(name)
        if queue:
            raise queue.pop(0)
        who = self.api.tokens.get(self.token)
        if auth and who is None:
            raise error(401, "unauthorized")
        if admin and who.role != "admin":
            raise error(403, "forbidden")
        return who

    # -------------------------------------------------------------------------------------------- the ApiClient surface
    def health(self):
        self._enter("health", auth=False)
        return dict(self.api.health_body)

    def me(self):
        return self._enter("me")

    def chat(self, question, thread_id=None):
        self._enter("chat", question, thread_id)
        replies = self.api.chat_replies
        return replies.pop(0) if len(replies) > 1 else replies[0]

    def feedback(self, request_id, rating, comment=None):
        self._enter("feedback", request_id, rating, comment)
        return {"id": 1, "request_id": request_id, "rating": rating, "comment": comment, "updated": False}

    def audit(self, request_id):
        self._enter("audit", request_id)
        return dict(self.api.audit_body)

    def list_documents(self, include_all=False):
        who = self._enter("list_documents", include_all)
        if include_all and who.role != "admin":
            raise error(403, "forbidden")
        docs = [dict(d, **(ADMIN_FIELDS if who.role == "admin" else {})) for d in self.api.docs]
        return {"count": len(docs), "documents": docs}

    def upload_document(self, filename, data, content_type=None, **fields):
        self._enter("upload_document", filename, bytes(data), content_type, fields, admin=True)
        return self.api.upload_result

    def delete_document(self, document_id):
        self._enter("delete_document", document_id, admin=True)
        self.api.docs = [d for d in self.api.docs if d["document_id"] != document_id]
        return {"deleted": True, "document_id": document_id}

    def memory(self):
        self._enter("memory")
        return {"count": len(self.api.facts), "facts": [dict(f) for f in self.api.facts]}

    def delete_memory(self, memory_id):
        self._enter("delete_memory", memory_id)
        self.api.facts = [f for f in self.api.facts if f["id"] != memory_id]
        return {"deleted": 1}

    def forget(self, *, phrase=None, everything=False):
        self._enter("forget", phrase, everything)
        before = len(self.api.facts)
        self.api.facts = [] if everything else [f for f in self.api.facts if phrase.lower() not in f["text"].lower()]
        n = before - len(self.api.facts)
        return {"deleted": n, "message": f"Done. I deleted {n} saved fact(s)."}

    def run_evaluation(self, modes=None):
        self._enter("run_evaluation", tuple(modes or ()), admin=True)
        return self.api.eval_result

    def reconcile(self):
        self._enter("reconcile", admin=True)
        return {"expected": 51, "actual": 51, "missing": 0, "extra": 0, "added": 0, "removed": 0, "rebuilt": False,
                "needs_reindex_all": False, "notes": [], "duration_ms": 12}


class FakeUpload:
    """What `st.file_uploader` returns (UploadedFile): a name, a MIME type, a size and the bytes."""

    def __init__(self, name: str, data: bytes, type: str = "text/plain") -> None:
        self.name, self.type, self._data, self.size = name, type, data, len(data)

    def getvalue(self) -> bytes:
        return self._data


def new_app(api: FakeApi | None = None, default_timeout: int = 20) -> tuple[AppTest, FakeApi]:
    api = (api or FakeApi()).install()
    at = AppTest.from_file(APP, default_timeout=default_timeout)
    return at, api


def sign_in(at: AppTest, who: str = "emp") -> AppTest:
    at.run()
    at.text_input[0].set_value(TOKENS[who])
    at.button[0].click()                       # the form's submit button
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def all_markdown(at: AppTest) -> str:
    return "\n".join(str(m.value) for m in at.markdown)


def page_text(at: AppTest) -> str:
    """Every piece of text the page shows (markdown, captions, alerts, titles, metrics, tables), for 'X never appears' checks."""
    parts = [str(m.value) for m in at.markdown] + [str(c.value) for c in at.caption] + [str(e.value) for e in at.error]
    parts += [str(w.value) for w in at.warning] + [str(i.value) for i in at.info] + [str(s.value) for s in at.success]
    parts += [str(t.value) for t in at.title] + [str(s.value) for s in at.subheader] + [str(t.value) for t in at.text]
    for frame in at.dataframe:
        parts.append(frame.value.to_string())
    for m in at.metric:
        parts.append(f"{m.label} {m.value}")
    return "\n".join(parts)
