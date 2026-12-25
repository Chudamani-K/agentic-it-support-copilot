"""A whole API in a temp folder with the usual test doubles (fake embedder and reranker, scripted LLM, fake web search),
driven through FastAPI's TestClient. These tests check HTTP behaviour, authentication, access control and what is stored
or logged; the 'LLM' says whatever the test scripts (answer quality is only ever judged with the real model)."""
from __future__ import annotations

import io

from fastapi.testclient import TestClient

from agent_helpers import FakeSearch
from copilot.api.app import create_app
from copilot.api.identity import DemoUsers
from copilot.api.logging_config import configure_logging
from copilot.api.services import build_services
from copilot.config import PROJECT_ROOT
from envs import make_settings
from fakes import FakeEmbedder
from memory_helpers import mem_llm
from rhelpers import CORPUS, FakeReranker

# test-only tokens (the shape of real ones, obviously fake)
TOKENS = {
    "emp": "itc_test_employee_sales_AAAAAAAAAAAAAAAAAAAAAAAA",
    "emp2": "itc_test_employee_sales2_BBBBBBBBBBBBBBBBBBBBBBB",
    "hr": "itc_test_employee_hr_CCCCCCCCCCCCCCCCCCCCCCCCCCC",
    "staff": "itc_test_it_staff_it_DDDDDDDDDDDDDDDDDDDDDDDDD",
    "admin": "itc_test_admin_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE",
}
USERS = [
    {"user_id": "emp-sales", "role": "employee", "department": "sales", "token": TOKENS["emp"]},
    {"user_id": "emp-sales-2", "role": "employee", "department": "sales", "token": TOKENS["emp2"]},
    {"user_id": "emp-hr", "role": "employee", "department": "hr", "token": TOKENS["hr"]},
    {"user_id": "staff-it", "role": "it_staff", "department": "it", "token": TOKENS["staff"]},
    {"user_id": "admin-1", "role": "admin", "department": "it", "token": TOKENS["admin"]},
]
USER_IDS = {"emp": "emp-sales", "emp2": "emp-sales-2", "hr": "emp-hr", "staff": "staff-it", "admin": "admin-1"}

DEMO_PASSWORD = "Tr0ub4dor&3-demo-only"                  # a fake credential used to prove redaction


def api_settings(tmp_path, **overrides):
    values = dict(
        chunk_size_tokens=250, chunk_overlap_tokens=40, min_chunk_tokens=40,     # what the evaluation labels were written for
        checkpoints_db_path=tmp_path / "data" / "checkpoints.db",
        demo_users_file=tmp_path / "data" / "demo_users.json",
        eval_reports_dir=tmp_path / "data" / "eval_reports", eval_work_dir=tmp_path / "data" / "eval_work",
        sample_docs_dir=PROJECT_ROOT / "sample_docs", api_chat_per_minute=0, api_upload_per_minute=0,
        api_auth_failures_per_minute=0)                                          # limits off unless a test turns them on
    values.update(overrides)
    return make_settings(tmp_path, **values)


class ApiWorld:
    def __init__(self, tmp_path, llm=None, *, search="default", load_corpus=True, **settings_overrides) -> None:
        self.tmp_path = tmp_path
        self.settings = api_settings(tmp_path, **settings_overrides)
        self.llm = llm or mem_llm()
        self.search = FakeSearch() if search == "default" else search
        self.reranker = FakeReranker()
        self.services = build_services(self.settings, embedder=FakeEmbedder(), reranker=self.reranker, llm=self.llm,
                                       search=self.search)
        self.users = DemoUsers(USERS)
        self.app = create_app(self.settings, services=self.services, users=self.users)
        self.log = io.StringIO()
        configure_logging("DEBUG", stream=self.log)                              # capture everything the API logs
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.doc_ids: dict[str, str] = {}
        if load_corpus:
            for name, text, category, department, level in CORPUS:
                r = self.services.ingestion.ingest(text.encode(), name, category=category, department=department,
                                                   access_level=level)
                assert r.status == "indexed", r
                self.doc_ids[name] = r.document_id

    # ------------------------------------------------------------------ requests
    @staticmethod
    def auth(who: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {TOKENS[who]}"}

    def chat(self, who, question, thread_id=None, **kw):
        body = {"question": question}
        if thread_id is not None:
            body["thread_id"] = thread_id
        return self.client.post("/chat", json=body, headers=self.auth(who), **kw)

    def upload(self, who, filename, content: bytes, content_type="text/plain", **fields):
        return self.client.post("/documents/upload", headers=self.auth(who), data=fields,
                                files={"file": (filename, content, content_type)})

    # ------------------------------------------------------------------ inspection
    def audit_row(self, request_id: str) -> dict | None:
        r = self.services.conn.execute("SELECT * FROM audit_log WHERE request_id = ?", (request_id,)).fetchone()
        return dict(r) if r else None

    def db_dump(self) -> str:
        out = []
        for (name,) in self.services.conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            for row in self.services.conn.execute(f'SELECT * FROM "{name}"'):
                out.append(str(tuple(row)))
        return "\n".join(out)

    def disk_dump(self) -> bytes:
        """Every file under the temp folder (databases, index, uploads, token file), concatenated."""
        data = b""
        for p in sorted(self.tmp_path.rglob("*")):
            if p.is_file():
                try:
                    data += p.read_bytes()
                except OSError:
                    pass
        return data

    def upload_files(self) -> list[str]:
        root = self.settings.uploads
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()) if root.exists() else []

    def close(self) -> None:
        self.client.close()
        self.services.close()
