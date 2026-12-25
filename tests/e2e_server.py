"""A real API server for the end-to-end tests (run as a child process by `e2e_helpers.RealServer`; never imported by tests).

    python tests/e2e_server.py --data-dir <folder> --port <port>

It is the production app (`copilot.api.app.create_app`) with the production middleware and routers, served by uvicorn on
127.0.0.1 over a real socket, with its databases, FAISS index and checkpoint file in `--data-dir`. Only the embedder, the
reranker and the model are stand-ins (see e2e_helpers.py). No `.env` is read and no key is needed or used.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def knob(name: str, default: int) -> int:
    """Optional limits for the security tests, from the environment (E2E_CHAT_PER_MINUTE, E2E_AUTH_FAILURES_PER_MINUTE,
    E2E_MAX_UPLOAD_MB). Everything not set keeps the values the journeys need (limits off, 20 MB)."""
    return int(os.environ.get(name, default))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--port", required=True, type=int)
    args = ap.parse_args()
    data = args.data_dir.resolve()
    data.mkdir(parents=True, exist_ok=True)

    import uvicorn

    from copilot.api.app import create_app
    from copilot.api.identity import DemoUsers
    from copilot.api.services import build_services
    from copilot.config import PROJECT_ROOT, Settings
    from e2e_helpers import USERS, EvidenceLLM
    from fakes import FakeEmbedder
    from rhelpers import FakeReranker

    settings = Settings(
        _env_file=None, data_dir=data, app_db_path=data / "app.db", faiss_index_dir=data / "faiss", uploads_dir=data / "uploads",
        checkpoints_db_path=data / "checkpoints.db", demo_users_file=data / "demo_users.json",
        eval_reports_dir=data / "eval_reports", eval_work_dir=data / "eval_work", sample_docs_dir=PROJECT_ROOT / "sample_docs",
        chunk_size_tokens=250, chunk_overlap_tokens=40, min_chunk_tokens=40, max_rewrites=0,
        api_chat_per_minute=knob("E2E_CHAT_PER_MINUTE", 0), api_upload_per_minute=0,
        api_auth_failures_per_minute=knob("E2E_AUTH_FAILURES_PER_MINUTE", 0), max_upload_mb=knob("E2E_MAX_UPLOAD_MB", 20),
        log_level="INFO")
    services = build_services(settings, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=EvidenceLLM(), search=None)
    app = create_app(settings, services=services, users=DemoUsers(USERS))
    # the same uvicorn options as scripts/run_api.py (a test pins that file's options)
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False, log_level="warning", workers=1,
                proxy_headers=False, server_header=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
