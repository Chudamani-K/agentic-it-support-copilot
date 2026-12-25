r"""Start the API (Phase 6) with the REAL models.

    .\.venv\Scripts\python.exe scripts\run_api.py                 # http://127.0.0.1:8000  (docs at /docs)
    .\.venv\Scripts\python.exe scripts\run_api.py --port 8010

First start: the embedding model and the cross-encoder are loaded (a few seconds), the index is repaired against SQLite, and,
if no demo users are configured, `data\demo_users.json` is created with one random token per demo user. Tokens are NEVER
printed here: read one into the clipboard with `scripts\api_token.py --role admin --copy`.

One process, one worker, on purpose: the database connection, the FAISS index and the agent are shared
behind one lock. Do not start several workers. The server listens on loopback only; binding another address needs
--allow-network, and the demo authentication is not strong enough to put on a network.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def main() -> int:
    from copilot.config import get_settings

    settings = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=settings.api_host)
    ap.add_argument("--port", type=int, default=settings.api_port)
    ap.add_argument("--allow-network", action="store_true", help="permit a non-loopback --host (not recommended)")
    args = ap.parse_args()
    if args.host not in LOOPBACK and not args.allow_network:
        print(f"Refusing to listen on {args.host}: the demo authentication is for local use. "
              "Use 127.0.0.1, or pass --allow-network if you understand the risk.", file=sys.stderr)
        return 2

    import uvicorn

    from copilot.api.app import create_app
    from copilot.api.identity import load_demo_users

    users, source = load_demo_users(settings)               # creates data\demo_users.json on the first start
    del users
    where = {"env": "the DEMO_USERS_JSON variable", "file": str(settings.demo_users_path),
             "generated": f"{settings.demo_users_path} (created just now)"}[source]
    print(f"Demo users loaded from {where}. Tokens are not printed; use scripts\\api_token.py --role <role> --copy.")
    print(f"Starting on http://{args.host}:{args.port}  (interactive docs: /docs)   Ctrl+C to stop.")
    app = create_app(settings)
    # access_log=False: uvicorn's own access log would print the request line; the API writes its own redacted JSON log.
    # proxy_headers=False: uvicorn would otherwise trust X-Forwarded-For from a loopback peer, and a client could pick its own
    # "address" and dodge the per-address sign-in limiter (Phase 9 security test). server_header=False: do not announce the software.
    uvicorn.run(app, host=args.host, port=args.port, access_log=False, log_level="warning", workers=1,
                proxy_headers=False, server_header=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
