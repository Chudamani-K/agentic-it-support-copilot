r"""Start the Streamlit UI (Phase 7) on http://127.0.0.1:8501. The API must be running too (scripts\run_api.py).

    .\.venv\Scripts\python.exe scripts\run_ui.py
    .\.venv\Scripts\python.exe scripts\run_ui.py --api-url http://127.0.0.1:8000 --port 8501

The UI reads no `.env` and holds no keys: its only setting is the API address (COPILOT_API_URL, default http://127.0.0.1:8000).
It listens on loopback only unless --allow-network is given (the demo sign-in is not meant for a network). Usage statistics
sent to Streamlit are switched off.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def main() -> int:
    from copilot.ui.config import DEFAULT_API_URL, UiConfigError, load_config, validate_api_url

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--api-url", default=os.environ.get("COPILOT_API_URL") or DEFAULT_API_URL)
    ap.add_argument("--allow-network", action="store_true", help="permit a non-loopback --host (not recommended)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab (headless)")
    args = ap.parse_args()
    if args.host not in LOOPBACK and not args.allow_network:
        print(f"Refusing to listen on {args.host}: the demo sign-in is for local use. Use 127.0.0.1, or pass --allow-network.",
              file=sys.stderr)
        return 2
    try:
        api_url = validate_api_url(args.api_url)
        max_upload_mb = load_config({**os.environ, "COPILOT_API_URL": api_url}).max_upload_mb
    except UiConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    env = {**os.environ, "COPILOT_API_URL": api_url}
    command = [sys.executable, "-m", "streamlit", "run", str(ROOT / "scripts" / "streamlit_app.py"),
               "--server.address", args.host, "--server.port", str(args.port),
               "--server.headless", "true" if args.no_browser else "false",
               "--server.maxUploadSize", str(max_upload_mb),          # the uploader's own limit matches COPILOT_UI_MAX_UPLOAD_MB (Streamlit's default is 200)
               "--browser.gatherUsageStats", "false", "--server.fileWatcherType", "none",
               "--client.toolbarMode", "minimal"]
    print(f"UI on http://{args.host}:{args.port}  ->  API {api_url}   Ctrl+C to stop.")
    return subprocess.call(command, env=env, cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
