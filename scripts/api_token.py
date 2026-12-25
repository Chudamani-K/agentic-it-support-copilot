r"""Get a demo bearer token WITHOUT printing it.

    .\.venv\Scripts\python.exe scripts\api_token.py --role admin --copy      # token goes to the Windows clipboard
    .\.venv\Scripts\python.exe scripts\api_token.py --list                   # users and roles only, no tokens

Use it as `Authorization: Bearer <token>`: in http://127.0.0.1:8000/docs click Authorize and paste it (without the word
Bearer), or send the header from curl/httpx. The users file is data\demo_users.json, or DEMO_USERS_JSON when that is set
(digests only: then there is no token to copy). Treat the token like a password.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from copilot.api.identity import IdentityConfigError, load_demo_users, read_token  # noqa: E402
from copilot.config import get_settings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", choices=["employee", "it_staff", "admin"], default="employee")
    ap.add_argument("--copy", action="store_true", help="copy the token to the clipboard (Windows `clip`)")
    ap.add_argument("--list", action="store_true", help="list the demo users (no tokens)")
    args = ap.parse_args()
    settings = get_settings()
    users, _ = load_demo_users(settings)
    if args.list:
        for p in users.principals():
            print(f"{p.user_id:<20} role={p.role:<9} department={p.department}")
        return 0
    if not args.copy:
        print("This script never prints a token. Add --copy to put the token for the role on the clipboard.", file=sys.stderr)
        return 2
    try:
        token = read_token(settings, args.role)
    except IdentityConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    subprocess.run(["clip"], input=token.encode("ascii"), check=True)           # tokens are URL-safe ASCII
    print(f"The {args.role} token is on the clipboard. Clear it after use (copy something else).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
