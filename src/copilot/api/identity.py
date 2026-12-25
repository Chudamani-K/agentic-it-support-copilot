"""Demo identities for the API. LOCAL DEMONSTRATION ONLY: this is not enterprise authentication.

What it is: bearer tokens, each mapped to one demo user (user_id, role, department). The server keeps only the SHA-256
digest of every token in memory and compares digests in constant time. The backend, never the request, decides who the
caller is: nothing in a body, query string or other header can set the identity.

What it is not: no passwords, SSO, MFA, token expiry or rotation, no revocation list, no per-token scopes, and the token
file is a plain local secret like `.env`. Enterprise auth would replace `authenticate()` in `deps.py` and nothing else.

Where tokens come from (never from code, never printed or logged):
  1. env DEMO_USERS_JSON: a JSON list of {"user_id", "role", "department", "token" or "token_sha256"}; or
  2. the file `data/demo_users.json` (git-ignored). It is generated on first start with one user per role and random
     tokens. `scripts/api_token.py --role admin --copy` puts a token on the clipboard without printing it.
"""
import hashlib
import hmac
import json
import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

from copilot.auth import ROLES
from copilot.config import Settings

TOKEN_PREFIX = "itc_"
_USER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,63}$")
_DEPARTMENT = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
MIN_TOKEN_LEN = 24
DEFAULT_USERS = (("demo-employee", "employee", "sales"), ("demo-it", "it_staff", "it"), ("demo-admin", "admin", "it"))


class IdentityConfigError(ValueError):
    """The demo user configuration is invalid. Messages name the problem and the entry number, never a token."""


@dataclass(frozen=True)
class Principal:
    user_id: str
    role: str
    department: str


def token_digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


class DemoUsers:
    def __init__(self, entries: list[dict]) -> None:
        records: list[tuple[bytes, Principal]] = []
        seen_ids: set[str] = set()
        for n, e in enumerate(entries, start=1):
            if not isinstance(e, dict):
                raise IdentityConfigError(f"demo user #{n}: expected an object")
            user_id, role, dept = str(e.get("user_id", "")), str(e.get("role", "")), str(e.get("department", ""))
            if not _USER_ID.match(user_id):
                raise IdentityConfigError(f"demo user #{n}: invalid user_id")
            if role not in ROLES:
                raise IdentityConfigError(f"demo user #{n}: role must be one of {ROLES}")
            if not _DEPARTMENT.match(dept):
                raise IdentityConfigError(f"demo user #{n}: invalid department")
            if user_id in seen_ids:
                raise IdentityConfigError(f"demo user #{n}: duplicate user_id")
            seen_ids.add(user_id)
            if e.get("token_sha256"):
                hexdigest = str(e["token_sha256"]).lower()
                if not _HEX64.match(hexdigest):
                    raise IdentityConfigError(f"demo user #{n}: token_sha256 must be 64 hex characters")
                digest = bytes.fromhex(hexdigest)
            elif e.get("token"):
                token = str(e["token"])
                if len(token) < MIN_TOKEN_LEN:
                    raise IdentityConfigError(f"demo user #{n}: token must be at least {MIN_TOKEN_LEN} characters")
                digest = token_digest(token)
            else:
                raise IdentityConfigError(f"demo user #{n}: needs a token or a token_sha256")
            if any(hmac.compare_digest(digest, d) for d, _ in records):
                raise IdentityConfigError(f"demo user #{n}: its token is already used by another user")
            records.append((digest, Principal(user_id, role, dept)))
        if not records:
            raise IdentityConfigError("no demo users are configured")
        self._records = records

    def authenticate(self, token: str) -> Principal | None:
        """Constant-time lookup: every stored digest is compared (no early exit) with hmac.compare_digest."""
        presented = token_digest(token)
        found: Principal | None = None
        for digest, principal in self._records:
            if hmac.compare_digest(digest, presented):
                found = principal
        return found

    def principals(self) -> list[Principal]:
        return [p for _, p in self._records]

    def __len__(self) -> int:
        return len(self._records)


def _parse(raw: str) -> list[dict]:
    try:
        data = json.loads(raw)
    except ValueError:
        raise IdentityConfigError("demo users: not valid JSON") from None
    if isinstance(data, dict):
        data = data.get("users")
    if not isinstance(data, list):
        raise IdentityConfigError("demo users: expected a JSON list (or an object with a 'users' list)")
    return data


def _generate(path: Path) -> None:
    users = [{"user_id": u, "role": r, "department": d, "token": TOKEN_PREFIX + secrets.token_urlsafe(32)}
             for u, r, d in DEFAULT_USERS]
    payload = {"_note": "LOCAL DEMO TOKENS. Treat like .env: never commit, never paste into chat or logs. "
                        "Delete this file to generate new ones.", "users": users}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def load_demo_users(settings: Settings) -> tuple[DemoUsers, str]:
    """Returns (users, source) where source is 'env', 'file' or 'generated'. Creates the file when nothing is configured."""
    if settings.demo_users_json is not None and settings.demo_users_json.get_secret_value().strip():
        return DemoUsers(_parse(settings.demo_users_json.get_secret_value())), "env"
    path = settings.demo_users_path
    generated = not path.exists()
    if generated:
        _generate(path)
    try:
        return DemoUsers(_parse(path.read_text(encoding="utf-8-sig"))), "generated" if generated else "file"
    except IdentityConfigError as exc:
        raise IdentityConfigError(f"{exc} (file {path.name}; delete it to generate a new one)") from None


def read_token(settings: Settings, role: str) -> str:
    """For local tooling (scripts/api_token.py, scripts/verify_phase6.py): the plaintext token of the first demo user with
    this role, from the users file. Raises if the file stores only digests. The caller must not print the result."""
    entries = _parse(settings.demo_users_path.read_text(encoding="utf-8-sig"))
    for e in entries:
        if e.get("role") == role and e.get("token"):
            return str(e["token"])
    raise IdentityConfigError(f"no demo user with role {role!r} and a stored token in {settings.demo_users_path.name}")
