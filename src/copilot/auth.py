"""Demo roles and authorization scopes.

DEMONSTRATION ONLY: roles here are not enterprise authentication (no SSO, no MFA, no token rotation).
What is production-shaped is *where* authorization happens: the backend turns (role, department)
into an AuthScope, and SQLite decides which documents that scope may see, before any retrieved
text can reach the graph or an LLM. FAISS and BM25 never decide access.

Rules (docs/PHASE1_ARCHITECTURE.md §7):
  employee : public (any department); internal (own department or "all")
  it_staff : the same, plus confidential documents of own department or "all"
  admin    : everything
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

ROLES = ("employee", "it_staff", "admin")
ALL_DEPARTMENTS = "all"


@dataclass(frozen=True)
class AuthScope:
    """A set of (access_level, departments) rules; departments=None means any department."""

    rules: tuple[tuple[str, tuple[str, ...] | None], ...]

    @property
    def key(self) -> str:
        """Stable short id of the scope; scopes with equal rules share caches."""
        canonical = json.dumps(self.rules, sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(canonical.encode(), usedforsecurity=False).hexdigest()[:12]

    def sql(self, alias: str = "d") -> tuple[str, list]:
        """SQL condition (on the documents table alias) that a searchable document must satisfy."""
        if not self.rules:
            return "0", []
        clauses: list[str] = []
        params: list = []
        for level, departments in self.rules:
            if departments is None:
                clauses.append(f"{alias}.access_level = ?")
                params.append(level)
            else:
                marks = ",".join("?" * len(departments))
                clauses.append(f"({alias}.access_level = ? AND {alias}.department IN ({marks}))")
                params.extend([level, *departments])
        return f"({alias}.status = 'indexed' AND ({' OR '.join(clauses)}))", params

    def allows(self, access_level: str, department: str) -> bool:
        """Python mirror of `sql()`, used by tests as an independent oracle."""
        return any(
            access_level == level and (departments is None or department in departments)
            for level, departments in self.rules
        )


def _norm(values) -> tuple[str, ...]:
    return tuple(sorted(set(values)))


def scope_for(role: str, department: str) -> AuthScope:
    department = (department or ALL_DEPARTMENTS).strip() or ALL_DEPARTMENTS
    own = _norm([department, ALL_DEPARTMENTS])
    if role == "admin":
        return AuthScope((("confidential", None), ("internal", None), ("public", None)))
    if role == "it_staff":
        return AuthScope((("confidential", own), ("internal", own), ("public", None)))
    if role == "employee":
        return AuthScope((("internal", own), ("public", None)))
    raise ValueError(f"unknown role {role!r}; expected one of {ROLES}")
