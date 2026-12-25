from __future__ import annotations

import numpy as np
from envs import Env
from copilot.auth import scope_for
from copilot.config import Settings
from copilot.retrieval.bm25 import Bm25Cache
from copilot.retrieval.dense import DenseRetriever
from copilot.retrieval.retriever import HybridRetriever

VPN = ("# VPN Guide\n\n## Connect\n\nTo connect to the VPN open the GlobalConnect client and press Connect.\n\n"
       "## Errors\n\n| Code | Meaning |\n|---|---|\n| GC-5003 | Gateway unreachable |\n| GC-4001 | Authentication failed |\n")
MFA = ("# MFA Guide\n\n## New phone\n\nTo move the authenticator to a new phone enable cloud backup first.\n\n"
       "## Recovery\n\nAsk the service desk for a temporary access pass if the phone is lost.\n")
HR = "# HR Handbook\n\n## Leave\n\nEmployees request annual leave in the HR portal. VPN access continues during leave.\n"
RUNBOOK = ("# Service Desk Runbook\n\n## Firewall\n\nRotate the firewall admin credentials in the vault. "
           "GC-5003 means the VPN gateway is unreachable; escalate to the network team.\n")
NOTICE = "# Public Notice\n\nThe office wifi guest network is open to visitors. VPN is not needed for guest wifi.\n"

CORPUS = [  # (filename, text, category, department, access_level)
    ("vpn.txt", VPN, "Network", "all", "internal"),
    ("mfa.txt", MFA, "Security", "all", "internal"),
    ("hr.txt", HR, "HR", "hr", "internal"),
    ("runbook.txt", RUNBOOK, "Runbook", "it", "confidential"),
    ("notice.txt", NOTICE, "General", "all", "public"),
]

SCOPES = {
    "employee_it": scope_for("employee", "it"),
    "employee_hr": scope_for("employee", "hr"),
    "it_staff_it": scope_for("it_staff", "it"),
    "admin": scope_for("admin", "it"),
}


class FakeReranker:
    """Deterministic stand-in for the cross-encoder: scores by overlap with the query words."""
    model_name = "fake-reranker"

    def __init__(self):
        self.calls = 0

    def score(self, query, texts):
        self.calls += 1
        q = set(query.lower().split())
        return [float(len(q & set(t.lower().replace("|", " ").split()))) for t in texts]


class Stack:
    def __init__(self, env: Env, reranker=None):
        self.env = env
        self.reranker = reranker or FakeReranker()
        self.retriever = HybridRetriever(env.conn, env.embedder, env.store, env.settings, self.reranker)

    @property
    def dense(self) -> DenseRetriever:
        return self.retriever.dense

    @property
    def cache(self) -> Bm25Cache:
        return self.retriever.bm25_cache


def load(env: Env, corpus=CORPUS):
    ids = {}
    for name, text, category, department, level in corpus:
        r = env.service.ingest(text.encode(), name, category=category, department=department, access_level=level)
        assert r.status == "indexed", r
        ids[name] = r.document_id
    return ids


