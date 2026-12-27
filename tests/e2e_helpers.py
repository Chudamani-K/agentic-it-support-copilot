"""End-to-end helpers: a real uvicorn server in a child process, and the 'LLM' it runs on.

WHAT THESE TESTS ARE (and are not). `RealServer` starts `tests/e2e_server.py` in a separate process: the real FastAPI app,
real middleware, real SQLite / FAISS / checkpoint files, a real TCP socket, real multipart and chunked bodies, real process
restarts. The two things that are replaced are the ones that need the network or a download: the embedder and reranker
(the usual deterministic fakes) and the model. `EvidenceLLM` is NOT a model of Gemini. It is a small rule-based stand-in that
reads the evidence out of the prompt it is given and answers only from that evidence, so the journeys can check that what
the system retrieved, filtered and cited is what reaches the user. It says nothing about answer quality; only the live
evaluation (scripts/run_answer_eval.py) can.
"""
from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from copilot.agents.schemas import (AnswerOut, ClassifyOut, GradeOut, MemoryExtractOut, MemoryFact, RewriteOut,
                                    SupportedPoint, ValidateOut)
from copilot.llm.gemini import StructuredResult, Usage

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent / "src"
SERVER_SCRIPT = TESTS_DIR / "e2e_server.py"

_STOP = set("""a an and are as at be by can do does for from how i if in is it its me my of on or our so that the this to was we what when
where which who why will with you your should would could there their them then than these those into about have has had not
no yes please tell need want get use using""".split())
_EVIDENCE = re.compile(r"<evidence id=\"(?P<id>[^\"]+)\"[^>]*>\n(?P<text>.*?)\n</evidence>", re.S)
_MEMORY = re.compile(r"<user_memory id=\"(?P<id>[^\"]+)\"(?P<attrs>[^>]*)>\n(?P<text>.*?)\n</user_memory>", re.S)
_CATEGORY = re.compile(r"(?:category|title)=\"([^\"]*)\"")
_QUESTION = re.compile(r"<question>\n(?P<q>.*?)\n</question>", re.S)
_USER_MESSAGE = re.compile(r"<user_message>\n(?P<m>.*?)\n</user_message>", re.S)
_UNRELATED = re.compile(r"\b(cricket|football|weather|recipe|lasagne|movie|horoscope)\b", re.I)
_SELF = re.compile(r"\b(what is my name|what'?s my name|who am i|what do you (know|remember) about me|"
                  r"which (os|operating system) do i use)\b", re.I)
_NAME = re.compile(r"\bmy name is (?P<n>[A-Z][a-z]+)", re.I)
_OS = re.compile(r"\bI use (?P<o>(?:macOS|Windows|Linux|Ubuntu)[ \d.]*\d|(?:macOS|Windows|Linux|Ubuntu))", re.I)


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOP}


def _question(user: str) -> str:
    m = _QUESTION.search(user)
    return m.group("q") if m else ""


class EvidenceLLM:
    """Rule-based stand-in for Gemini that answers strictly from the evidence in the prompt (see the module docstring)."""

    def __init__(self, min_overlap: int = 2) -> None:
        self.min_overlap = min_overlap
        self.calls: list[dict] = []

    # the same interface as copilot.llm.gemini.GeminiClient
    def generate_structured(self, *, task, system, user, schema, temperature=0.0):
        self.calls.append({"task": task})
        out = getattr(self, f"_{task}")(user)
        assert isinstance(out, schema), (task, type(out), schema)
        return StructuredResult(out, Usage(10, 5), "evidence-llm")

    # --- tasks --------------------------------------------------------------------------------------------------------
    def _classify(self, user: str) -> ClassifyOut:
        q = _question(user)
        if _UNRELATED.search(q):
            return ClassifyOut(route="unrelated", reason="stand-in: off topic")
        return ClassifyOut(route="internal_it", memory_query=bool(_SELF.search(q)), reason="stand-in")

    def _best(self, user: str):
        q = words(_question(user))
        scored = [(len(q & words(m.group("text"))), m.group("id"), m.group("text")) for m in _EVIDENCE.finditer(user)]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return scored

    def _grade_private(self, user: str) -> GradeOut:
        scored = self._best(user)
        good = [s for s in scored if s[0] >= self.min_overlap]
        if not good:
            return GradeOut(verdict="insufficient", missing=["nothing relevant in the passages"])
        return GradeOut(verdict="sufficient", supported=[SupportedPoint(point="stand-in", chunk_ids=[good[0][1]])])

    def _rewrite(self, user: str) -> RewriteOut:
        return RewriteOut(query=_question(user) or "help")

    def _generate_answer(self, user: str) -> AnswerOut:
        memories = [(m.group("id"), (_CATEGORY.search(m.group("attrs")) or [None, ""])[1], m.group("text"))
                    for m in _MEMORY.finditer(user)]
        if memories and "<evidence id=" not in user:                                  # a memory-only answer
            q = _question(user).lower()
            wanted = {"name"} if "name" in q or "who am i" in q else {"device_os"} if re.search(r"\bos\b|operating system", q) else None
            usable = [m for m in memories if wanted is None or m[1] in wanted]
            if not usable:                                                            # nothing saved answers it: say so, cite nothing
                return AnswerOut(answer="", citations=[], nothing_saved=True)
            mid, _, text = usable[0]
            return AnswerOut(answer=f"From what you told me: {text} [{mid}].", citations=[mid])
        scored = self._best(user)
        if not scored or scored[0][0] < self.min_overlap:
            return AnswerOut(answer="I could not find that.", citations=[])
        _, cid, text = scored[0]
        first, _, rest = text.partition("\n")
        body = re.sub(r"\[REDACTED_SECRET\]", "(removed)", rest if "\u203a" in first and rest else text)   # drop the context header line
        return AnswerOut(answer=f"{' '.join(body.split())[:420]} [{cid}]", citations=[cid], used_internal=True)

    def _validate(self, user: str) -> ValidateOut:
        return ValidateOut(passed=True)

    def _memory_extract(self, user: str) -> MemoryExtractOut:
        m = _USER_MESSAGE.search(user)
        message = m.group("m") if m else ""
        facts = []
        if (n := _NAME.search(message)):
            facts.append(MemoryFact(category="name", text=f"Wants to be addressed as {n.group('n').title()}",
                                    quote=n.group(0)))
        if (o := _OS.search(message)):
            facts.append(MemoryFact(category="device_os", text=f"Uses {o.group('o').strip()}", quote=o.group(0)))
        return MemoryExtractOut(facts=facts)


# ----------------------------------------------------------------------------------------------------------------------
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class RealServer:
    """One real API process on 127.0.0.1 with its own data folder. `stop()` is a graceful shutdown (Ctrl+Break / SIGINT),
    `kill()` is an abrupt death (a crash); `start()` again is a restart on the same data."""

    def __init__(self, data_dir: Path, **env_overrides: str) -> None:
        self.data_dir = Path(data_dir)
        self.port = free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.env_overrides = env_overrides
        self.proc: subprocess.Popen | None = None
        self.log_path = self.data_dir.parent / f"{self.data_dir.name}-server.log"
        self.exit_code: int | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self, timeout: float = 90.0) -> "RealServer":
        assert self.proc is None, "already running"
        self.port = free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("GEMINI", "TAVILY", "DEMO_USERS"))}
        env["PYTHONPATH"] = os.pathsep.join([str(SRC_DIR), str(TESTS_DIR)])
        env["PYTHONUTF8"] = "1"
        env.update(self.env_overrides)
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        self.data_dir.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "ab")
        self._log = log
        self.proc = subprocess.Popen([sys.executable, str(SERVER_SCRIPT), "--data-dir", str(self.data_dir),
                                      "--port", str(self.port)], stdout=log, stderr=subprocess.STDOUT, env=env,
                                     creationflags=flags, cwd=str(self.data_dir.parent))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the server exited with code {self.proc.returncode} while starting:\n{self.log_text()[-2000:]}")
            try:
                if httpx.get(self.base_url + "/health", timeout=2.0).status_code == 200:
                    return self
            except httpx.HTTPError:
                time.sleep(0.2)
        self.kill()
        raise RuntimeError(f"the server did not become healthy in {timeout}s:\n{self.log_text()[-2000:]}")

    def stop(self, timeout: float = 20.0) -> int | None:
        """Graceful: the app's lifespan shutdown runs (connections closed, files flushed)."""
        if self.proc is None:
            return self.exit_code
        if self.proc.poll() is None:
            self.proc.send_signal(signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGINT)
            try:
                self.proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(10)
        return self._reap()

    def kill(self) -> None:
        """Abrupt: no shutdown code runs at all."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(10)
        self._reap()

    def _reap(self) -> int | None:
        self.exit_code = self.proc.returncode if self.proc is not None else self.exit_code
        self.proc = None
        try:
            self._log.close()
        except Exception:
            pass
        return self.exit_code

    def restart(self, *, graceful: bool = True) -> "RealServer":
        self.stop() if graceful else self.kill()
        return self.start()

    def log_text(self) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    # ------------------------------------------------------------------ requests
    def client(self, who: str | None = None, **kw) -> httpx.Client:
        headers = {"Authorization": f"Bearer {TOKENS[who]}"} if who else {}
        return httpx.Client(base_url=self.base_url, headers=headers, timeout=kw.pop("timeout", 60.0), **kw)

    def data_bytes(self) -> bytes:
        """Every file under the server's data folder, concatenated (databases, index, uploads, token file)."""
        data = b""
        for p in sorted(self.data_dir.rglob("*")):
            if p.is_file():
                try:
                    data += p.read_bytes()
                except OSError:
                    pass
        return data

    def files(self) -> list[str]:
        return sorted(p.relative_to(self.data_dir).as_posix() for p in self.data_dir.rglob("*") if p.is_file())


# fixed, obviously fake tokens for the demo users the test server knows (the shape of real ones)
TOKENS = {
    "emp": "itc_e2e_employee_sales_AAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "emp2": "itc_e2e_employee_sales2_BBBBBBBBBBBBBBBBBBBBBBBBBB",
    "hr": "itc_e2e_employee_hr_CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC",
    "staff": "itc_e2e_it_staff_it_DDDDDDDDDDDDDDDDDDDDDDDDDDDDD",
    "admin": "itc_e2e_admin_EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE",
}
USERS = [
    {"user_id": "emp-sales", "role": "employee", "department": "sales", "token": TOKENS["emp"]},
    {"user_id": "emp-sales-2", "role": "employee", "department": "sales", "token": TOKENS["emp2"]},
    {"user_id": "emp-hr", "role": "employee", "department": "hr", "token": TOKENS["hr"]},
    {"user_id": "staff-it", "role": "it_staff", "department": "it", "token": TOKENS["staff"]},
    {"user_id": "admin-1", "role": "admin", "department": "it", "token": TOKENS["admin"]},
]
USER_IDS = {"emp": "emp-sales", "emp2": "emp-sales-2", "hr": "emp-hr", "staff": "staff-it", "admin": "admin-1"}

# two small documents the journeys upload (the second is confidential and belongs to the IT department)
PRINTER_GUIDE = (
    "# Printer Queue Reset\n\n## Resetting a stuck print queue\n\n"
    "To reset a stuck print queue, open the Services console, restart the Print Spooler service and then delete the "
    "pending jobs in the PRINTERS folder. Contact the Service Desk if the spooler will not start.\n\n"
    "## Test account\n\nThe printer test account password: Tr0ub4dor&3-printer-demo\n")
BADGE_RUNBOOK = (
    "# Badge System Runbook\n\n## Rotating the badge reader master key\n\n"
    "To rotate the badge reader master key, sign in to the Badge Console as an IT administrator, open Reader Settings, "
    "select Rotate Master Key and confirm with a second administrator.\n")
FAKE_PASSWORD = "Tr0ub4dor&3-printer-demo"
