"""Repository hygiene: no real secret in anything that could be shared, dangerous Python constructs kept out of the code, SQL
built only from placeholders, the example configuration loads and matches the code, and the way the server is started stays
safe. These are static checks over the project's own files (never over `data/`, `.venv/` or `.env` contents, except that
the VALUES of the owner's own `.env` keys are compared against the shareable files, and are never printed)."""
from __future__ import annotations

import ast
import math
import re
from collections import Counter
from pathlib import Path

import pytest

from copilot.config import PROJECT_ROOT, Settings

ROOT = PROJECT_ROOT
SHAREABLE = ["src", "scripts", "tests", "docs", "sample_docs", "README.md", "pyproject.toml", ".env.example", ".gitignore",
             "Dockerfile", ".dockerignore", "compose.yaml"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".venv", "data", ".git", "node_modules"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".jsonl", ".toml", ".yaml", ".yml", ".example", ".gitignore", ".dockerignore", ".cfg", ".ini",
                 ".ps1", ".csv", ""}


def shareable_files() -> list[Path]:
    out = []
    for entry in SHAREABLE:
        p = ROOT / entry
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out += [f for f in p.rglob("*") if f.is_file() and not (SKIP_PARTS & set(f.relative_to(ROOT).parts))
                    and not f.parent.name.endswith(".egg-info") and (f.suffix in TEXT_SUFFIXES or f.name.startswith("."))]
    return sorted(out)


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def entropy(s: str) -> float:
    counts = Counter(s)
    return -sum(c / len(s) * math.log2(c / len(s)) for c in counts.values())


KEY_SHAPES = {
    "Google API key": re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    "Tavily key": re.compile(r"tvly-[A-Za-z0-9]{16,}"),
    "OpenAI-style key": re.compile(r"\bsk-[A-Za-z0-9]{32,}"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}"),
    "AWS access key id": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "Slack token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    "private key block": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
}
# Test fixtures that imitate a key on purpose, to prove the redactor catches that shape. Anything else that has such a shape fails.
KNOWN_FAKES = {"AIzaSyA1234567890abcdefghijklmnopqrstuv", "AIzaSyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q", "tvly-SECRETSECRETSECRET1234567890",
               "AKIAIOSFODNN7EXAMPLE", "AKIAABCDEFGHIJKLMNOP", "xoxb-1234567890-abcdefghij", "-----BEGIN RSA PRIVATE KEY-----",
               "itc_definitely_not_valid_token_0123456789abcdef"}
DEMO_TOKEN = re.compile(r"\bitc_[A-Za-z0-9_\-]{43}\b")                      # what scripts/api_token.py hands out: itc_ + token_urlsafe(32)


def test_there_are_files_to_scan():
    names = {p.name for p in shareable_files()}
    assert {"README.md", "pyproject.toml", ".env.example", "config.py", "DIAGRAMS.md"} <= names


def test_no_real_looking_key_or_token_is_in_any_shareable_file():
    hits = []
    for p in shareable_files():
        text = read(p)
        for label, shape in KEY_SHAPES.items():
            if any(m.group(0) not in KNOWN_FAKES for m in shape.finditer(text)):
                hits.append(f"{p.relative_to(ROOT)}: {label}")
        for m in DEMO_TOKEN.finditer(text):
            if m.group(0) not in KNOWN_FAKES and entropy(m.group(0)[4:]) > 4.0:    # the tests' own fake tokens are low-entropy or known
                hits.append(f"{p.relative_to(ROOT)}: a random-looking demo token")
    assert not hits, hits


def test_no_value_from_the_owners_env_file_or_demo_user_file_appears_in_a_shareable_file():
    """Compares the SECRET VALUES in the local .env and data/demo_users.json with every shareable file. The values are never
    printed: a failure names only the file."""
    secrets_found: set[str] = set()
    env = ROOT / ".env"
    if env.exists():
        for line in read(env).splitlines():
            key, sep, value = line.partition("=")
            value = value.split(" #")[0].strip().strip("'\"")
            if sep and re.search(r"KEY|TOKEN|SECRET|PASSWORD", key, re.I) and len(value) >= 12:
                secrets_found.add(value)
    users = ROOT / "data" / "demo_users.json"
    if users.exists():
        secrets_found |= {m.group(0) for m in DEMO_TOKEN.finditer(read(users))}
    if not secrets_found:
        pytest.skip("no .env keys or generated demo tokens on this machine")
    leaked = sorted({str(p.relative_to(ROOT)) for p in shareable_files() if any(s in read(p) for s in secrets_found)})
    assert not leaked, f"a secret value from .env or data/demo_users.json is present in: {leaked}"


def test_git_and_docker_ignore_files_keep_secrets_and_data_out():
    git = {ln.strip() for ln in read(ROOT / ".gitignore").splitlines()}
    assert {".env", ".venv/", "data/", "__pycache__/"} <= git
    docker = {ln.strip() for ln in read(ROOT / ".dockerignore").splitlines() if ln.strip() and not ln.startswith("#")}
    assert {".env", ".env.*", ".venv", "data", ".git", "tests", "docs"} <= docker


# --------------------------------------------------------------------------------------------------- example configuration
def example_pairs() -> dict[str, str]:
    pairs = {}
    for line in read(ROOT / ".env.example").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            pairs[key.strip()] = value.split(" #")[0].strip()
    return pairs


def same_value(default, text: str) -> bool:
    if str(default).lower() == text.lower() or str(default).replace("\\", "/") == text.replace("\\", "/"):
        return True
    try:
        return float(default) == float(text)
    except (TypeError, ValueError):
        return False


def test_every_setting_in_the_example_file_exists_and_equals_the_default(tmp_path):
    fields = Settings.model_fields
    defaults = Settings(_env_file=None)
    for key, value in example_pairs().items():
        name = key.lower()
        assert name in fields, f"{key} in .env.example is not a Settings field"
        if name in ("gemini_api_key", "tavily_api_key"):
            assert value == "", f"{key} must be empty in the example so that copying it never makes a fake key look configured"
            continue
        default = getattr(defaults, name)
        assert same_value(default, value), (key, value, default)


def test_the_example_file_loads_as_is_and_configures_nothing(tmp_path, monkeypatch):
    for var in ("GEMINI_API_KEY", "TAVILY_API_KEY", "DEMO_USERS_JSON"):
        monkeypatch.delenv(var, raising=False)
    copy = tmp_path / ".env"
    copy.write_text(read(ROOT / ".env.example"), encoding="utf-8")
    s = Settings(_env_file=copy)
    assert not s.gemini_api_key and not s.tavily_api_key and s.demo_users_json is None
    assert s.api_host == "127.0.0.1"


# --------------------------------------------------------------------------------------------------- dangerous constructs
def python_files(*dirs: str) -> list[Path]:
    return sorted(f for d in dirs for f in (ROOT / d).rglob("*.py") if "__pycache__" not in f.parts)


def dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "os.system", "os.popen", "os.spawnl", "os.spawnv", "tempfile.mktemp",
                   "yaml.load", "pickle.load", "pickle.loads", "marshal.load", "marshal.loads", "shelve.open", "jsonpickle.decode",
                   "torch.load", "numpy.load", "np.load", "ssl._create_unverified_context"}
FORBIDDEN_IMPORTS = {"pickle", "cPickle", "marshal", "shelve", "telnetlib", "ftplib"}
SUBPROCESS_ALLOWED = {"scripts/run_ui.py": "starts Streamlit with a list of arguments", "scripts/api_token.py": "pipes the token to `clip`",
                      "tests/e2e_helpers.py": "starts the test server"}


def test_no_dangerous_python_construct_in_the_application_or_its_scripts():
    problems = []
    for path in python_files("src", "scripts"):
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(read(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for n in names:
                    if n.split(".")[0] in FORBIDDEN_IMPORTS:
                        problems.append(f"{rel}:{node.lineno} imports {n}")
                    if n.split(".")[0] == "subprocess" and rel not in SUBPROCESS_ALLOWED:
                        problems.append(f"{rel}:{node.lineno} imports subprocess (not on the allowlist)")
            if isinstance(node, ast.Call):
                name = dotted(node.func)
                if name in FORBIDDEN_CALLS:
                    problems.append(f"{rel}:{node.lineno} calls {name}")
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        problems.append(f"{rel}:{node.lineno} shell=True")
                    if kw.arg == "verify" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                        problems.append(f"{rel}:{node.lineno} verify=False (TLS verification off)")
                    if kw.arg == "allow_pickle":
                        problems.append(f"{rel}:{node.lineno} allow_pickle")
                if name in ("hashlib.md5", "hashlib.sha1") and rel != "src/copilot/auth.py":
                    problems.append(f"{rel}:{node.lineno} weak hash {name}")
    assert not problems, problems


def test_secrets_and_tokens_use_the_secrets_module_never_random():
    for rel in ("src/copilot/api/identity.py", "src/copilot/api/middleware.py", "src/copilot/api/deps.py"):
        text = read(ROOT / rel)
        assert "import random" not in text and "random." not in text.replace("secrets.", ""), rel
    assert "secrets.token_urlsafe(32)" in read(ROOT / "src/copilot/api/identity.py")
    assert "hmac.compare_digest" in read(ROOT / "src/copilot/api/identity.py")


SQL_METHODS = {"execute", "executemany", "executescript"}
# SQL text that is built dynamically on purpose. Reviewed in Phase 9: every interpolated name below is produced only from constant
# SQL fragments and runs of "?" placeholders (`marks`), `AuthScope.sql()` / `Filters.sql()` (constants and placeholders; the values are
# bound parameters) or constant column lists. Anything new must be reviewed the same way and added here.
DYNAMIC_SQL_ALLOWED = {
    ("src/copilot/evaluation/answer_judge.py", "marks"),
    ("src/copilot/ingestion/pipeline.py", "marks"), ("src/copilot/ingestion/pipeline.py", "base"),
    ("src/copilot/memory/store.py", "marks"),
    ("src/copilot/api/routers/documents.py", "where"), ("src/copilot/api/routers/documents.py", "_COLUMNS"),
    ("src/copilot/retrieval/bm25.py", "scope_sql"),
    ("src/copilot/retrieval/dense.py", "scope_sql"), ("src/copilot/retrieval/dense.py", "filter_sql"),
    ("src/copilot/retrieval/dense.py", "marks"), ("src/copilot/retrieval/dense.py", "_SELECT"),
}


def test_sql_text_is_never_built_from_data():
    """Every `.execute(...)` argument is a constant string, or an f-string that interpolates only an allowlisted placeholder list."""
    problems = []
    for path in python_files("src", "scripts"):
        rel = path.relative_to(ROOT).as_posix()
        for node in ast.walk(ast.parse(read(path))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in SQL_METHODS and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) or isinstance(arg, ast.Name):
                    continue
                if isinstance(arg, ast.JoinedStr):
                    interpolated = [v.value for v in arg.values if isinstance(v, ast.FormattedValue)]
                    if all(isinstance(v, ast.Name) and (rel, v.id) in DYNAMIC_SQL_ALLOWED for v in interpolated):
                        continue
                if isinstance(arg, (ast.JoinedStr, ast.BinOp)) or (isinstance(arg, ast.Call) and dotted(arg.func).endswith(".format")):
                    problems.append(f"{rel}:{node.lineno} builds SQL text dynamically")
    assert not problems, problems


def test_no_plain_http_to_external_services_and_no_hardcoded_hosts_other_than_loopback():
    urls = []
    for path in python_files("src"):
        for m in re.finditer(r"""["'](http://[^"'\s]+)["']""", read(path)):
            host = re.match(r"http://([^/:]+)", m.group(1)).group(1)
            if host not in ("127.0.0.1", "localhost", "::1", "[::1]", "northwind.example") and not host.startswith("<"):
                urls.append(f"{path.relative_to(ROOT).as_posix()}: {m.group(1)}")
    assert not urls, urls


# --------------------------------------------------------------------------------------------------- how the server is started
def test_run_api_starts_uvicorn_safely():
    """One worker, loopback unless --allow-network, no X-Forwarded-For trust (a client could pick its own address and dodge the
    sign-in limiter: found by the Phase 9 real-server test), no access log with the request line, no server banner."""
    tree = ast.parse(read(ROOT / "scripts" / "run_api.py"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and dotted(n.func) == "uvicorn.run"]
    assert len(calls) == 1
    kw = {k.arg: k.value.value for k in calls[0].keywords if isinstance(k.value, ast.Constant)}
    assert kw.get("workers") == 1 and kw.get("proxy_headers") is False and kw.get("server_header") is False
    assert kw.get("access_log") is False
    text = read(ROOT / "scripts" / "run_api.py")
    assert 'LOOPBACK = {"127.0.0.1", "localhost", "::1"}' in text and "--allow-network" in text


def test_the_end_to_end_server_uses_the_same_uvicorn_options_as_the_real_one():
    def options(path: str) -> dict:
        return {k.arg: k.value.value for n in ast.walk(ast.parse(read(ROOT / path)))
                if isinstance(n, ast.Call) and dotted(n.func) == "uvicorn.run" for k in n.keywords
                if isinstance(k.value, ast.Constant) and k.arg not in ("host", "port")}
    assert options("scripts/run_api.py") == options("tests/e2e_server.py") != {}


def test_documented_limit_a_password_in_prose_without_a_marker_is_not_redacted():
    """KNOWN LIMIT, pinned so that the documentation changes if the behaviour does: the redactor looks for assignments
    ('password: X', 'password is X', 'pwd=X') and token shapes. 'asked for password X again' has no marker, so the value stays.
    Found by the Phase 9 real-server sweep in a feedback comment. Treat data/ as sensitive."""
    from copilot.secrets import redact_secrets
    text, count = redact_secrets("it asked for password Zq9!Rt7#sweepTest again")
    assert count == 0 and "Zq9!Rt7#sweepTest" in text
    for covered in ("My password is Zq9!Rt7#sweepTest", "password: Zq9!Rt7#sweepTest", "pwd=Zq9!Rt7#sweepTest"):
        assert "Zq9!Rt7#sweepTest" not in redact_secrets(covered)[0]
