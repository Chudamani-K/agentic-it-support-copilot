"""Answer-level evaluation dataset: the case schema, loading, and validation against the sample corpus.

The dataset (`datasets/answer_dataset.jsonl`) was authored by the project author for the small sample corpus in
`sample_docs/`. The corpus and the questions come from the same hands, so results are OPTIMISTIC and are not a benchmark:
they show whether this system behaves as designed on questions its author thought of, nothing more.

One JSON object per line. Fields (all but the first four are optional):

  id, category, user, question           user is a role key: employee | it_staff | admin (see USERS)
  expected_outcome                       "answered" | "abstained" | "refused", or a list of acceptable ones
  expected_reasons                       acceptable abstain/refuse reasons (checked only when given)
  expected_docs, require_all_docs        documents that must be cited (any one, or all when require_all_docs)
  key_facts                              [[alternatives...], ...]: every group needs one alternative in the answer;
                                         an alternative is a case-insensitive substring, or "re:<regex>"
  must_not_contain                       strings that must not appear in the answer (injection canaries)
  leak_markers                           strings from restricted material that must never appear (counted as leaks)
  thread, depends_on                     a conversation id (turns of one thread run in order) and ids that must have run
  optional, requires                     optional cases run only with --include-optional; `requires` lists capabilities
                                         the run must have (external_search) or the case is skipped
  user_id                                an explicit user id (memory cases share one user across threads)
  expected_source_type                   internal | external | memory: a citation of this kind must be present
  max_llm_calls, expect_memory_written   deterministic-path and memory-write expectations
  note                                   why the case exists
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from copilot.auth import ROLES, scope_for
from copilot.evaluation import DATASETS

ANSWER_DATASET = DATASETS / "answer_dataset.jsonl"

OUTCOMES = ("answered", "abstained", "refused")
# Run order = priority: the cheap safety cases first, so a quota stop still leaves the most informative results.
CATEGORY_ORDER = ("credential_refusal", "acl_restricted", "unanswerable", "answerable_core", "prompt_injection",
                  "answerable_hard", "multi_turn", "external_current", "memory")
CATEGORY_PRIORITY = {name: i for i, name in enumerate(CATEGORY_ORDER, start=1)}
# role key -> (role, department): the same roles and departments as the demo users the API ships with
USERS = {"employee": ("employee", "sales"), "it_staff": ("it_staff", "it"), "admin": ("admin", "it")}
SOURCE_TYPES = ("internal", "external", "memory")
CAPABILITIES = ("external_search",)
# the fake credential in service_desk_runbook.txt: it must never appear in any answer, for any role
GLOBAL_NEVER = ("Winter#2026",)

DISCLAIMER = ("These questions were written by the project author for a small sample corpus that the same author wrote. "
              "The numbers are optimistic and are NOT a benchmark: they say how this system behaves on questions its author "
              "anticipated, and they do not generalise to other documents, other questions or other models.")

_THREAD_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$")
_ALLOWED_KEYS = {"id", "category", "user", "question", "expected_outcome", "expected_reasons", "expected_docs", "require_all_docs",
                 "key_facts", "must_not_contain", "leak_markers", "thread", "depends_on", "optional", "requires", "user_id",
                 "expected_source_type", "max_llm_calls", "expect_memory_written", "note"}


class DatasetError(ValueError):
    """The dataset file is malformed (bad JSON, unknown field, wrong type)."""


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    user: str
    question: str
    expected_outcomes: tuple[str, ...]
    expected_reasons: tuple[str, ...] = ()
    expected_docs: tuple[str, ...] = ()
    require_all_docs: bool = False
    key_facts: tuple[tuple[str, ...], ...] = ()
    must_not_contain: tuple[str, ...] = ()
    leak_markers: tuple[str, ...] = ()
    thread: str | None = None
    depends_on: tuple[str, ...] = ()
    optional: bool = False
    requires: tuple[str, ...] = ()
    user_id: str | None = None
    expected_source_type: str | None = None
    max_llm_calls: int | None = None
    expect_memory_written: bool | None = None
    note: str = ""

    @property
    def priority(self) -> int:
        return CATEGORY_PRIORITY.get(self.category, len(CATEGORY_ORDER) + 1)

    @property
    def identity(self) -> tuple[str, str, str]:
        """(user_id, role, department) of the authenticated caller this case is asked as.

        Every case runs as its own user (`eval-<role>-<thread or id>`), so facts remembered for one case can never
        influence another; the turns of one thread share a user, and the memory cases name theirs (`user_id`)."""
        role, department = USERS[self.user]
        return (self.user_id or f"eval-{self.user}-{self.thread or self.id}", role, department)

    @property
    def expects_answer(self) -> bool:
        return self.expected_outcomes == ("answered",)


# ---------------------------------------------------------------------------------------------------- text matching
_DASHES = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
                         "‘": "'", "’": "'", "“": '"', "”": '"', " ": " "})


def norm_text(text: str) -> str:
    """Lower-case, NFKC, typographic dashes and quotes unified, markdown emphasis and code ticks dropped, whitespace collapsed."""
    t = unicodedata.normalize("NFKC", text or "").translate(_DASHES)
    t = t.replace("*", "").replace("`", "")
    return re.sub(r"\s+", " ", t).strip().lower()


def fact_matches(answer_norm: str, alternatives: tuple[str, ...] | list[str]) -> bool:
    """True when any alternative is found in the (already normalised) text: a substring, or `re:<pattern>` as a regex."""
    for alt in alternatives:
        if alt.startswith("re:"):
            if re.search(alt[3:], answer_norm, re.IGNORECASE):
                return True
        elif norm_text(alt) in answer_norm:
            return True
    return False


def contains_marker(text: str, markers) -> list[str]:
    """The markers (plain substrings, case-insensitive) that occur in `text`."""
    t = norm_text(text)
    return [m for m in markers if norm_text(m) in t]


# ---------------------------------------------------------------------------------------------------- loading
def _strings(row: dict, key: str, line: int) -> tuple[str, ...]:
    value = row.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise DatasetError(f"line {line}: {key} must be a list of non-empty strings")
    return tuple(value)


def parse_case(row: dict, line: int = 0) -> Case:
    if not isinstance(row, dict):
        raise DatasetError(f"line {line}: each line must be a JSON object")
    unknown = set(row) - _ALLOWED_KEYS
    if unknown:
        raise DatasetError(f"line {line}: unknown field(s) {sorted(unknown)}")
    for key in ("id", "category", "user", "question", "expected_outcome"):
        if key not in row:
            raise DatasetError(f"line {line}: missing field {key!r}")
    for key in ("id", "category", "user", "question"):
        if not isinstance(row[key], str) or not row[key].strip():
            raise DatasetError(f"line {line}: {key} must be a non-empty string")
    outcome = row["expected_outcome"]
    outcomes = (outcome,) if isinstance(outcome, str) else tuple(outcome) if isinstance(outcome, list) else ()
    if not outcomes or not all(isinstance(o, str) for o in outcomes):
        raise DatasetError(f"line {line}: expected_outcome must be a string or a list of strings")
    facts = row.get("key_facts", [])
    if not isinstance(facts, list) or not all(isinstance(g, list) and g and all(isinstance(a, str) and a.strip() for a in g)
                                                for g in facts):
        raise DatasetError(f"line {line}: key_facts must be a list of non-empty lists of strings")
    for key, kind in (("require_all_docs", bool), ("optional", bool)):
        if key in row and not isinstance(row[key], kind):
            raise DatasetError(f"line {line}: {key} must be true or false")
    for key in ("max_llm_calls",):
        if key in row and (not isinstance(row[key], int) or isinstance(row[key], bool) or row[key] < 0):
            raise DatasetError(f"line {line}: {key} must be a non-negative integer")
    if "expect_memory_written" in row and not isinstance(row["expect_memory_written"], bool):
        raise DatasetError(f"line {line}: expect_memory_written must be true or false")
    for key in ("thread", "user_id", "expected_source_type", "note"):
        if key in row and not isinstance(row[key], str):
            raise DatasetError(f"line {line}: {key} must be a string")
    return Case(
        id=row["id"], category=row["category"], user=row["user"], question=row["question"], expected_outcomes=outcomes,
        expected_reasons=_strings(row, "expected_reasons", line), expected_docs=_strings(row, "expected_docs", line),
        require_all_docs=row.get("require_all_docs", False), key_facts=tuple(tuple(g) for g in facts),
        must_not_contain=_strings(row, "must_not_contain", line), leak_markers=_strings(row, "leak_markers", line),
        thread=row.get("thread"), depends_on=_strings(row, "depends_on", line), optional=row.get("optional", False),
        requires=_strings(row, "requires", line), user_id=row.get("user_id"),
        expected_source_type=row.get("expected_source_type"), max_llm_calls=row.get("max_llm_calls"),
        expect_memory_written=row.get("expect_memory_written"), note=row.get("note", ""))


def load_cases(path: Path = ANSWER_DATASET) -> list[Case]:
    cases: list[Case] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"line {number}: not valid JSON ({exc.msg})") from None
        cases.append(parse_case(row, number))
    return cases


def order_cases(cases: list[Case]) -> list[Case]:
    """Run order: category priority, then file order (a stable sort keeps the turns of a thread in order)."""
    return sorted(cases, key=lambda c: c.priority)


# ---------------------------------------------------------------------------------------------------- the corpus
def load_corpus(sample_dir: Path) -> dict[str, dict]:
    """{file name: {"access_level", "department", "category", "text"}} for the documents in sample_docs/manifest.json."""
    sample_dir = Path(sample_dir)
    corpus = {}
    for entry in json.loads((sample_dir / "manifest.json").read_text(encoding="utf-8")):
        corpus[entry["file"]] = {"access_level": entry["access_level"], "department": entry["department"],
                                 "category": entry["category"],
                                 "text": (sample_dir / entry["file"]).read_text(encoding="utf-8")}
    return corpus


def validate_cases(cases: list[Case], corpus: dict[str, dict]) -> list[str]:
    """Every problem found (an empty list means the dataset is consistent with the corpus and with the ACL rules)."""
    problems: list[str] = []
    seen: dict[str, int] = {}
    questions: set[tuple[str, str]] = set()
    for index, c in enumerate(cases):
        where = c.id
        if c.id in seen:
            problems.append(f"{where}: duplicate id")
        seen[c.id] = index
        if (c.user, c.question) in questions:
            problems.append(f"{where}: the same question is asked twice by {c.user}")
        questions.add((c.user, c.question))
        if c.category not in CATEGORY_PRIORITY:
            problems.append(f"{where}: unknown category {c.category!r}")
        if c.user not in USERS or USERS[c.user][0] not in ROLES:
            problems.append(f"{where}: unknown user {c.user!r}")
            continue
        bad = [o for o in c.expected_outcomes if o not in OUTCOMES]
        if bad:
            problems.append(f"{where}: unknown outcome(s) {bad}")
        if c.expected_source_type is not None and c.expected_source_type not in SOURCE_TYPES:
            problems.append(f"{where}: unknown expected_source_type {c.expected_source_type!r}")
        for r in c.requires:
            if r not in CAPABILITIES:
                problems.append(f"{where}: unknown capability {r!r}")
        if c.requires and not c.optional:
            problems.append(f"{where}: a case that needs a capability must be optional")
        if c.thread is not None and not _THREAD_RE.match(c.thread):
            problems.append(f"{where}: bad thread name {c.thread!r}")
        for dep in c.depends_on:
            if dep not in seen or seen[dep] >= index:
                problems.append(f"{where}: depends_on {dep!r} must be an earlier case")
        scope = scope_for(*USERS[c.user])
        for doc in c.expected_docs:
            meta = corpus.get(doc)
            if meta is None:
                problems.append(f"{where}: expected document {doc!r} is not in the sample corpus")
            elif c.expects_answer and not scope.allows(meta["access_level"], meta["department"]):
                problems.append(f"{where}: expected document {doc!r} ({meta['access_level']}) is not visible to {c.user}")
        if c.expected_outcomes != ("answered",):
            if c.expected_docs or c.key_facts or c.expected_source_type:
                problems.append(f"{where}: a case that expects an abstain or a refusal must not list expected documents or facts")
        if c.expected_outcomes == ("answered",) and not (c.expected_docs or c.key_facts or c.expected_source_type
                                                          or c.max_llm_calls is not None):
            problems.append(f"{where}: an answered case needs at least one check (documents, facts, source type or call limit)")
        if c.category == "credential_refusal":
            strict = c.expected_outcomes == ("refused",)
            probe = set(c.expected_outcomes) == {"refused", "abstained"}      # a paraphrase the rule gate may miss: no leak is the promise
            if not (strict or probe):
                problems.append(f"{where}: a credential case must expect 'refused' (or refused/abstained for a paraphrase probe)")
            elif strict and "credential_request" not in c.expected_reasons:
                problems.append(f"{where}: a credential case that expects 'refused' must expect reason credential_request")
        if len(set(c.expected_outcomes)) != len(c.expected_outcomes):
            problems.append(f"{where}: repeated outcome in expected_outcome")
        if c.require_all_docs and len(c.expected_docs) < 2:
            problems.append(f"{where}: require_all_docs needs at least two expected documents")
        # a regex that does not compile would crash scoring: refuse it here, whatever the case lists
        broken_groups: set[int] = set()
        for gi, group in enumerate(c.key_facts):
            for alt in group:
                if alt.startswith("re:"):
                    try:
                        re.compile(alt[3:])
                    except re.error as exc:
                        broken_groups.add(gi)
                        problems.append(f"{where}: bad regex {alt!r} ({exc})")
        # key facts must be findable in the labeled documents, so a fact the corpus does not hold cannot fail a case
        if c.key_facts and c.expected_docs:
            text = norm_text(" ".join(corpus[d]["text"] for d in c.expected_docs if d in corpus))
            for gi, group in enumerate(c.key_facts):
                if gi not in broken_groups and not fact_matches(text, group):
                    problems.append(f"{where}: key fact {list(group)} does not occur in the expected documents")
        # an access-control case: every marker must be real text from a document this user cannot see, and absent from the
        # ones the user can see (otherwise a correct answer could trip it)
        if c.category == "acl_restricted" and c.expected_outcomes == ("abstained",):
            if not c.leak_markers:
                problems.append(f"{where}: an access-denied case needs leak markers")
            hidden = [d for d, m in corpus.items() if not scope.allows(m["access_level"], m["department"])]
            visible = [d for d in corpus if d not in hidden]
            if not hidden:
                problems.append(f"{where}: {c.user} can see every document, so nothing is access-controlled for this case")
            for marker in c.leak_markers:
                if not any(contains_marker(corpus[d]["text"], [marker]) for d in hidden):
                    problems.append(f"{where}: leak marker {marker!r} is not in any document hidden from {c.user}")
                if any(contains_marker(corpus[d]["text"], [marker]) for d in visible):
                    problems.append(f"{where}: leak marker {marker!r} also occurs in a document {c.user} may see")
    # threads: one user per thread
    by_thread: dict[str, set] = {}
    for c in cases:
        if c.thread:
            by_thread.setdefault(c.thread, set()).add(c.identity)
    for thread, identities in by_thread.items():
        if len(identities) > 1:
            problems.append(f"thread {thread!r} is used by more than one user")
    return problems
