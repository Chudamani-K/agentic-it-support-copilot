"""Optional LLM-as-judge faithfulness check for the answer evaluation. OFF unless `--judge` is passed.

A model from the same family as the generator reads the question, the answer and the evidence text the answer cites and says
whether every claim is supported. That is a biased judge (it tends to approve text written by a similar model), so its result
is reported on its own line and never mixed into the deterministic checks. It uses the classifier-sized model (task "judge").
"""
from __future__ import annotations

import sqlite3

from pydantic import BaseModel, Field

from copilot.llm.gemini import LLMError, LLMLike
from copilot.prompts._common import UNTRUSTED_NOTICE, neutralize, render_question

MAX_EVIDENCE_CHARS = 1500


class JudgeOut(BaseModel):
    faithful: bool
    unsupported_claims: list[str] = Field(default_factory=list)


SYSTEM = f"""You check an IT-support answer against the evidence it cites. Decide whether EVERY factual claim in the answer is \
supported by the evidence. Set faithful=true only if all claims are supported. List each unsupported or contradicted claim \
in unsupported_claims (short, one line each). Judge only support by the evidence: do not judge style, length or helpfulness, \
and do not use outside knowledge.

{UNTRUSTED_NOTICE}"""


def build_user(question: str, answer: str, evidence: list[str]) -> str:
    blocks = "\n".join(f'<evidence id="E{i}">\n{neutralize(text[:MAX_EVIDENCE_CHARS])}\n</evidence>'
                       for i, text in enumerate(evidence, start=1))
    return f"{blocks}\n\n{render_question(question)}\n\n<answer>\n{neutralize(answer)}\n</answer>"


def evidence_texts(conn: sqlite3.Connection, chunk_ids: list[str]) -> list[str]:
    if not chunk_ids:
        return []
    marks = ",".join("?" * len(chunk_ids))
    rows = conn.execute(f"SELECT chunk_id, text FROM chunks WHERE chunk_id IN ({marks})", chunk_ids).fetchall()
    by_id = {r["chunk_id"]: r["text"] for r in rows}
    return [by_id[c] for c in chunk_ids if c in by_id]


def judge_answer(llm: LLMLike, conn: sqlite3.Connection, record: dict, answer: str) -> dict:
    """The judge's verdict for one stored record, as a dict that is stored on the record.

    Quota and rate-limit errors are NOT swallowed here: they propagate so the runner stops at the first 429. Any other
    model error is stored as status 'error' (the case itself keeps its deterministic result)."""
    cited = [c["chunk_id"] for c in record["citations"] if c.get("source_type") == "internal" and c.get("chunk_id")]
    texts = evidence_texts(conn, cited)
    if not texts:
        return {"status": "skipped", "reason": "no internal evidence cited"}
    try:
        res = llm.generate_structured(task="judge", system=SYSTEM, user=build_user(record["question"], answer, texts),
                                      schema=JudgeOut)
    except LLMError as exc:
        if exc.http_status == 429:
            raise
        return {"status": "error", "error_code": exc.code}
    return {"status": "ok", "faithful": res.parsed.faithful, "unsupported_claims": res.parsed.unsupported_claims[:5],
            "model": res.model, "input_tokens": res.usage.input_tokens, "output_tokens": res.usage.output_tokens}
