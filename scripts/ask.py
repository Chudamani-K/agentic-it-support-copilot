r"""Ask the agent one question with the REAL models and APIs (Gemini, and Tavily when configured).

    .\.venv\Scripts\python.exe scripts\ask.py "How do I connect to the VPN?"
    .\.venv\Scripts\python.exe scripts\ask.py --role it_staff --department it "How do I rotate the firewall admin credentials?"

Conversation and memory (Phase 5), memory is ON by default:
    .\.venv\Scripts\python.exe scripts\ask.py --user priya --thread t1 "My name is Priya and I use macOS 14. How do I connect to the VPN?"
    .\.venv\Scripts\python.exe scripts\ask.py --user priya --thread t2 "What is my name?"        # a new process, a new thread
    .\.venv\Scripts\python.exe scripts\ask.py --user priya --memories                             # list what is saved (no Gemini call)
    .\.venv\Scripts\python.exe scripts\ask.py --user priya "forget that I use macOS 14"           # no Gemini call
    .\.venv\Scripts\python.exe scripts\ask.py --no-memory "How do I connect to the VPN?"          # exactly the Phase 4 behaviour

--user is the identity the memory belongs to (this script has no login: it is a demo stand-in for the authenticated user
the API will supply in Phase 6). Memory is stored in data\app.db, thread history in data\checkpoints.db.
Uses the documents indexed in data\ (run scripts\ingest_samples.py first). Needs GEMINI_API_KEY in your local .env.
Prints the answer, the citations and the decision trace; nothing is invented when a key or service is missing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from copilot.agents.agent import CopilotAgent  # noqa: E402
from copilot.config import get_settings  # noqa: E402
from copilot.db import connect, migrate  # noqa: E402
from copilot.ingestion.embeddings import Embedder  # noqa: E402
from copilot.ingestion.faiss_store import FaissStore  # noqa: E402
from copilot.ingestion.pipeline import IngestionService  # noqa: E402
from copilot.llm.gemini import GeminiClient, LLMError  # noqa: E402
from copilot.memory import commands  # noqa: E402
from copilot.memory.conversation import ThreadAccessError  # noqa: E402
from copilot.memory.service import MemoryService  # noqa: E402
from copilot.memory.store import MemoryStore  # noqa: E402
from copilot.retrieval.rerank import CrossEncoderReranker  # noqa: E402
from copilot.retrieval.retriever import HybridRetriever  # noqa: E402
from copilot.tools.tavily import TavilySearch  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--role", default="employee", choices=["employee", "it_staff", "admin"])
    ap.add_argument("--department", default="sales")
    ap.add_argument("--user", default="demo-user")
    ap.add_argument("--thread", default=None, help="conversation id; the same --user and --thread continue a conversation")
    ap.add_argument("--memories", action="store_true", help="list what is saved for --user and exit (no Gemini call)")
    ap.add_argument("--no-memory", action="store_true", help="disable conversation history and long-term memory")
    args = ap.parse_args()

    settings = get_settings()
    conn = connect(settings.app_db)
    migrate(conn)

    if args.memories:                                           # nothing to load or call: read this user's rows only
        print(commands.execute(MemoryStore(conn), args.user, commands.Command("list")).answer)
        return 0
    if not args.question:
        ap.error("a question is required (or use --memories)")

    embedder = Embedder(settings.embedding_model, settings.embedding_batch_size)
    store = FaissStore(settings.faiss_dir, embedder.dim, embedder.model_name)
    IngestionService(conn, embedder, store, settings).startup_recovery()
    retriever = HybridRetriever(conn, embedder, store, settings,
                                CrossEncoderReranker(settings.reranker_model, settings.reranker_batch_size))
    search = TavilySearch(settings) if settings.tavily_api_key else None
    llm = GeminiClient(settings)
    memory = None if args.no_memory else MemoryService(conn, llm, settings)
    agent = CopilotAgent(conn, retriever, llm, search, settings, memory=memory)
    try:
        r = agent.ask(args.question, user_id=args.user, role=args.role, department=args.department, thread_id=args.thread)
    except LLMError as exc:
        print(f"ERROR ({exc.code}): {exc}")
        return 2
    except (ValueError, ThreadAccessError) as exc:
        print(f"ERROR: {exc}")
        return 2
    print(f"\n[{r.outcome}{'/' + r.abstain_reason if r.abstain_reason else ''}]  request {r.request_id}\n")
    print(r.answer, "\n")
    for c in r.citations:
        print("  cite", json.dumps(c))
    print("\nusage:", r.usage)
    if memory is not None:
        print(f"memory: used={r.memory_used} written={r.memory_written} action={r.memory_action}")
    print("trace:")
    for e in r.trace:
        print(f"  {e['node']:<18} {e['duration_ms']:>8.1f} ms  {json.dumps(e['summary'], default=str)[:220]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
