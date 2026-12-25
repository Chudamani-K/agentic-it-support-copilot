# Agentic IT Support Copilot

An IT help-desk assistant that answers employees' questions from a company's own IT documents, cites its sources, and
declines to answer when it has no supporting evidence. A LangGraph agent coordinates hybrid document retrieval, Gemini,
optional Tavily web search and per-user memory. A FastAPI backend serves the agent and a Streamlit app is the front end.

The repository ships with nine synthetic documents for a fictional company ("Northwind"), one of them a confidential
runbook that contains a fake credential on purpose. Authentication is a demo bearer-token scheme, so this is a demonstration
project and is not meant to be exposed on a network.

## Key features

* **Cited answers from the documents only.** Citations are `[C1]` (document chunk), `[M1]` (user memory) and `[W1]` (web result). When there is no supporting evidence the agent returns a fixed "could not find" response instead of guessing.
* **Access control in the data layer.** A user's role (`employee`, `it_staff`, `admin`) and department are turned into an SQL filter, so a chunk the user may not read is never retrieved and never reaches the model.
* **Hybrid retrieval.** FAISS dense search and BM25 results are merged with reciprocal rank fusion and re-ranked by a cross-encoder.
* **Credential protection.** Requests for passwords or keys are refused by a rule-based gate before any model call, and secrets found in uploaded documents are redacted (pattern-based) before the text is stored or embedded.
* **Per-user memory.** Facts a user states about themselves (for example their operating system) are saved and reused in later conversations, and can be forgotten on request. Conversation history is checkpointed per thread in SQLite.
* **Optional web search.** Questions about current outside events (for example a vendor outage) can use Tavily web search when `TAVILY_API_KEY` is set. The query is sanitised first.
* **Bounded self-correction.** At most 2 query rewrites and 1 answer correction per question (configurable).
* **Document management.** Upload PDF, DOCX and TXT files (admin only), with an audit record for each request and per-user rate limits.
* **Evaluation scripts.** Retrieval metrics (recall, MRR, access-control leaks) and answer-level checks over labelled datasets. Measured results and their limits are in [EVALUATION_REPORT.md](EVALUATION_REPORT.md).

## Technology stack

* Python 3.12
* LangGraph (agent graph) with `langgraph-checkpoint-sqlite`
* Google Gemini through `google-genai`
* `sentence-transformers` (MiniLM embeddings and cross-encoder re-ranker), FAISS (`faiss-cpu`), `rank-bm25`
* SQLite
* FastAPI and Uvicorn (API), Streamlit (UI), `httpx`
* Tavily (optional web search)
* PyMuPDF and `python-docx` (document extraction)
* Pydantic and `pydantic-settings`
* pytest
* Docker files (not built or run; see below)

## Architecture overview

```
Streamlit UI  --HTTP + bearer token-->  FastAPI API  -->  LangGraph agent
 (no keys)                              (auth, limits,     |-- hybrid retriever (FAISS + BM25 + RRF + re-rank)
                                         errors, logging)  |-- memory service
                                                           |-- Gemini (classify, grade, answer, validate)
                                                           '-- Tavily (optional)
Storage: data/app.db (documents, chunks, access rules, audit, feedback, memories)
         data/faiss (vectors only)   data/checkpoints.db (conversation threads)
```

The agent graph runs these steps: memory commands, classify (the credential gate runs here), memory retrieval, private
retrieval, grading, query rewrite or external search, answer generation, validation, memory write and audit log. Every
path, including refusals and abstentions, ends in the audit log. The API runs as one process with one worker and one lock,
so chats are handled one at a time. The UI holds no keys and talks to the API over HTTP only.

More detail is in [docs/DIAGRAMS.md](docs/DIAGRAMS.md) (Mermaid diagrams) and [docs/PHASE1_ARCHITECTURE.md](docs/PHASE1_ARCHITECTURE.md)
(the original design proposal).

## Project structure

```
.
├── src/copilot/
│   ├── agents/        LangGraph state, nodes, routing and the credential gate
│   ├── api/           FastAPI app, routers, identity, middleware, rate limits
│   ├── evaluation/    retrieval and answer evaluation, with labelled datasets
│   ├── ingestion/     extraction, chunking, embeddings, FAISS store, ingestion pipeline
│   ├── llm/           Gemini client
│   ├── memory/        conversation history and long-term user memory
│   ├── prompts/       prompt templates
│   ├── retrieval/     dense, BM25, fusion, re-ranking, retriever
│   ├── tools/         Tavily client
│   ├── ui/            Streamlit pages and API client
│   └── auth.py, audit.py, config.py, db.py, schemas.py, secrets.py
├── scripts/           run_api.py, run_ui.py, ingest_samples.py, ask.py, api_token.py, evaluation and check scripts
├── sample_docs/       the nine demo documents and their manifest
├── tests/             unit, integration, end-to-end, security and live tests
├── docs/              diagrams and the original design document
├── Dockerfile, compose.yaml, .dockerignore
├── .env.example
└── pyproject.toml
```

## Installation and setup

Requirements: Python 3.12 and about 1.5 GB of disk space for the virtual environment (PyTorch is most of it). The project was
developed and tested on Windows 11 with Python 3.12 only; the commands below are for PowerShell.

Create a virtual environment:

```powershell
py -3.12 -m venv .venv
```

Upgrade pip:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Install the project with its development dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Create your `.env` file from the example:

```powershell
Copy-Item .env.example .env
```

Put your keys in `.env` (see the next section). Then load the demo documents. The first run downloads the embedding model
from Hugging Face (about 90 MB); the re-ranker (about the same size) is downloaded the first time the API starts or a
retrieval runs.

```powershell
.\.venv\Scripts\python.exe scripts\ingest_samples.py
```

Without a Gemini key, ingestion, retrieval, the credential refusals, the API, the UI and the offline tests still work; a
question that needs the model returns a "model not configured" error.

`Dockerfile`, `compose.yaml` and `.dockerignore` are included, but they have not been built or run, because Docker was not
available on the development machine. They are covered only by static tests (`tests/security/test_container_files.py`).

## Environment variables

Settings are read from the process environment and from `.env` in the project root. Copy `.env.example` to `.env`; every
line in it other than the keys equals the built-in default. Never commit `.env`.

| Variable | Description |
|---|---|
| `GEMINI_API_KEY` | Gemini API key. Required for answers, grading and validation. |
| `GEMINI_MODEL` | Model for answering, grading and validation (default `gemini-3.8-flash`). |
| `GEMINI_MODEL_CLASSIFIER` | Model for the routing step (default `gemini-3.5-flash-lite`). |
| `TAVILY_API_KEY` | Tavily API key. Optional; web search stays off when it is empty. |
| `DEMO_USERS_JSON`, `DEMO_USERS_FILE` | Optional demo identities. By default the first API start generates `data/demo_users.json`. |
| `API_HOST`, `API_PORT` | API address (default `127.0.0.1:8000`). A non-loopback host needs `--allow-network`. |
| `API_DOCS_ENABLED`, `API_CORS_ORIGINS`, `LOG_LEVEL` | API documentation pages, allowed browser origins, log level. |
| `MAX_UPLOAD_MB`, `API_CHAT_PER_MINUTE`, `API_UPLOAD_PER_MINUTE`, `API_AUTH_FAILURES_PER_MINUTE` | Upload size limit and rate limits. |
| `MAX_REWRITES`, `MAX_CORRECTIONS` | Bounds for query rewrites and answer corrections. |
| `DATA_DIR`, `APP_DB_PATH`, `CHECKPOINTS_DB_PATH`, `FAISS_INDEX_DIR` | Where the databases and the index are stored. |
| `EMBEDDING_MODEL`, `RERANKER_MODEL` | Local Hugging Face models. |
| `CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS`, `DENSE_TOP_K`, `BM25_TOP_K`, `RRF_K`, `RERANK_TOP_N` | Chunking and retrieval parameters. |
| `COPILOT_API_URL`, `COPILOT_UI_CHAT_TIMEOUT_S`, `COPILOT_UI_MAX_UPLOAD_MB` | UI settings. These are plain process environment variables; the UI reads no `.env`. |

The default `gemini-3.8-flash` was often unavailable (503) during development and was never evaluated. The live evaluation runs used `gemini-3.5-flash-lite`, set for one shell with `$env:GEMINI_MODEL = 'gemini-3.5-flash-lite'`.

## Running the application

Run the API and the UI in two separate PowerShell terminals, both opened in the project folder. Start the API first.

**Terminal 1: start the API** (`http://127.0.0.1:8000`, interactive docs at `/docs`)

```powershell
.\.venv\Scripts\python.exe scripts\run_api.py
```

**Terminal 2: start the UI** (`http://127.0.0.1:8501`)

```powershell
.\.venv\Scripts\python.exe scripts\run_ui.py
```

**Demo sign-in tokens.** The first API start creates `data\demo_users.json` with a random bearer token for each demo user
(`demo-employee`, `demo-it` as IT staff, `demo-admin`). Tokens are never printed.

List the demo users and their roles (no tokens are shown):

```powershell
.\.venv\Scripts\python.exe scripts\api_token.py --list
```

Copy a token to the clipboard (roles: `employee`, `it_staff`, `admin`), then paste it into the UI's sign-in field or use
Authorize in `/docs`:

```powershell
.\.venv\Scripts\python.exe scripts\api_token.py --role employee --copy
```

**Command-line chat** without the API (the same agent; needs `GEMINI_API_KEY`).

Ask a question:

```powershell
.\.venv\Scripts\python.exe scripts\ask.py "How do I connect to the VPN?"
```

Ask as a named user within a conversation thread:

```powershell
.\.venv\Scripts\python.exe scripts\ask.py --user priya --thread t1 "My name is Priya and I use macOS 14. How do I connect to the VPN?"
```

List a user's saved facts (no Gemini call):

```powershell
.\.venv\Scripts\python.exe scripts\ask.py --user priya --memories
```

**Tests.** The offline suite makes no Gemini or Tavily calls; the tests that use the real local models are skipped until those
models are downloaded. `tests\live` calls the real Gemini and Tavily APIs when a key is configured and spends quota, so it is
excluded here:

```powershell
.\.venv\Scripts\python.exe -m pytest tests --ignore=tests\live
```

**Evaluation scripts.** `scripts\run_retrieval_eval.py` runs offline with the local models; `scripts\run_answer_eval.py` spends
Gemini quota unless run with `--validate-only` or `--plan`.

Run the retrieval evaluation:

```powershell
.\.venv\Scripts\python.exe scripts\run_retrieval_eval.py
```

Check the answer-evaluation dataset (no Gemini calls):

```powershell
.\.venv\Scripts\python.exe scripts\run_answer_eval.py --validate-only
```

Show the answer-evaluation run order without running it:

```powershell
.\.venv\Scripts\python.exe scripts\run_answer_eval.py --plan
```
