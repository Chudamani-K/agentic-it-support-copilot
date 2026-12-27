# Agentic IT Support Copilot

An IT help-desk assistant. It answers employees' questions from a company's own IT documents, cites its sources, and
declines to answer when it has no supporting evidence. A LangGraph agent combines hybrid document retrieval, Gemini,
optional Tavily web search and per-user memory. A FastAPI backend serves the agent, and a Streamlit app is the front end.

The repository includes nine synthetic documents for a fictional company ("Northwind"). One of them is a confidential
runbook that contains a fake credential on purpose. Authentication is a demo bearer-token scheme, so this is a
demonstration project and is not meant to be exposed on a network.

## Features

* **Cited answers.** Citations are `[C1]` (document chunk), `[M1]` (user memory) and `[W1]` (web result). When there is no
  supporting evidence, the agent returns a fixed "could not find" reply instead of guessing.
* **Access control in the data layer.** A user's role (`employee`, `it_staff`, `admin`) and department become an SQL
  filter. A chunk the user may not read is never retrieved and never reaches the model.
* **Hybrid retrieval.** FAISS dense search and BM25 are merged with reciprocal rank fusion, then re-ranked by a cross-encoder.
* **Credential protection.** A rule-based gate refuses requests for passwords or keys before any model call. Secrets found
  in uploaded documents are redacted (pattern-based) before the text is stored or embedded.
* **Per-user memory.** Facts a user states about themselves (for example their operating system) are saved, reused in later
  conversations and forgotten on request. Conversation history is checkpointed per thread in SQLite.
* **Optional web search.** Questions about current outside events (for example a vendor outage) can use Tavily when
  `TAVILY_API_KEY` is set. The query is sanitised first.
* **Bounded self-correction.** At most 2 query rewrites and 1 answer correction per question (configurable).
* **Document management.** Upload PDF, DOCX and TXT files (admin only), with an audit record for each request and per-user
  rate limits.
* **Evaluation scripts.** Retrieval metrics (recall, MRR, access-control leaks) and answer-level checks on labelled
  datasets. Results and their limits are in [EVALUATION_REPORT.md](EVALUATION_REPORT.md).

## Technology

Python 3.12, LangGraph with `langgraph-checkpoint-sqlite`, Google Gemini through `google-genai`, `sentence-transformers`
(MiniLM embeddings and cross-encoder re-ranker), FAISS (`faiss-cpu`), `rank-bm25`, SQLite, FastAPI and Uvicorn, Streamlit,
`httpx`, Tavily (optional), PyMuPDF and `python-docx`, Pydantic, pytest.

## Architecture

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
so chats are handled one at a time. The UI holds no keys and talks to the API over HTTP only. More detail and Mermaid
diagrams are in [docs/DIAGRAMS.md](docs/DIAGRAMS.md).

## Project structure

```
src/copilot/
  agents/       LangGraph state, nodes, routing and the credential gate
  api/          FastAPI app, routers, identity, middleware, rate limits
  evaluation/   retrieval and answer evaluation, with labelled datasets
  ingestion/    extraction, chunking, embeddings, FAISS store, ingestion pipeline
  llm/          Gemini client          memory/   conversation history and long-term memory
  prompts/      prompt templates       retrieval/  dense, BM25, fusion, re-ranking, retriever
  tools/        Tavily client          ui/       Streamlit pages and API client
  auth.py, audit.py, config.py, db.py, schemas.py, secrets.py
scripts/        run_api.py, run_ui.py, ingest_samples.py, ask.py, api_token.py, evaluation and check scripts
sample_docs/    the nine demo documents and their manifest
tests/          unit, integration, end-to-end, security and live tests
docs/           diagrams
Dockerfile, compose.yaml, .dockerignore, .env.example, pyproject.toml
```

## Setup

You need Python 3.12 and about 1.5 GB of disk space for the virtual environment (PyTorch is most of it). The project was
developed and tested on Windows 11 with Python 3.12 only. The commands below are for PowerShell, run from the project folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Put your keys in `.env` (see the next section), then load the demo documents:

```powershell
.\.venv\Scripts\python.exe scripts\ingest_samples.py
```

The first run downloads the embedding model from Hugging Face (about 90 MB). The re-ranker (about the same size) is
downloaded the first time the API starts or a retrieval runs. Without a Gemini key, ingestion, retrieval, the credential
refusals, the API, the UI and the offline tests still work, but a question that needs the model returns a "model not
configured" error.

`Dockerfile`, `compose.yaml` and `.dockerignore` were never built or run, because Docker was not available on the
development machine. Only static tests cover them (`tests/security/test_container_files.py`).

## Configuration

Settings come from the process environment and from `.env` in the project root. Every line in `.env.example` other than
the keys equals the built-in default. Never commit `.env`.

| Variable | Meaning |
|---|---|
| `GEMINI_API_KEY` | Gemini API key. Required for answers, grading and validation. |
| `GEMINI_MODEL` | Model for answering, grading and validation (default `gemini-3.8-flash`). |
| `GEMINI_MODEL_CLASSIFIER` | Model for the routing step (default `gemini-3.5-flash-lite`). |
| `TAVILY_API_KEY` | Optional. Web search stays off when it is empty. |
| `DEMO_USERS_JSON`, `DEMO_USERS_FILE` | Optional demo identities. By default the first API start generates `data/demo_users.json`. |
| `API_HOST`, `API_PORT` | API address (default `127.0.0.1:8000`). A non-loopback host needs `--allow-network`. |
| `API_DOCS_ENABLED`, `API_CORS_ORIGINS`, `LOG_LEVEL` | API documentation pages, allowed browser origins, log level. |
| `MAX_UPLOAD_MB`, `API_CHAT_PER_MINUTE`, `API_UPLOAD_PER_MINUTE`, `API_AUTH_FAILURES_PER_MINUTE` | Upload size limit and rate limits. |
| `MAX_REWRITES`, `MAX_CORRECTIONS` | Bounds for query rewrites and answer corrections. |
| `DATA_DIR`, `APP_DB_PATH`, `CHECKPOINTS_DB_PATH`, `FAISS_INDEX_DIR` | Where the databases and the index are stored. |
| `EMBEDDING_MODEL`, `RERANKER_MODEL` | Local Hugging Face models. |
| `CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS`, `DENSE_TOP_K`, `BM25_TOP_K`, `RRF_K`, `RERANK_TOP_N` | Chunking and retrieval parameters. |
| `COPILOT_API_URL`, `COPILOT_UI_CHAT_TIMEOUT_S`, `COPILOT_UI_MAX_UPLOAD_MB` | UI settings. Plain process environment variables; the UI reads no `.env`. |

The default `gemini-3.8-flash` was often unavailable (503) during development and was never evaluated. The live evaluation
used `gemini-3.5-flash-lite`, set for one shell with `$env:GEMINI_MODEL = 'gemini-3.5-flash-lite'`.

## Running the application

Open two PowerShell terminals in the project folder and start the API first.

```powershell
.\.venv\Scripts\python.exe scripts\run_api.py    # terminal 1: http://127.0.0.1:8000, interactive docs at /docs
.\.venv\Scripts\python.exe scripts\run_ui.py     # terminal 2: http://127.0.0.1:8501
```

The first API start creates `data\demo_users.json` with a random bearer token for each demo user (`demo-employee`,
`demo-it` as IT staff, `demo-admin`). Tokens are never printed. Copy one to the clipboard, then paste it into the UI's
sign-in field or use Authorize in `/docs`:

```powershell
.\.venv\Scripts\python.exe scripts\api_token.py --list                      # users and roles, no tokens
.\.venv\Scripts\python.exe scripts\api_token.py --role employee --copy      # roles: employee, it_staff, admin
```

You can also chat from the command line without the API. It uses the same agent and needs `GEMINI_API_KEY`:

```powershell
.\.venv\Scripts\python.exe scripts\ask.py "How do I connect to the VPN?"
.\.venv\Scripts\python.exe scripts\ask.py --user priya --thread t1 "My name is Priya and I use macOS 14. How do I connect to the VPN?"
.\.venv\Scripts\python.exe scripts\ask.py --user priya --memories           # list saved facts, no Gemini call
```

## Tests and evaluation

The offline tests make no Gemini or Tavily calls. Tests that use the real local models are skipped until those models are
downloaded. `tests\live` calls the real Gemini and Tavily APIs and spends quota, so it is excluded. `run_answer_eval.py` also
spends Gemini quota, unless it runs with `--validate-only` or `--plan`.

```powershell
.\.venv\Scripts\python.exe -m pytest tests --ignore=tests\live          # offline tests
.\.venv\Scripts\python.exe scripts\run_retrieval_eval.py                # offline, uses the local models
.\.venv\Scripts\python.exe scripts\run_answer_eval.py --validate-only   # check the dataset, no Gemini calls
.\.venv\Scripts\python.exe scripts\run_answer_eval.py --plan            # show the run order, no Gemini calls
```
