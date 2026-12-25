# Diagrams

Mermaid diagrams (GitHub and most Markdown viewers draw them). Each one shows what the code does today; where the design and the
code differ, the code is drawn. `PHASE1_ARCHITECTURE.md` is the original design and is superseded
where the code differs.

## 1. System overview

Two processes for the user (the UI and the API) and one for the data (files on disk). The UI never touches the data, the models or
any key; the API owns all of them.

```mermaid
flowchart LR
  user(["Employee, IT staff or admin"]) -->|"browser"| ui["Streamlit UI<br/>thin client, no keys, no .env"]
  ui -->|"HTTP + bearer token"| api["FastAPI API<br/>auth, limits, errors, request log"]

  subgraph proc ["API process: one worker, one lock"]
    api --> agent["LangGraph agent<br/>(diagram 2)"]
    api --> ingest["Ingestion pipeline<br/>extract, redact, chunk, embed"]
    agent --> retr["Hybrid retriever<br/>dense + BM25 + RRF + rerank"]
    agent --> mem["Memory service"]
  end

  retr --> faiss[("FAISS index<br/>vectors only, no metadata")]
  retr --> sqlite[("app.db (SQLite)<br/>documents, chunks, ACL, audit,<br/>feedback, user memories")]
  ingest --> sqlite
  ingest --> faiss
  mem --> sqlite
  mem --> ckpt[("checkpoints.db<br/>thread history, redacted")]
  agent -->|"structured output"| gemini["Gemini API"]
  agent -->|"gated, sanitised query"| tavily["Tavily web search"]
```

## 2. The chat graph (what `POST /chat` runs)

Nodes in the order the LangGraph runs them, with the routing functions in `src/copilot/agents/routing.py`. Every path ends in
`audit_log`, including refusals, abstains and errors. Abstain and refusal texts are fixed strings, not model output.

```mermaid
flowchart TD
  start((start)) --> memcmd["memory_command<br/>deterministic: list / forget"]
  memcmd -->|"whole message is a command"| audit
  memcmd -->|"otherwise"| classify["classify<br/>1. credential gate (rules, no model)<br/>2. route via Gemini"]
  classify -->|"credential request"| refuse["refuse_credential<br/>fixed text, 0 model calls"]
  classify -->|"unrelated"| abstain
  classify -->|"otherwise"| memret["memory_retrieve<br/>this user's facts only"]
  refuse --> audit
  memret -->|"question about the user<br/>and facts exist"| gen
  memret -->|"question about the user<br/>and nothing saved"| abstain
  memret -->|"otherwise"| priv["private_retrieve<br/>ACL by role and department"]
  priv --> gradep["grade_private"]
  gradep -->|"enough evidence<br/>(sufficient, or partial and no web)"| gen["generate_answer<br/>evidence-only, [C1] [M1] [W1] citations"]
  gradep -->|"not sufficient, rewrites left (max 2)"| rewrite["rewrite_query"]
  rewrite --> priv
  gradep -->|"gate allows the web"| ext["external_search<br/>sanitised query, Tavily"]
  gradep -->|"nothing usable"| abstain["abstain<br/>fixed message"]
  ext --> gradee["grade_external"]
  ext -->|"no results, internal evidence exists"| gen
  ext -->|"no results, none internal"| abstain
  gradee -->|"accepted, or internal evidence exists"| gen
  gradee -->|"all rejected, none internal"| abstain
  gen --> val["validate_answer<br/>citation and secret checks, then Gemini"]
  val -->|"passed"| memw["memory_write<br/>only after a validated answer"]
  val -->|"failed, 1 correction left"| gen
  val -->|"failed again"| abstain
  memw --> audit["audit_log<br/>always last"]
  abstain --> audit
  audit --> done((end))
```

## 3. Ingestion write order (why a crash cannot leave a half-searchable document)

SQLite is authoritative. A document becomes searchable only after its vectors are durably in the FAISS file.

```mermaid
sequenceDiagram
  autonumber
  participant Admin as Admin (POST /documents/upload)
  participant API as API (in memory only)
  participant DB as SQLite app.db
  participant FX as FAISS index.faiss
  Admin->>API: file bytes (multipart, size capped while streaming)
  API->>API: validate, hash, extract, redact secrets, chunk, embed
  API->>DB: A: document = processing, chunks and embeddings (commit)
  API->>FX: add vectors, atomic save (tmp file, fsync, rename)
  API->>DB: B: document = indexed, old version superseded, corpus version + 1 (commit)
  Note over DB,FX: searchable only from step B on
  API->>FX: remove old version's vectors, atomic save
  API-->>Admin: 201 indexed (counts of redactions and flagged chunks)
  Note over API,DB: a crash at any step is repaired at start-up by reconcile (SQLite wins)
```

## 4. Retrieval and access control

Access control is decided by SQLite on every candidate from every retriever. FAISS and BM25 only propose.

```mermaid
flowchart LR
  q["question + token's role and department"] --> scope["AuthScope: allowed access levels<br/>and departments, as SQL"]
  q --> dense["dense: FAISS nearest vectors<br/>over-fetch, then verify in SQLite"]
  q --> bm25["BM25 over this scope's chunks only<br/>cached per scope, rebuilt on corpus change"]
  scope --> dense
  scope --> bm25
  dense --> rrf["RRF fusion (k = 60)"]
  bm25 --> rrf
  rrf --> rerank["cross-encoder rerank<br/>top 25 -> top 5"]
  rerank --> grader["grade_private -> answer"]
```

## 5. One request through the API

```mermaid
flowchart TD
  req["HTTP request"] --> mw["middleware: server-made request id, body limits,<br/>security headers, one redacted log line"]
  mw --> auth{"Authorization: Bearer token<br/>(hmac.compare_digest over every user)"}
  auth -->|"missing or unknown"| e401["401, and per-address failure limiter"]
  auth -->|"known user"| role{"role allowed on this route?"}
  role -->|"no"| e403["403"]
  role -->|"yes"| lim{"per-user rate limit"}
  lim -->|"over"| e429["429 + Retry-After"]
  lim -->|"ok"| lock["one lock around database, index and agent<br/>(503 server_busy after 30 s)"]
  lock --> work["route handler: agent or ingestion<br/>user id and role come only from the token"]
  work --> out["response: typed error or result,<br/>never a stack trace, never a provider message"]
```

## 6. Memory

```mermaid
flowchart LR
  turn["answered turn"] --> pre{"first-person statement<br/>and no secret in the message?"}
  pre -->|"no"| skip["nothing extracted, no model call"]
  pre -->|"yes"| extract["Gemini proposes facts<br/>sees only the user's own words"]
  extract --> rules["rules.py: no secrets, credentials,<br/>instructions, role claims, contact data, other people;<br/>quote must be in the user's message"]
  rules --> store[("user_memories<br/>WHERE user_id = ? on every query")]
  store --> next["next turn: a few relevant facts<br/>as DATA in the answer prompt"]
  history[("checkpoints.db<br/>key = hash of user id + thread id")] --> next
  forget["'forget ...' or DELETE /memory"] --> store
```

## 7. Containers (not yet built or run)

```mermaid
flowchart LR
  host(["host: 127.0.0.1 only"]) -->|"8501"| ui["ui container<br/>run_ui.py, no keys"]
  host -->|"8000"| api["api container<br/>run_api.py, .env keys at run time"]
  ui -->|"http://api:8000"| api
  api --- vol[("named volume<br/>/app/data")]
  api -.->|"HTTPS"| ext["Gemini and Tavily"]
```
