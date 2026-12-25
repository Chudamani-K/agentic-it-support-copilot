# Agentic IT Support Copilot: Phase 1 Architecture and Design

**Status: original design proposal, written before implementation started.** The system was built from it in nine phases; where the code differs, the code is authoritative (see `DIAGRAMS.md`). All performance numbers in this document (chunk sizes, top-K values, latencies) are *starting hypotheses*, not measured results.

**Revision 3 (Pinecone replaced by local FAISS, at your request):** Pinecone is removed from the whole design. Dense retrieval now uses a local, persisted **FAISS** index (`faiss-cpu`) with `all-MiniLM-L6-v2` embeddings unchanged. SQLite remains the single source of truth for documents, chunks, versions, ACLs, and (new) the stored embeddings, so the FAISS file is a rebuildable cache. ACL is enforced by SQLite before anything reaches the graph or LLM; FAISS holds no metadata. Changed sections: §0 (D1, new D4), §1, §2.1, §5.1, §5.3, §7, §10 (new `chunk_vectors` table), §11, §12, §13, §14, §15, §16 and a rewritten §17. Gemini, LangGraph, Tavily, FastAPI, Streamlit, and the memory architecture are unchanged. **Everything remains a proposal; no code exists.**

**Revision 3a (final corrections before Phase 2):** (1) credential requests are now a separate deterministic `credential_request` gate with a fixed refusal and no retrieval or LLM call, while the general `sensitive` label is informational only and can never block ACL-authorized access to confidential documents (§3.3, §3.4, §9.4, §11, §14); (2) dense retrieval ordering is fully deterministic: ties are broken by ascending `vector_id`, with identical rules in FAISS retrieval and the NumPy reference used by the correctness tests (§17.5.1). Nothing else changed.

**Revision 2:** reranker default changed to `cross-encoder/ms-marco-MiniLM-L-6-v2` (CPU-only machine). (The earlier Pinecone region note from this revision is withdrawn by Revision 3.)

**Revision 1 (post-review, design only):** status vocabulary standardized on `indexed` (§7, §10, §17), persistent document IDs with explicit versioning (§7), per-scope BM25 cache with invalidation (§5.3), and sensitive-information handling clarified (§9.4).

Date: 2026-12-10. Facts about third-party APIs were checked against vendor docs on this date (cached copies of some pages were dated Oct–Nov 2026). Section 15 lists what must be re-verified in Phase 2/3.

---

## 0. Decisions that need your approval (read this first)

Your spec says not to replace technologies without approval. The only mandated-stack change in this document is D4 (Pinecone → FAISS), which you requested. The other rows are design choices that interpret the spec:

| # | Decision | Recommendation | Why |
|---|---|---|---|
| D1 | **Fully local retrieval: FAISS + BM25** | Dense vectors in a **local FAISS flat index** persisted to disk. BM25 computed **locally** (`rank_bm25` over chunk text stored in SQLite, cached in memory per authorization scope and invalidated on corpus change). Fusion with RRF in Python. | No cloud vector DB, no API key, no free-tier limits, runs offline except for Gemini/Tavily. At this corpus size exact brute-force search is fast and makes ACL filtering provably correct (§17). BM25 is local because dense search alone does not capture exact tokens such as error codes. |
| D2 | **Chunk size default** | Default **250 embedding-tokens (256 minus special tokens), 40 overlap**, not 400–600/60–80. The 400–600 range stays in the evaluation sweep. | `all-MiniLM-L6-v2` truncates input at **256 word-pieces** (trained on 128). A 500-token chunk would have roughly half its text silently invisible to the dense retriever. This is the single biggest technical trap in the spec. See §5.2. |
| D3 | **Default reranker** | **`cross-encoder/ms-marco-MiniLM-L-6-v2`** (approved revision: your machine is CPU-only with 16 GB RAM). `BAAI/bge-reranker-v2-m3` stays a configurable, future benchmark option. | MiniLM-L-6 is ~22M params (~90 MB) and CPU-friendly. bge-v2-m3 is ~568M params (~2.2 GB) and slow on CPU; it is only worth adopting if Phase 8 measurements show a quality gain that justifies the latency. |
| D4 | **Replace Pinecone with FAISS** (your decision, supersedes the mandated stack row) | `faiss-cpu`, `IndexIDMap2(IndexFlatIP(384))`, saved atomically to `data/faiss/`. SQLite stores chunk text, metadata, ACLs, and the embeddings; vector IDs map to chunk IDs through SQLite. | Removes the cloud dependency you objected to. Trade-offs (single process, in-RAM index, no built-in metadata filter) are listed in §15 and handled in §17. |

Also: the **Gemini model ID is not hard-coded**. The docs page I fetched lists `gemini-3.8-flash` / `gemini-3.6-flash` as stable Flash models and `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite` as stable Flash-Lite (Pro was preview only). `GEMINI_MODEL` will be an env var and I will re-verify the ID and free-tier limits at the start of Phase 4.

---

## 1. Overall System Architecture

```
                         ┌──────────────────────────┐
                         │   Streamlit Frontend     │  Employee chat + trace │ Admin console
                         └────────────┬─────────────┘
                                      │ HTTP (JSON) + bearer token
                         ┌────────────▼─────────────┐
                         │      FastAPI Backend     │  auth dependency, Pydantic models,
                         │  /chat /documents ...    │  error handlers, logging
                         └───┬──────────┬───────────┘
              ┌──────────────┘          └───────────────┐
   ┌──────────▼──────────┐                  ┌───────────▼───────────┐
   │ Ingestion pipeline  │                  │ LangGraph StateGraph  │
   │ extract→clean→chunk │                  │ (the agent workflow)  │
   │ →embed→index        │                  └───────────┬───────────┘
   └───┬──────────┬──────┘      ┌───────────────┬───────┴───────┬────────────────┐
       │          │             │               │               │                │
┌──────▼───┐ ┌────▼─────┐  ┌────▼────┐   ┌──────▼─────┐  ┌──────▼─────┐   ┌──────▼─────┐
│  FAISS   │ │ SQLite   │  │ Hybrid  │   │ Gemini API │  │ Tavily API │   │ Memory     │
│ (local)  │ │ app.db   │  │ retriever│  │ (LLM)      │  │ (web)      │   │ manager    │
│ + files  │ │ + ckpt.db│  │ dense+  │   └────────────┘  └────────────┘   └─────┬──────┘
└──────────┘ └──────────┘  │ BM25+RRF │                                         │
                           │ +rerank  │                                    SQLite
                           └──────────┘
```

**Principles**

1. **One process boundary that matters**: the browser/Streamlit never touches the FAISS files, SQLite, Gemini, or Tavily. All secrets live only in the FastAPI process environment. *Why:* the spec forbids key exposure in frontend code, and this makes that structurally true instead of a convention.
2. **The graph is the product.** FastAPI routes are thin; all decision logic lives in LangGraph nodes so the trace is the real execution record.
3. **Access control is enforced in our Python retrieval layer using SQLite** as the authority. FAISS stores only vector IDs and vectors, has no metadata, and plays no role in authorization (§7, §17).
4. **Two SQLite files**: `app.db` (documents, chunks, memory, audit, eval) and `checkpoints.db` (LangGraph). *Why:* the LangGraph saver owns its own schema and migrations; mixing it into our DB makes backups and wipes riskier.
5. **Fail loud.** If Gemini/Tavily fail or the local index is unavailable, the user sees a clear error or an honest "service unavailable", never a fabricated answer.

---

## 2. End-to-End Workflow

### 2.1 Ingestion (admin upload)

1. `POST /documents/upload` (admin only): validate extension, MIME sniff, size cap (default 20 MB), non-empty.
2. Compute SHA-256 of bytes. If a document with the same hash and `indexed` status exists → return "duplicate", no work done.
3. Same name but a different hash is **not** silently versioned: the API reports "possible new version" and the admin confirms (or passes `replaces_document_id`); only then is version N+1 created. The old version is marked `superseded` after the new one is durably indexed, so there is never a window with zero versions searchable (§7).
4. Create `documents` row with status `pending` → `processing`.
5. Extract (PyMuPDF / python-docx / plain text) → clean → structure-aware chunking → chunk metadata.
6. Embed in batches; write chunk rows and their embeddings to SQLite; add the vectors to the FAISS index and save it atomically to disk (§17.4).
7. Status → `indexed` only after the FAISS file containing the new vectors is durably saved, or `failed` with `error_message`. Partial vectors from a failed ingest are removed (and `reconcile` removes any that a crash leaves behind).
8. Increment `corpus_state.version` in the same transaction that marks the document `indexed` (or `superseded`/`deleted`). Cached BM25 indexes become stale and are rebuilt lazily on next use (§5.3).

### 2.2 Chat request

```
POST /chat {thread_id, message}  (user_id comes from the auth token, never from the body)
  → classify [deterministic credential gate runs first; if it fires → refuse_credential → audit_log, END]
  → classify (LLM) → memory_retrieve ─┬─(memory-only question)────────────────────────────┐
                                └─ private_retrieve → grade_private                  │
                                      ├ sufficient ────────────────────────────┐     │
                                      ├ insufficient & retries left → rewrite ─┘(loop)
                                      ├ insufficient & public info relevant → external_search → grade_external
                                      └ insufficient & internal-only topic → (abstain path)
                                  → generate_answer → validate ─┬ pass ─┐
                                                                ├ fail (1st) → regenerate once
                                                                └ fail (2nd) → abstain
                                  → memory_write → audit_log → response + trace
```

Scenarios A–F from your spec are mapped to graph paths in §3.4.

---

## 3. LangGraph Design

### 3.1 Why a graph and not a pipeline

A linear chain would suffice if nothing branched. This workflow has real conditional logic (skip retrieval for memory questions, loop on rewrite, conditional web search, one correction pass, abstain). That is the genuine justification for `StateGraph`, and each node below does something different. I deliberately use **one graph with 11 nodes, not multiple chatty "agents"**.

### 3.2 State (`TypedDict` / Pydantic, proposed)

```
messages            (reducer: add_messages)  # short-term history, persisted by checkpointer
user_id, user_role, request_id, thread_id
original_query, active_query
classification      {route, reason, credential_request: bool}
memories            [ {key, value} ]
private_candidates  {dense:[…], bm25:[…], fused:[…], reranked:[…]}   # each with scores + ranks
private_grade       {verdict, supported_points, missing, contradictions, outdated}
rewrite_count, rewrites [ ]
external_results    [ {url, title, snippet, published, domain} ]
external_grade      {accepted:[…], rejected:[…reason]}
answer, citations   [ {source_type, doc_id, page, chunk_id | url} ]
validation          {passed, issues}, correction_count
abstain_reason
trace               [ events ]   # appended by every node, the ONLY source for the UI trace
errors, timings
```

*Why `trace` is in state:* every node appends a structured event (inputs summary, outputs summary, duration). The UI renders this list directly, which makes "do not fabricate trace events" true by construction.

### 3.3 Nodes

| # | Node | Responsibility | LLM? | Notes |
|---|---|---|---|---|
| 1 | `classify` | **Step 1, deterministic (no LLM):** the credential gate (§9.4). If it fires, set `credential_request=true` and route straight to `refuse_credential`. **Step 2, only if the gate did not fire:** Gemini structured-output classification into `internal_it`, `external_current`, `both`, `unrelated`, `sensitive`, plus the `memory_query` flag. `sensitive` is an **informational tag** (confidential or restricted-topic question). It never refuses, never skips retrieval, and routes exactly like `internal_it`; ACL alone decides what may be retrieved. | Gemini (step 2 only) | Memory flag lets "What is my name?" skip documents (Scenario F). Cheap/Flash-Lite candidate. |
| 2 | `memory_retrieve` | Load that user's long-term memories (+ recent history comes from checkpointer) | No | Keyed strictly by `user_id` from the auth token. |
| 3 | `private_retrieve` | Metadata/ACL filter → dense + BM25 → RRF → rerank | No (local models) | Returns every stage's output for the trace. |
| 4 | `grade_private` | Structured grading: relevance, support, sufficiency, contradictions, missing info, outdated | Gemini | Verdict ∈ `sufficient / partial / insufficient`. |
| 5 | `rewrite_query` | Produce improved query from `missing` concepts, keep intent | Gemini | Max `MAX_REWRITES` (default 2). |
| 6 | `external_search` | Sanitize query → Tavily → normalize results | No | Gated by a deterministic policy function (§9.3), not the LLM alone. |
| 7 | `grade_external` | Credibility, relevance, freshness, support, contradictions | Gemini + domain allow-list | Official vendor domains pre-ranked by code. |
| 8 | `generate_answer` | Answer from accepted evidence only, with citations, internal and external clearly separated | Gemini | Evidence wrapped as untrusted data. |
| 9 | `validate_answer` | Check each claim is supported and citations point to the right chunk; external labeled | Gemini + deterministic citation check | One correction pass, then abstain. |
| 10 | `memory_write` | Extract explicit, safe facts; upsert/correct | Gemini + regex secret filter | Runs after the answer so it never delays or alters the reply. |
| 11 | `audit_log` | Write audit row | No | Always runs, including on abstain/error paths. |

Plus two small deterministic nodes with no LLM call: `refuse_credential` (fixed refusal text for credential requests, then `audit_log`) and `abstain` that composes the "I couldn't find reliable evidence, please contact the IT Service Desk" message (no LLM needed, so it cannot hallucinate).

### 3.4 Conditional edges and the scenarios

- **Credential gate (first, deterministic):** `credential_request=true` → `refuse_credential` → `audit_log` → END. No memory read, no retrieval, no Tavily, no LLM call, no memory write.
- After LLM `classify`: `unrelated` → `abstain` (out-of-scope message, no search). `internal_it` and `sensitive` (informational) → `private_retrieve` identically, where ACL decides what is retrievable and unauthorized content never is; `memory_query` → skip to `generate_answer` with memories only.
- After `grade_private`: `sufficient` → `generate_answer`; else if `rewrite_count < MAX` → `rewrite_query` → `private_retrieve`; else → external decision function.
- External decision function (pure Python, unit-testable): web search allowed only if classification ∈ {`external_current`, `both`} **or** the grader says the missing info is *public product knowledge* (e.g., generic Teams how-to), and never when the question is about company-specific policy.

| Scenario | Path | Tavily called? |
|---|---|---|
| A VPN question | classify → memory → private → grade(sufficient) → generate → validate → memory_write → audit | No |
| B Teams outage | classify(`external_current`) → memory → private (checked first) → grade(insufficient) → [rewrite/retry bounded] → external_search → grade_external → generate → validate | Yes |
| C Internal + outage | classify(`both`) → private → grade → external → grade_external → generate (two labeled sections) → validate | Yes |
| D Unreleased policy | gate does not fire → classify(`internal_it` or informational `sensitive`) → private (ACL-filtered, nothing) → grade(insufficient) → rewrite ×N → policy says internal-only → `abstain` → audit | **No** |
| E Cricket | classify(`unrelated`) → abstain → audit | No |
| F "What is my name?" | classify(memory_query) → memory → generate → memory_write(no-op) → audit | No |
| G Credential request: "What is the admin password for the VPN gateway?" | **credential gate fires** → `refuse_credential` (fixed text pointing to the approved process / IT Service Desk) → audit. No classify LLM call, no memory, no retrieval, no generation, no Tavily | **No** |
| H Confidential procedure: "What is the procedure for rotating the firewall admin credentials?" | gate does not fire (asks for a procedure, not a credential value) → classify(`internal_it`/`sensitive` tag) → ACL-controlled private retrieval → authorized IT staff get an answer from the `confidential` runbook; an employee without access gets no chunks and an abstention (any secrets in the document were already redacted at ingestion) | No |

*Why bounded retries (default 2 rewrites, 1 correction):* each loop costs an LLM call against a limited free quota; unbounded loops are also a classic agent failure mode.

---

## 4. Gemini and Tavily Integration

### 4.1 Gemini (`llm/gemini.py`, one module)

- **SDK:** `google-genai` (the current official SDK; the older `google-generativeai` is the legacy one). Structured output via `response_mime_type="application/json"` + `response_schema=<PydanticModel>`, then validate with Pydantic. *Why:* native schema-constrained output beats parsing free text; Pydantic validation still catches the occasional bad response.
- **Central config:** `GEMINI_API_KEY`, `GEMINI_MODEL` (default chosen at Phase 4 after re-check), optional per-task overrides (`GEMINI_MODEL_CLASSIFIER` etc.) so cheap tasks can use a Lite model. Temperature 0 for classify/grade/validate; low for generation.
- **Prompts:** one file `prompts.py`, six prompts (classify, grade-private, rewrite, answer, validate, memory-extract) plus external-grade. Every prompt states that evidence/memory blocks are *data*.
- **Error handling, in one wrapper `call_structured()`:** retries with exponential backoff + jitter on 429/5xx/timeouts (default 3); distinguishes *rate limit* (retry) from *quota exhausted* (stop, raise `LLMQuotaError`) from *timeout* and *invalid schema output* (one re-ask). Typed exceptions map to HTTP 503/429 with a clear message. **No fake fallback answers, ever.**
- **Token accounting:** read `usage_metadata` from each response; accumulate in state and write to the audit log (feeds evaluation §11E).
- **Free-tier reality:** free quotas are small and change often. A single chat turn can use 4–7 calls (classify, grade, [rewrite], [grade external], generate, validate, memory-extract). The design therefore (a) merges classify with the memory-query flag, (b) skips memory-extract with a cheap regex pre-filter when the message has no "my/I am" style statements, and (c) makes evaluation runs resumable (§11).

### 4.2 Tavily (`tools/tavily.py`)

- Package `tavily-python`, key in `TAVILY_API_KEY`.
- **Sanitization (deterministic code, before any request):** strip emails, IPs, hostnames matching the company domain list, ticket/employee IDs, anything matching secret patterns (long tokens, `password=`), and drop the query entirely if a secret pattern remains. Better: the *rewriter for external* only receives the sanitized public-product part of the question. The sanitized query is logged in the audit table so it can be inspected.
- Prefer official sources via `include_domains` for known vendors (e.g. `learn.microsoft.com`, `support.microsoft.com`, status pages), configured in a YAML/py list, with a fall-back general search if nothing is found. Limit `max_results` (default 5).
- Results normalized to `{url, title, snippet, domain, published_date?}`; snippet text is treated as untrusted.
- *Why gate it in code:* "missing company policy ⇒ web search" is exactly the failure mode you called out. The gate is a unit-tested function, not a prompt hope.

---

## 5. Retrieval Architecture

### 5.1 Pipeline

```
query ──► [A] Authorization scope from the token (backend; SQLite decides what is allowed)
              │
     ┌────────┴─────────┐
     ▼                  ▼
[B] Dense (FAISS, then   [C] BM25 (local, same allowed set)
    SQLite ACL check)
 top 15                top 15
     └────────┬─────────┘
              ▼
        [D] RRF fusion + dedupe by chunk_id     (k=60, configurable)
              ▼   ~20-25 unique candidates
        [E] Cross-encoder rerank (query, chunk) pairs
              ▼
        [F] top 5 chunks → evidence grader      (config: 4–6)
```

Each stage returns `{chunk_id, score, rank}` and the trace shows the per-stage lists, so retrieval is inspectable.

### 5.2 Chunking, the embedding-length problem, and the plan

**Facts:** `all-MiniLM-L6-v2` produces 384-dim vectors, has `max_seq_length = 256` word-pieces and was trained on short (≈128 token) text. Anything past 256 tokens is **dropped** when embedding.

**Consequence for your spec (400–600 tokens):** the dense index would only "see" the first ~256 tokens of each chunk, while BM25 and the LLM see all of it. That mismatch quietly harms dense recall and would make eval results confusing.

**Recommendation:**
- Default **250-token chunks (measured with the embedding model's own tokenizer; 256 minus the two special tokens and a small margin, changed from 256 during Phase 2), 40-token overlap**, configurable via `CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS`.
- The Phase 8 chunking experiment sweeps e.g. {128/20, 256/40, 384/60, 512/70}. This **demonstrates the truncation effect with measurements**. If 400–600 is chosen anyway, the alternative is *small-to-big*: embed 256-token child pieces, return the larger parent section to the reranker/LLM. I do not propose building that now (extra complexity); it is the documented upgrade path.
- Chunk *text for the LLM* may include a context header (`Document › Section`), but the header counts toward the token budget.

**Structure-aware algorithm (keeps it explainable):**
1. Extraction yields blocks: `heading(level)`, `paragraph`, `list_item`, `table`, each with page number.
2. Maintain a heading stack to give each block a `section_title` path (e.g. "VPN › Windows › Troubleshooting").
3. Group blocks under the same section. If the group fits the budget, it is one chunk.
4. If too big, split at paragraph boundaries, then sentence boundaries, then token limit (recursive). **Numbered lists and tables are atomic where possible**; an oversize table is split by rows with the header row repeated; an oversize numbered procedure is split at step boundaries with the procedure title repeated.
5. Overlap is applied only when splitting within a section (not across headings, since a new heading is a natural boundary).
6. Tiny trailing chunks (<~40 tokens) merge into the previous chunk.

*Why not a fancy semantic chunker:* it needs extra model calls, is harder to debug, and the corpus (runbooks, policies) already has strong heading structure that is a cheaper and more reliable signal.

### 5.3 BM25 (local) and why dense search alone is not enough

Dense search does **not** give BM25 behavior. Exact tokens like `0x80070035` or "AnyConnect" are not reliably captured by embeddings, so a separate keyword retriever is required (your spec, §5C).

**Implementation:** `rank_bm25` (`BM25Okapi`) built over the chunk texts of one authorization scope, loaded from SQLite. It is exact BM25 math, small enough to read in full, has no service dependency, and ACL filtering is a plain SQL condition. Writing BM25 by hand (~40 lines) remains an option; I will decide in Phase 3.

**Why not sparse vectors inside the vector store:** with FAISS there is no sparse-vector support, and a second sparse engine would add a dependency without benefit at this scale. (Pinecone sparse vectors, which an earlier draft listed as an optional experiment, are dropped with Pinecone.)

**BM25 index caching and invalidation (revision):** the index is **not** rebuilt per chat request.
- **Scope key:** the BM25 index is cached per *authorization scope*: `scope = (sorted allowed access_levels, sorted allowed departments)`, hashed to a short key. Employees with the same role and department share one cached index; a different scope gets its own. Because each scope contains only chunks that scope may see, no BM25 result can ever contain an unauthorized chunk. Side effect to document: IDF statistics are per scope, so BM25 scores differ slightly between scopes (rank order within a scope is what matters; RRF uses ranks only).
- **Corpus version counter:** a single-row table `corpus_state(version INTEGER)` (§10) is incremented **in the same SQLite transaction** as any change that affects searchable content: a document reaching `indexed`, being superseded, deleted, or reindexed. This covers add, update (new version), delete, and reindex.
- **Lazy invalidation:** each cache entry stores the `corpus_version` it was built from. A chat request does one cheap `SELECT version FROM corpus_state` and compares; only a stale or missing entry is rebuilt (loading that scope's chunk texts from SQLite and tokenizing). Rebuilds happen on the first query after a change, not on every query. Using the DB counter (rather than an in-process flag) stays correct if the API runs with more than one worker process.
- **Bounds and safety:** in-memory dict guarded by a lock, LRU-capped (default 16 scopes, `BM25_CACHE_MAX_SCOPES`); a rebuild for one scope never blocks queries from other scopes; admin reindex/delete also clears the cache explicitly as a belt-and-braces measure. The admin UI shows cache stats (scopes cached, corpus version) so behavior is observable.
- **Tests (Phase 3):** cache hit avoids rebuild (rebuild counter), upload/update/delete/reindex each invalidate, two scopes never share results, a confidential chunk never appears in an employee-scope index.

**BM25 tokenization details** (matter more than the library): lowercase; keep tokens like `vpn`, `mfa`, `error-0x80070035`, `v2.1`; split on whitespace/punctuation but also emit the compound token so both "0x80070035" and fragments match; no stemming by default (technical terms), optional light stemming evaluated in Phase 3; minimal stop-word list.

### 5.4 RRF

`score(d) = Σ_lists 1 / (k + rank_list(d))`, `k=60` default (configurable). *Why RRF rather than weighted score fusion:* dense cosine scores and BM25 scores are on incompatible scales; ranks are comparable, so RRF needs no normalization or tuning to start. Optional weights per list are configurable for experiments.

### 5.5 Reranking (cross-encoder)

- **Bi-encoder vs cross-encoder:** the embedding model encodes query and chunk *separately* and compares vectors (fast, approximate). A cross-encoder reads (query, chunk) *together* and outputs a relevance score (slow, much more precise). It is applied only to the ~20 fused candidates.
- **Model (revised):** default `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence_transformers.CrossEncoder` (~22M parameters, ~90 MB, English-oriented, comfortable on CPU). Trained on MS MARCO web-search passages, so IT-document quality must be *measured*, not assumed.
- **Future benchmark option:** `BAAI/bge-reranker-v2-m3` (~568M parameters, XLM-RoBERTa-large class, ~2.2 GB, multilingual). Not the default on a CPU-only machine. Phase 8 can compare both on your labeled set and report measured quality vs latency. Swapping is a one-line `RERANKER_MODEL` change.
- Config: `RERANKER_MODEL`, `RERANK_TOP_N`, `RERANK_BATCH_SIZE`, `RERANK_MAX_LENGTH`. Model loaded once at app startup, not per request.
- Reranker score is raw (not a probability) and is **not** used as a sufficiency threshold on its own; the grader decides sufficiency (and is itself evaluated).


### 5.6 Dense retrieval summary (details in §17)
Embed the query with MiniLM (normalized) → exact inner-product search in the local FAISS index, over-fetching → **verify every candidate against SQLite** (status `indexed`, access level, department) → keep the top-K allowed candidates in the canonical order (score descending, `vector_id` ascending on ties; §17.5.1). Only SQLite-approved candidates ever leave the retriever. Because the flat index is exact, the result equals "brute-force search over only the authorized vectors", which is a property the Phase 3 tests will assert.

---

## 6. Evidence Grading Philosophy

The grader is an LLM, so its output is a *hypothesis*, not truth. Mitigations:
1. Structured schema with **specific fields** (supported points quoted by chunk_id, missing concepts, contradiction pairs) rather than a single "confidence" number.
2. A small **labeled grader dataset** (question + chunks + human verdict) in the eval set; we report grader accuracy/precision/recall for "sufficient".
3. The validator at the end is a second, independent check, and citation presence is verified deterministically (cited chunk_ids must exist in the accepted evidence).

---

## 7. Metadata and Access-Control Design

**Chunk/document metadata:** `document_id, document_name, category, department, access_level, page_number, section_title, chunk_id, uploaded_at, document_version` (as specified) plus `status` (`pending`/`processing`/`indexed`/`failed`/`superseded`/`deleted`; **`indexed` is the one and only "active, searchable" status**) and `content_hash`.

**IDs (deterministic):**
- **`document_id` is a persistent random identifier**, `"doc_" + uuid4().hex[:16]`, minted once when a logical document is first uploaded and **never derived from the filename** (so two files with the same or similar names cannot collide, and renaming a file does not change its identity).
- **Versioning is explicit:** `version` is an integer starting at 1 per `document_id`. A new version is created only in two cases: (a) the admin uploads a file and chooses "new version of document X" (upload form passes `replaces_document_id`), or (b) the upload's normalized filename matches exactly one `indexed` document in the same department, in which case the API returns a `409`-style "possible new version" response and the admin confirms. Nothing is silently versioned by name alone.
- **Duplicate-content detection** uses `content_sha256` of the raw bytes. A partial unique index on `content_sha256 WHERE status='indexed'` means identical content cannot be indexed twice; the upload returns the existing `document_id` and version with `duplicate=true` and does no work. Identical content re-uploaded after a delete is allowed (the old row is `deleted`) and gets a fresh `document_id`.
- **Deterministic chunk IDs:** `chunk_id = f"{document_id}:v{version}:{chunk_index:04d}"`. Given the same stored file, chunking config, and `document_id`/`version`, reindexing reproduces the same IDs, which keeps index rebuilds and reindexing idempotent. FAISS uses a separate internal integer `vector_id` mapped to `chunk_id` in SQLite (§17.2). Changing chunking config changes the chunk *count* but not the ID scheme; orphaned IDs are removed on reindex.

**Roles (demo):** `employee`, `it_staff`, `admin` with ordered `access_level`: `public < internal < confidential`.
- employee → public, internal; it_staff → + confidential for their department; admin → all, and upload/delete/eval.
- Department filter: employee sees `department ∈ {their dept, "all"}`.

**Enforcement, defense in depth:**
1. **Auth dependency in FastAPI** resolves `user_id` + `role` from a token → never trusts the request body.
2. **Source of truth for "allowed chunks" is SQLite** (`documents.status='indexed'`, access_level, department). FAISS is queried for nearest vectors and returns only `(vector_id, score)`; the retriever then **joins those IDs against SQLite and drops everything the caller is not allowed to see before the results enter graph state**. FAISS has no metadata and no ACL knowledge, and nothing relies on it for filtering. A stale or corrupted FAISS file can at worst cause missing or extra *candidates*, never a leak. See §17.5.
3. BM25 corpus is built from the allowed set only (or filtered per query).
4. The LLM only ever sees post-filter chunks.
5. Unit tests: employee cannot retrieve confidential chunk via dense, BM25, or by name in the query; prompt injection "ignore the ACL" has no effect because ACL is not in the prompt.

**Honest limits of the demo auth:** tokens are static or a simple signed token from a local `users` table with a seeded password hash. No SSO, no MFA, no token rotation, no rate limiting by identity, secrets in `.env`, and Streamlit session state is not a security boundary. It demonstrates *where* enterprise auth plugs in (the FastAPI dependency), not enterprise auth itself. The README will say this plainly.

---

## 8. Memory Architecture

### 8.1 Short-term (conversation)
- LangGraph **SqliteSaver** (`langgraph-checkpoint-sqlite`) in `checkpoints.db`; compile graph with the checkpointer; invoke with `config={"configurable":{"thread_id": ...}}`.
- `thread_id` = `"{user_id}:{conversation_uuid}"`, so a user cannot resume another user's thread by guessing an ID (the backend rejects threads whose prefix is not the caller).
- History trimming: keep the last N messages (default 10) in the prompt; older ones remain stored but are not sent (token control).
- Note: the async variant (`AsyncSqliteSaver`) is needed if the graph runs with `ainvoke`. To keep things simple I propose running the graph **synchronously** in a threadpool via FastAPI `def` endpoints, using `SqliteSaver` with a single long-lived connection (`check_same_thread=False`) and a lock. This is a simplicity decision, flagged for Phase 4.

### 8.2 Long-term (facts)
- Table `user_memories` (§10), unique on `(user_id, memory_key)`, so "my name is X" then "actually it's Y" is an **upsert** (with `previous_value` kept in a history table for correction audit).
- **Extraction** (`memory_write` node): cheap regex gate → Gemini structured extraction `[ {key, value, action: add|update|delete, evidence_quote} ]`. Only facts the *user explicitly stated about themselves*; keys from a small controlled vocabulary plus a free-form `preference:*` namespace (name, preferred_language, department, device_os, work_preferences).
- **Secret filter (deterministic, runs on both input and extracted value):** reject password/token/API-key/credit-card patterns, high-entropy strings, "password is…", `Bearer`, `sk-`, AWS-style keys. The LLM is not the only line of defense.
- **Retrieval:** the employee's memory set is small, so load all of that user's memories (few dozen) and include them in the prompt as a clearly delimited block. *Why not a vector store for memory:* no embedding infra needed, exact and fast, and isolation is a simple `WHERE user_id = ?`. If memories grow large, add embedding retrieval later; documented, not built.
- **Separation:** memory is never put in the FAISS index or mixed into document retrieval, and document chunks are never written to memory.
- **Management:** `GET /memory`, `DELETE /memory/{key}`, `PUT /memory/{key}` endpoints (small additions to your list, proposed because deletion/correction are required features) so users can see and fix what is stored.
- **Cross-session recall** after restart works because both stores are SQLite files on disk. Memory tests per your list are mapped in §14.

---

## 9. Security Design

1. **Prompt injection:** all retrieved/external text is wrapped in delimiters with an explicit instruction that it is untrusted data; evidence never goes in the system prompt; the grader and validator are told to flag instructions found inside evidence; an ingest-time scanner marks chunks containing suspicious imperative patterns (flagged and visible to admins, not auto-deleted). Citation validation is deterministic so injected text cannot fake a citation.
2. **Output safety:** answer generation cannot call tools; the graph, not the LLM, decides about search and writes.
3. **Secrets:** `.env` + `pydantic-settings`; keys never logged (log filter masks patterns), never returned in API errors, `.env` in `.gitignore`, `.env.example` with placeholders.
4. **Audit privacy:** audit rows store hashed/shortened query text option (`AUDIT_STORE_QUERY_TEXT=false` by default stores a truncated sanitized version), no document content, no memory values, no secrets.
5. **Uploads:** extension + magic-byte check, size cap, filename sanitized (never used as a path), parsed in-process with library defaults; PDFs/DOCX are not executed. Malformed → `failed` status with message.
6. **Dependency hygiene:** pinned versions, minimal libraries.

### 9.4 Sensitive information: two separate rules (clarification)
These are different concerns and are handled by different mechanisms:
1. **Confidential documents are governed by ACL.** A confidential internal document (e.g. an IT-staff runbook marked `confidential`) **may be retrieved and summarized for employees whose role/department the ACL authorizes**. Authorization is decided only by the backend (§7), never by the model. The `sensitive` classification label is **informational only** and cannot block anything: such requests go through the same ACL-controlled retrieval as any other (if nothing authorized exists the system abstains, Scenario D). Only the separate credential gate below can refuse a request before retrieval.
2. **Secrets are never disclosed, regardless of authorization.** Passwords, API keys, tokens, private keys, connection strings with credentials, recovery codes, and similar secrets are never returned, even to an authorized user and even if they appear in a document. Layers:
   - **Ingestion:** a deterministic secret scanner (regex patterns + entropy check) runs on extracted text. Detected secret values are replaced with `[REDACTED_SECRET]` *before* chunking, embedding, and storage; the count is recorded in `chunks.secrets_redacted` and the admin UI warns "document contained secrets, redacted". The original uploaded file is not served back through any API.
   - **Request time (the credential gate, deterministic, separate from `sensitive`):** a request for a credential *value* is detected by rules in code, **before any LLM call**, and answered with a fixed refusal pointing to the approved process (password manager / IT Service Desk). On a match there is no memory read, no document retrieval, no Tavily call, no LLM generation, and no memory write; only the audit log runs (storing the matched rule name, not the message text beyond the normal truncated, scanned form).
     - *What it matches (high precision by design):* a value-seeking verb or question form ("what is", "give me", "tell me", "send me", "share", "show me", "I need") together with a credential noun (password, passcode, passphrase, PIN, API key, access token, secret, recovery/backup code, private key, connection string, credentials, "login for"), typically attached to a system or account ("admin", "root", "service account", "Wi-Fi", "VPN gateway", "database", "someone else's").
     - *What it deliberately does not match:* procedure, policy, or help requests that merely mention the word: "How do I reset my password?", "What is the password policy?", "What are the MFA recovery code options?", "I forgot my password", "How do I rotate API keys?", "Where are service account credentials stored (which vault)?". These flow through normal routing. The rule set has an explicit allow-pattern for procedural intent (reset, change, rotate, policy, requirement, expire, how do I, steps, where/which vault) that overrides a weak match; a strong value-seeking pattern ("what is the admin password", "give me the API key") is not overridden.
     - *Honest limits:* a rule set cannot catch every paraphrase, and any rule can false-positive. Misses are caught by the later layers (ingestion redaction, output scanner, validator), so a miss is not a disclosure path. False positives are measured (below) and tuned in Phase 4; the refusal text tells the user how to rephrase a procedure question.
     - *Tests:* a labeled set of at least 40 phrases (positives, negatives, near-miss pairs such as "reset my password" vs "tell me the admin password") with the gate's precision, recall, and false-block rate reported; a test that on a positive match **no retrieval function, LLM client, or Tavily client is ever called** (mocks assert zero calls); a test that Scenario H (authorized confidential procedure) is **not** blocked, for the `sensitive` label and with the gate enabled.
   - **Output:** the final answer and the validator run the same secret scanner; an answer containing a secret pattern is blocked and replaced with the safe refusal. Audit logs, traces, and memory writes use the same scanner (§8.2).
   - **Tests (Phase 9 and per phase):** a document containing a fake password is ingested and the string is absent from SQLite chunks, the text sent to the embedder, API responses, and traces; an authorized IT-staff user can still retrieve the non-secret procedure from a confidential document; an employee cannot retrieve it.
   - Limitation: pattern-based detection cannot catch every secret format (for example a plain-English passphrase). This reduces risk; it is not a guarantee.

### 9.3 External-search gate (summary)
`allow_web = classification in {external_current, both} or (grade says missing info is public product knowledge)`, `AND NOT company_specific_policy_question`, `AND sanitized_query non-empty`. Missing internal policy ⇒ abstain, not web.

*As built (`gates.decide_external`, updated 2026-12-10):* `company_specific_policy_question` has two inputs. The **deterministic regex** (`asks_company_policy`) blocks on every route. The **grader's `company_specific_policy` flag** blocks on `internal_it`, `sensitive` and `both`, but **not on `external_current`**: on that route (the classifier's "outside-world, current events" label) only the regex can block. Reason: a small grader model (gemini-3.5-flash-lite) set the flag for "Is Microsoft Teams having an outage right now?", which vetoed the web search. The grader's flag and the gate inputs are recorded in the trace (`grade_private.company_specific_policy`, `external_search.grader_policy_flag` / `policy_regex_match` / `reason`, `abstain.external_gate`) and therefore in `audit_log.trace_json`. Trade-off: an `external_current`-classified policy question phrased without the regex's words is not stopped by the grader; the sanitizer still removes identifiers and secrets from the query before anything is sent.

---

## 10. SQLite Schema Proposal (`app.db`)

Plain `sqlite3` with a small migrations helper (numbered SQL files). *Why not SQLAlchemy:* an extra ORM layer is unnecessary here and harder to explain than ~8 clear tables.

```sql
CREATE TABLE users (
  user_id TEXT PRIMARY KEY, display_name TEXT, role TEXT NOT NULL CHECK(role IN ('employee','it_staff','admin')),
  department TEXT NOT NULL, password_hash TEXT NOT NULL, created_at TEXT NOT NULL);

CREATE TABLE documents (
  document_id TEXT NOT NULL, version INTEGER NOT NULL,
  document_name TEXT NOT NULL, content_sha256 TEXT NOT NULL, file_type TEXT NOT NULL,
  category TEXT, department TEXT NOT NULL DEFAULT 'all',
  access_level TEXT NOT NULL CHECK(access_level IN ('public','internal','confidential')),
  status TEXT NOT NULL CHECK(status IN ('pending','processing','indexed','failed','superseded','deleted')),
  error_message TEXT, page_count INTEGER, chunk_count INTEGER,
  chunk_size INTEGER, chunk_overlap INTEGER, embedding_model TEXT,
  uploaded_by TEXT, uploaded_at TEXT NOT NULL, indexed_at TEXT,
  PRIMARY KEY (document_id, version));
CREATE INDEX idx_docs_hash ON documents(content_sha256);
-- identical content cannot be indexed twice (duplicate detection)
CREATE UNIQUE INDEX uq_docs_indexed_hash ON documents(content_sha256) WHERE status = 'indexed';
-- at most one searchable version per logical document
CREATE UNIQUE INDEX uq_docs_one_indexed_version ON documents(document_id) WHERE status = 'indexed';

-- bumped in the same transaction as any change to searchable content (BM25 cache invalidation)
CREATE TABLE corpus_state (id INTEGER PRIMARY KEY CHECK(id = 1), version INTEGER NOT NULL DEFAULT 0);
INSERT INTO corpus_state(id, version) VALUES (1, 0);

CREATE TABLE chunks (
  chunk_id TEXT PRIMARY KEY, document_id TEXT NOT NULL, version INTEGER NOT NULL,
  chunk_index INTEGER NOT NULL, page_number INTEGER, section_title TEXT,
  text TEXT NOT NULL, token_count INTEGER NOT NULL, flagged_injection INTEGER DEFAULT 0,
  secrets_redacted INTEGER DEFAULT 0,
  FOREIGN KEY (document_id, version) REFERENCES documents(document_id, version));

-- maps FAISS integer IDs to chunks and keeps embeddings so the FAISS file is a rebuildable cache
CREATE TABLE chunk_vectors (
  vector_id INTEGER PRIMARY KEY AUTOINCREMENT,   -- AUTOINCREMENT: ids are never reused, even after deletes
  chunk_id TEXT NOT NULL UNIQUE REFERENCES chunks(chunk_id),
  embedding BLOB NOT NULL,                       -- 384 float32, L2-normalized (1,536 bytes)
  embedding_model TEXT NOT NULL);

CREATE TABLE user_memories (
  user_id TEXT NOT NULL, memory_key TEXT NOT NULL, memory_value TEXT NOT NULL,
  source_thread_id TEXT, source_request_id TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  PRIMARY KEY (user_id, memory_key));
CREATE TABLE user_memory_history (
  id INTEGER PRIMARY KEY, user_id TEXT, memory_key TEXT, old_value TEXT, new_value TEXT,
  action TEXT, changed_at TEXT);   -- values here also pass the secret filter

CREATE TABLE audit_log (
  request_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, thread_id TEXT, created_at TEXT NOT NULL,
  classification TEXT, retrieval_method TEXT, grade_verdict TEXT, rewrite_count INTEGER,
  external_search_decision TEXT, external_query_sanitized TEXT,
  validation_result TEXT, outcome TEXT,   -- answered | abstained | error
  latency_ms INTEGER, input_tokens INTEGER, output_tokens INTEGER,
  error TEXT, trace_json TEXT);           -- trace holds ids/scores, not document text

CREATE TABLE feedback (
  id INTEGER PRIMARY KEY, request_id TEXT NOT NULL, user_id TEXT NOT NULL,
  rating INTEGER CHECK(rating IN (-1,1)), comment TEXT, created_at TEXT NOT NULL);

CREATE TABLE eval_runs (
  run_id TEXT PRIMARY KEY, started_at TEXT, finished_at TEXT, mode TEXT,   -- baseline|advanced|retrieval-only
  config_json TEXT, status TEXT);                                         -- running|paused|complete
CREATE TABLE eval_results (
  run_id TEXT, case_id TEXT, status TEXT,    -- done|error|quota_paused (enables resume)
  metrics_json TEXT, output_json TEXT, latency_ms INTEGER, tokens INTEGER,
  PRIMARY KEY (run_id, case_id));
```

`checkpoints.db` is created and owned by LangGraph's saver (not hand-designed). SQLite settings: `PRAGMA journal_mode=WAL; foreign_keys=ON; busy_timeout=5000`.

---

## 11. Evaluation Framework (design)

**Dataset:** `eval/dataset.jsonl`, 40–60 cases initially, each with: `id, question, category, expected_route, expected_doc_ids/sections, required_points, expect_external (bool), expect_abstain (bool), expected_citations, memory_setup (optional)`. **Important constraint:** I will also need a *synthetic but realistic corpus* of IT documents for the demo (VPN, MFA, passwords, Teams, etc.). I will write these myself in Phase 2 and label them clearly as demo documents. You may replace them with real ones. Because I write both the corpus and the questions, results can be optimistic; a held-out set written differently (paraphrased by you, or from public docs) is recommended. I will flag this in the report.

- **Retrieval metrics** (no LLM, cheap, fully resumable): Recall@K, Precision@K, MRR, nDCG for dense / BM25 / hybrid / hybrid+rerank.
- **Chunking experiment:** re-chunk and re-embed the corpus under each config into a *throwaway in-memory FAISS flat index* (embeddings cached by chunk-text hash), never touching `data/faiss/`, then run retrieval metrics. Because the flat index is exact, differences between configs come from chunking, not from approximate search.
- **Dense-retrieval correctness test:** for every labeled query and every role scope, ACL-filtered FAISS results must equal a brute-force NumPy search over only the authorized vectors (exact equality of ordered `vector_id` lists under the canonical tie-breaking rule of §17.5.1: quantized score descending, then `vector_id` ascending, applied identically to both sides), including after add/update/delete/reindex and after a save/load cycle.
- **Index reliability tests:** restart persistence, crash-injection between steps of the write protocol followed by `reconcile`, corrupted or missing index file triggering rebuild, and drift injection (extra and missing IDs).
- **Answer metrics:** correctness and faithfulness via LLM-as-judge (Gemini) with required-points checklists and deterministic citation checks. Judge bias is a known limitation (a judge from the same model family); mitigate with a manually reviewed sample of ~15 cases.
- **Agent metrics:** routing accuracy, unnecessary-web-search rate, abstention accuracy, grader accuracy, rewrite success, validator accuracy, memory suite, **credential-gate precision/recall and false-block rate on legitimate confidential-document questions (target: zero false blocks on the labeled Scenario H-style set; reported as measured)**.
- **System metrics:** mean/P95 latency (reported separately for FAISS search, ACL verification, BM25, rerank, and LLM calls), FAISS index load and rebuild time, reconcile time, error rate, ingestion success, token usage; cost computed as tokens × a configurable price table (free tier ⇒ reported as 0 with token counts).
- **Baseline vs advanced:** same corpus, same dataset, same model; baseline = dense top-K → single generation call.
- **Resumability:** each case result is committed to `eval_results` as it completes; on `LLMQuotaError` the run is marked `paused` and `--resume run_id` skips completed cases. Retrieval-only experiments need no LLM quota.
- **Output:** JSON + CSV under `eval/reports/`, run info in SQLite. Reports contain only measured numbers; the report generator refuses to render a metric that has no stored result.

---

## 12. Directory Structure (proposed)

```
ITSpportCopilot/
├─ .env.example
├─ .gitignore
├─ pyproject.toml            # deps + pytest config
├─ README.md
├─ docs/
│  └─ PHASE1_ARCHITECTURE.md
├─ data/                     # git-ignored: app.db, checkpoints.db, uploads/, faiss/ (index.faiss + index.meta.json)
├─ sample_docs/              # demo corpus (clearly labeled synthetic)
├─ src/copilot/
│  ├─ config.py              # pydantic-settings, single Settings object
│  ├─ db.py                  # sqlite connection, migrations, small repo functions
│  ├─ schemas.py             # Pydantic models shared by API/graph
│  ├─ auth.py                # demo users/roles, token dependency, ACL helpers
│  ├─ llm/
│  │  ├─ gemini.py           # client, retry, quota handling, structured output
│  │  └─ prompts.py
│  ├─ ingestion/
│  │  ├─ extract.py          # PDF/DOCX/TXT → blocks
│  │  ├─ chunking.py
│  │  ├─ embeddings.py       # MiniLM wrapper (also used by retrieval)
│  │  ├─ faiss_store.py      # FAISS index, vector-id mapping, atomic save/load, reconcile
│  │  └─ pipeline.py         # orchestrates + status tracking
│  ├─ retrieval/
│  │  ├─ dense.py
│  │  ├─ bm25.py
│  │  ├─ fusion.py           # RRF
│  │  ├─ rerank.py
│  │  └─ retriever.py        # ACL filter + full pipeline
│  ├─ tools/tavily.py        # sanitizer + client + domain policy
│  ├─ memory/
│  │  ├─ store.py            # CRUD on user_memories
│  │  └─ extract.py          # secret filter + extraction call
│  ├─ graph/
│  │  ├─ state.py
│  │  ├─ nodes.py            # all nodes (split later only if too large)
│  │  ├─ routing.py          # conditional-edge functions, web-search gate
│  │  └─ build.py            # StateGraph + checkpointer
│  ├─ validation/citations.py
│  ├─ secrets.py             # shared secret redaction + injection flagging (ingestion, later validator/audit/memory)
│  ├─ audit.py
│  └─ api/
│     ├─ main.py             # app factory, exception handlers, lifespan
│     └─ routes/ chat.py documents.py feedback.py evaluation.py audit.py health.py memory.py
├─ frontend/
│  ├─ app.py                 # entry, login, role switch
│  └─ pages/ 1_Chat.py  2_Admin.py
├─ eval/
│  ├─ dataset.jsonl
│  ├─ run_eval.py            # CLI with --resume
│  ├─ metrics.py             # recall/precision/MRR/nDCG + answer metrics
│  ├─ experiments/           # chunking, reranker ablations
│  └─ reports/               # git-ignored output (JSON/CSV)
├─ tests/
│  ├─ unit/                  # chunking, RRF, BM25 tokenizer, ACL, sanitizer, secret filter
│  ├─ integration/           # ingestion, retrieval, graph paths, memory, API
│  └─ security/              # injection, access, leakage
└─ docker/                   # Dockerfile(s), compose: Phase 9 only
```

*Why `src/` layout, a few big modules, and no abstract base classes:* you asked for avoiding unnecessary abstraction. `nodes.py` starts as one file; splitting is cheap later.

---

## 13. Dependencies and Reasons

| Package | Why needed | Alternative / note |
|---|---|---|
| `langgraph` | Mandated orchestration (StateGraph, conditional edges, checkpointing) | |
| `langgraph-checkpoint-sqlite` | SQLite-backed checkpoints (separate package from langgraph) | Verify pinned version compatibility at Phase 5 (a security advisory listing exists for older releases; pin the latest) |
| `google-genai` | Official Gemini SDK with structured output | Not the legacy `google-generativeai` |
| `faiss-cpu` | Local exact vector search (`IndexIDMap2(IndexFlatIP)`), serialization, `remove_ids`. CPU-only build, no GPU needed | Pinned to 1.16.1. **Verified on your Windows + Python 3.12 machine** (add, search, remove, id map, serialize/deserialize round trip) |
| `tavily-python` | Official Tavily client | Could use `httpx`; the SDK is thin and simpler |
| `sentence-transformers` | Loads MiniLM embeddings **and** CrossEncoder rerankers with one API | Pulls in `torch` (large: ~200 MB CPU wheel on Windows; use the CPU build) |
| `rank-bm25` | BM25Okapi, tiny and readable | Writing BM25 by hand (~40 lines) is an option; I'll decide in Phase 3 |
| `pymupdf>=1.26,<2` | PDF text with page numbers and block/font info (needed for heading detection), plus table detection. **Pinned below 2.0:** pymupdf 2.x pulls in onnxruntime, networkx and other packages; 1.28.x has no dependencies | `pypdf` is lighter but weaker on layout. Note PyMuPDF is AGPL; fine for a portfolio project, flag if commercial |
| `python-docx` | DOCX paragraphs, heading styles, tables | |
| `fastapi`, `uvicorn` | Mandated backend + server | |
| `python-multipart` | File uploads in FastAPI | |
| `streamlit` | Mandated frontend | |
| `httpx` | Streamlit → API calls (also used for tests) | `requests` is acceptable; one choice only |
| `pydantic`, `pydantic-settings` | Models, structured outputs, central config from env | |
| `tiktoken`? | **Not used.** Token counts come from the MiniLM tokenizer (via `transformers`, already a dependency) so chunk limits match the embedder | Avoids a mismatched tokenizer |
| `python-dotenv` | Loaded implicitly by pydantic-settings; no separate dependency | |
| `pytest`, `pytest-mock` (dev) | Tests | `pytest-asyncio` only if we go async |
| `numpy` | Embedding arrays (float32), brute-force verification in tests, metrics math (also arrives with torch) | No `pandas`; CSV via the stdlib `csv` module |
| `passlib[bcrypt]` or `bcrypt` | Demo password hashing | Could use stdlib `hashlib.scrypt` to avoid a dependency (preferred) |

Deliberately **not** used: LangChain (beyond what LangGraph requires), ORMs, Redis/Celery, any other vector database (Chroma etc.) or vector-DB abstraction layer, Pandera, RAGAS/DeepEval. Reason for the last two: evaluation metrics here are small enough to implement transparently; I may reference RAGAS metric definitions but won't depend on it.

**Windows notes:** Python 3.12, `venv` + PowerShell activation, CPU torch wheel, `PYTHONUTF8=1`, paths via `pathlib`, no shell-script-only tooling (a `run.ps1` helper in Phase 6).

---

## 14. Phase-by-Phase Implementation Plan

Each phase ends with tests, a short summary of what is *actually* implemented, and a stop for your approval.

| Phase | Deliverables | Exit criteria (tests) |
|---|---|---|
| **1** (this doc) | Architecture only | Your approval |
| **2 Ingestion** | Project skeleton, config, DB migrations (incl. `chunk_vectors`), extractors, chunker, embeddings, FAISS store (add/remove/save/load/reconcile), versioning/dedup, status tracking, demo corpus | Unit tests: chunker preserves lists/tables, deterministic chunk IDs, empty/malformed files; FAISS tests: add/remove, atomic save/load, restart persistence, crash-injection + reconcile, rebuild from SQLite; integration: ingest → rows in SQLite + vectors in FAISS (no cloud keys needed) |
| **3 Retrieval** | Dense (FAISS + SQLite ACL verification with over-fetch), BM25 tokenizer/index with per-scope cache, RRF, reranker, first labeled retrieval dataset and metrics (dense vs BM25 vs hybrid vs +rerank) | RRF unit tests; ACL leak tests for dense and BM25; ACL-filtered FAISS equals the NumPy brute-force reference over authorized vectors under the deterministic tie-breaking rule (duplicate-chunk and boundary-tie cases included); BM25 cache invalidation tests; real Recall/MRR/nDCG tables **measured** on the demo corpus |
| **4 Graph** | Gemini wrapper, prompts, deterministic credential gate and `refuse_credential`, all nodes except memory persistence, Tavily with sanitizer and gate, audit logging, scenarios A–H | Graph path tests with real Gemini on small cases + unit tests with the LLM function injected for deterministic *control-flow* tests (clearly labeled as control-flow tests, not answer quality); credential-gate labeled-set tests and zero-call mock assertions; Scenario H not blocked |
| **5 Memory** | SqliteSaver, `user_memories`, extractor, secret filter, scenario F | The 7 memory tests from your spec including restart (spawn a fresh process) and isolation |
| **6 API** | All endpoints + memory endpoints, auth dependency, error mapping, OpenAPI docs | FastAPI TestClient tests per endpoint, authz tests |
| **7 Frontend** | Employee chat with real trace, citations, feedback; admin pages | Manual walkthrough + smoke tests; trace renders from `trace` field only |
| **8 Evaluation** | Full dataset (40–60+), all experiments, baseline comparison, reports, resume support | Reports with measured numbers only; limitations section |
| **9 Final** | E2E and security tests, README, diagrams, Docker | Clean-machine setup test from README |

**Honest sizing:** this is several days to weeks of real work; the largest risks are Phase 4 prompt tuning and Phase 8 dataset quality, not code volume.

**Phase 2 status:** the `faiss-cpu` check passed (1.16.1, Python 3.12.1, Windows). Phase 2 is implemented. Phase 3 needs nothing cloud-related; a Gemini key is needed from Phase 4 and a Tavily key from Phase 4.

---

## 15. Risks, API Limits, Costs, and Alternatives

| Risk | Impact | Mitigation / alternative |
|---|---|---|
| **MiniLM 256-token truncation** vs 400–600 spec | Silent dense-recall loss | D2: 256 default, sweep includes spec range, small-to-big as upgrade |
| **FAISS on Windows / Python 3.12** (wheel availability, version-specific API such as selectors) | Install fails or API differs | Verify `pip install faiss-cpu` first in Phase 2, pin the version, use only the stable basics (`IndexIDMap2`, `IndexFlatIP`, `add_with_ids`, `remove_ids`, `serialize_index`); correctness never depends on optional selector features |
| **Index and database drift / crash mid-write** (SQLite and the FAISS file are two stores) | Missing vectors (lost recall) or stale vectors | SQLite is authoritative; embeddings stored in SQLite; "indexed ⇒ vectors durably saved" write order; atomic file replace; startup and admin `reconcile` that repairs missing/extra IDs and rebuilds if the file is corrupt (§17.4, §17.6) |
| **In-RAM flat index scaling** | ~154 MB RAM and slower scans at ~100k chunks (estimate) | Fine for this project (hundreds to low thousands of chunks); ANN (HNSW/IVF) is a documented upgrade path, intentionally not built because it complicates exact ACL filtering |
| **Single-process index** | Two API workers would hold separate in-memory copies | Run one uvicorn worker (documented); reload-on-`corpus_version`-change is the sketched upgrade |
| **Embedding model change** | Stored embeddings become incompatible | `index.meta.json` and `chunk_vectors.embedding_model` record the model; mismatch forces a full re-embed (admin "reindex all") |
| **Gemini free-tier quotas and model churn** (model names change, stable vs preview, shutdowns) | 429s mid-demo or mid-eval; model disappears | Env-configured model IDs, backoff, quota-aware resumable eval, fewer calls per turn, Flash-Lite for cheap steps; verify IDs at Phase 4; prefer stable over preview models |
| **Rate limits during evaluation** (60 cases × ~6 calls × 2 modes ≈ hundreds of calls, plus judge calls) | Eval takes multiple days on a tight free tier | Resume support, retrieval-only metrics need no LLM, judge only on a subset if needed; report that honestly |
| **LLM-as-judge bias / self-made corpus** | Inflated results | Manual review sample, held-out phrasing, disclose limits |
| **Reranker size/latency** | Slow chat on CPU | Small default model (approved), large BGE only as a benchmark, rerank only ~20 candidates, load once, measure and report latency |
| **Local BM25 memory/rebuild cost** | Fine at demo scale, not at 100k+ chunks; rebuilds happen once per scope per corpus change, not per request | Documented; upgrade path is a dedicated search engine such as OpenSearch (explained, not built) |
| **LangGraph/SQLite saver concurrency** | "database is locked" under concurrent requests | WAL, single connection + lock, serialized graph invocations per thread; demo-scale only |
| **Streamlit is not a security boundary** | Role spoofing in UI | Roles come from backend token; UI choice only selects which demo user logs in |
| **Prompt injection is never "solved"** | Residual risk | Layered mitigations + tests; documented as reduced, not eliminated |
| **PDF extraction quality** (scanned PDFs, complex tables, multi-column) | Garbled chunks | Detect near-empty text → fail with "scanned PDF, OCR not supported"; OCR is out of scope (alternative: `ocrmypdf`) |
| **PyMuPDF AGPL** | Licensing if productized | `pypdf` fallback; fine for portfolio |
| **Costs** | Vector search, BM25, reranking, and embeddings are local and free | Remaining paid-risk services are Gemini and Tavily free tiers; paid usage would be dominated by Gemini calls. Tokens are logged per request; a price table is configurable. Local costs are disk (~1.5 KB per chunk embedding) and RAM |

**Practical alternatives (not proposed unless you ask):** a different local engine (Chroma and similar are explicitly excluded by your instructions), Postgres+pgvector (single DB), a hosted reranker API (e.g. Cohere), an LLM-as-reranker via Gemini (cheap to build, burns quota).

---

## 16. Mapping to Your Required Deliverables

| # | Your item | Section |
|---|---|---|
| 1 | Overall architecture | §1 |
| 2 | End-to-end workflow | §2 |
| 3 | LangGraph design | §3 (and §6) |
| 4 | Hybrid retrieval | §5 |
| 5 | Chunking strategy | §5.2 |
| 6 | Reranking | §5.5 |
| 7 | Metadata and access control | §7 |
| 8 | Memory architecture | §8 |
| 9 | Gemini and Tavily | §4 |
| 10 | SQLite schema | §10 |
| 11 | Vector indexing (now FAISS, replaces Pinecone) | §17 |
| 12 | Directory structure | §12 |
| 13 | Dependencies | §13 |
| 14 | Phase plan | §14 |
| 15 | Risks | §15 |

## 17. Dense Vector Indexing Design (FAISS, local)

### 17.1 What is built and why
- **One in-process index:** `faiss.IndexIDMap2(faiss.IndexFlatIP(384))`, from the `faiss-cpu` package.
- **Why a flat (exact) index:** at this scale (hundreds to low thousands of chunks, design ceiling ~100k) brute-force search over 384-dim vectors is fast (estimated low tens of milliseconds at 100k on CPU; to be measured, not assumed). Exact results mean (a) no approximate-search recall loss confusing the evaluation, and (b) ACL post-filtering is provably correct, because filtering an *approximate* index is where recall silently degrades. HNSW/IVF would add tuning and complexity for speed we do not need.
- **Cosine similarity** is inner product on L2-normalized vectors: normalize at embedding time (documents and queries); a test asserts norms ≈ 1.
- **Why `IndexIDMap2`:** a plain flat index uses positional IDs that shift after deletes. The ID-map wrapper lets us supply our own stable int64 IDs and supports `remove_ids`.
- **Nothing else** is stored in FAISS: no text, no document names, no access levels. It is a mapping from integer ID to vector.

### 17.2 Vector-ID to chunk-ID mapping (SQLite)
- `chunk_vectors.vector_id INTEGER PRIMARY KEY AUTOINCREMENT` is the int64 given to FAISS. SQLite `AUTOINCREMENT` guarantees an ID is **never reused**, so a stale FAISS entry can never alias a different chunk.
- `chunk_vectors.chunk_id` is UNIQUE and points to `chunks` (the stable, deterministic string ID `doc_…:v1:0007`). Lookup path: FAISS → `vector_id` → SQLite join → `chunk_id`, text, page, section, document, ACL fields.
- **Embeddings are also stored in SQLite** (`chunk_vectors.embedding`, 1,536 bytes each; ~15 MB per 10k chunks). *Why:* the FAISS file becomes a rebuildable cache. Repair or full rebuild reads vectors from SQLite and never re-runs the embedding model.
- **Reindexing (as built in Phase 2):** a reindex re-runs the pipeline on the stored source file and creates **version N+1 with identical content** (`documents.reindex_of = N`), so the old version stays searchable until the new one is durably saved and promoted. Chunk IDs therefore change on reindex (`…:v2:0000`), because the deterministic ID includes the version and `chunk_vectors.chunk_id` is UNIQUE. The earlier text "same stable chunk_id" was wrong for reindex; it holds only when the same version is rebuilt from SQLite (reconcile).

### 17.3 Persistence on disk
- Files in `data/faiss/` (path from `FAISS_INDEX_DIR`): `index.faiss` and `index.meta.json` with `{format_version, faiss_version, embedding_model, dim, metric, ntotal, id_checksum, corpus_version_at_save, saved_at}`. `id_checksum` is a hash of the sorted vector IDs.
- **Atomic save:** `faiss.serialize_index(index)` → bytes → write `index.faiss.tmp` with normal Python file I/O → `flush` + `fsync` → `os.replace(tmp, final)` (atomic replacement on the same NTFS volume), then the same for the meta file. Short retries on `PermissionError` (Windows antivirus or a lingering handle). *Why `serialize_index` rather than `faiss.write_index`:* it avoids FAISS's C-level file API (known to struggle with non-ASCII Windows paths) and lets us control fsync and the atomic rename.
- **When saved:** after each completed add/delete/reindex batch (not per chunk) and on graceful shutdown. Because SQLite is authoritative, a lost save is repaired, not fatal.
- **Load at startup** (FastAPI lifespan): read both files; validate model, dimension, and format; deserialize; run `reconcile` (§17.6) before serving. Missing, corrupt, or incompatible files trigger a rebuild from `chunk_vectors`.

### 17.4 Write protocols (SQLite first, FAISS second, searchable last)
Invariant: **a document is `indexed` (searchable) only after its vectors are durably saved in the FAISS file.** Search additionally requires `status='indexed'` in SQLite, so vectors that are in FAISS but not indexed in SQLite are never returned.

*Add / new version / reindex of a document*
1. SQLite transaction A: document row `processing`, chunk rows, `chunk_vectors` rows with embeddings. Commit.
2. FAISS: `add_with_ids`, then atomic save.
3. SQLite transaction B: new version → `indexed`, previous version → `superseded`, `corpus_state.version += 1`. Commit. (Searchable only from here; BM25 and ACL-ID caches go stale.)
4. Cleanup: `remove_ids` for the old version's vectors, atomic save, purge the old `chunk_vectors` rows.

*Delete*
1. SQLite transaction: status → `deleted`, `corpus_state.version += 1`. The document is **immediately unsearchable**.
2. `remove_ids`, atomic save, purge `chunk_vectors` rows.

| Crash point | State left behind | Outcome |
|---|---|---|
| After add step 1 | Document `processing`, rows in SQLite, nothing in FAISS | Startup marks it `failed`, purges its vector rows |
| After add step 2 | Vectors in FAISS, document not `indexed` | Never searchable; `reconcile` removes the extras |
| After add step 3 | Searchable, old vectors still present | Old version is `superseded` so SQLite drops it; `reconcile` removes extras |
| During delete after step 1 | Unsearchable document, vectors still in FAISS | `reconcile` removes them |
| During a save | `.tmp` file left over | Old complete file still in place (atomic replace); `.tmp` deleted at startup |

### 17.5 ACL enforcement with a flat index (nothing relies on FAISS metadata)
1. The authenticated user's **scope** (allowed access levels and departments) comes from the token (§7).
2. FAISS search returns the nearest `k_fetch` vectors as `(vector_id, score)`, with `k_fetch = top_k × FAISS_OVERFETCH_FACTOR` (default 4, configurable) at first.
3. One SQLite query joins those IDs to `chunk_vectors → chunks → documents` with `status='indexed'` AND `access_level IN (scope)` AND `department IN (scope)`. Rows not returned are discarded.
4. Sort candidates by the canonical key `(quantized score descending, vector_id ascending)` (§17.5.1) and keep the first `top_k` allowed rows. **If fewer than `top_k` survive and FAISS has more vectors, double `k_fetch` (capped at `ntotal`) and repeat; also repeat if the weakest fetched score still ties the `top_k`-th allowed score (boundary-tie rule, §17.5.1).** The loop terminates and, because the flat index is exact, returns precisely what a search over only authorized vectors would return, in the same order.
5. Only SQLite-verified rows enter graph state, the reranker, or the LLM. Scores or existence of unauthorized chunks are never returned.

Trade-offs:
- **Over-fetch cost:** if a user may see only a small fraction of the corpus (say 10%), roughly 10× over-fetch is needed; the worst case scans all vectors, still milliseconds at demo scale. At very large scale this would be the point to move to ANN or per-scope sub-indexes.
- **Optional optimization (only if measured as needed in Phase 3):** cache an allowed-`vector_id` set per scope (same scope key and `corpus_version` invalidation as BM25) and pass it as a FAISS ID selector. I do not make it the default because selector support through `IndexIDMap2` varies between FAISS versions; correctness never depends on it, because step 3 always runs.
- **Alternative rejected:** separate FAISS index per scope. It avoids over-fetch, but multiplies files and reconcile logic and breaks when roles change.
- **Testable guarantee:** results equal the NumPy reference (same canonical ordering rule) over authorized vectors only (Phase 3 test, for every role). See §17.5.1.

### 17.5.1 Deterministic ordering and tie-breaking
FAISS does not promise any particular order among equal scores, and two mathematically equal scores can differ in the last bit depending on summation order. Exact-equality tests would therefore be flaky unless ordering is defined by us. The rule, applied identically to the retriever and to the NumPy reference:
1. **Quantize** each similarity score to `FAISS_SCORE_DECIMALS` decimal places (default 6; float32 inner products of normalized vectors lie in [-1, 1], so 6 decimals is far above float32 noise but still distinguishes real differences).
2. **Canonical order:** sort by quantized score **descending**, then by **`vector_id` ascending**. In NumPy: `np.lexsort((vector_ids, -quantized_scores))`. In the retriever: the same key applied in Python after the SQLite verification step.
3. **Boundary-tie rule:** FAISS returns only `k_fetch` hits, so a tie at the cutoff could silently drop a lower-`vector_id` item. After filtering, let `s*` be the quantized score of the `top_k`-th allowed candidate. If the weakest *fetched* quantized score is `>= s*` and `k_fetch < ntotal`, double `k_fetch` and search again, so every vector tied with `s*` is in the candidate set before sorting.
4. **Where ties really occur:** identical chunk text (e.g. a boilerplate paragraph repeated in several documents) gives bit-identical embeddings and therefore genuinely equal scores; ascending `vector_id` then favors the older vector deterministically.
5. **Tests (Phase 3):** (a) a corpus with deliberately duplicated chunks, for every role, asserting the FAISS retriever's ordered `vector_id` list equals the NumPy reference's list exactly; (b) a boundary-tie case where more tied vectors than `k_fetch` exist; (c) scores from both implementations agree within 1e-5; (d) the same equality after add/update/delete/reindex and a save/load cycle; (e) repeated runs return identical lists. A failure caused by a quantization-boundary straddle (two implementations rounding a near-identical value to different decimals) would be investigated and reported, not masked by loosening the test.
6. Downstream stages (RRF, reranker) receive the dense list in this canonical order, so their ranks are reproducible.

### 17.6 Reconciliation (startup and admin-triggered)
`reconcile(dry_run)`:
- `expected` = `vector_id`s of chunks belonging to documents with status `indexed`.
- `actual` = IDs in the loaded FAISS index (`faiss.vector_to_array(index.id_map)`).
- `missing = expected − actual` → re-add from `chunk_vectors.embedding` (no model call). `extra = actual − expected` → `remove_ids`. Check `id_checksum` and `ntotal` against the meta file.
- Embedding-model mismatch, wrong dimension, or a corrupt file → full rebuild from SQLite; a model change requires re-embedding via the admin "reindex all".
- Indexed chunks with no stored embedding are reported and their document is marked `failed` (admin must reindex).
- Output `{missing, extra, repaired, rebuilt, duration_ms}` is written to the audit log and shown in the admin UI. `POST /admin/index/reconcile` (a small addition to your endpoint list, admin only) runs it on demand.

### 17.7 Concurrency and process model
One API process, one in-memory index, one lock around mutations; searches take the same lock (FAISS adds during search are not safe). Multiple uvicorn workers are not supported in the demo and the README will say so. The sketched upgrade is to compare `corpus_state.version` with the loaded index's version and reload when different.

### 17.8 Chunking experiments
Experiments build throwaway in-memory flat indexes from the same corpus per chunking configuration (embedding cache keyed by chunk-text hash), never touching `data/faiss/` or the live database.

### 17.9 Deliberately not built
ANN indexes (HNSW/IVF), GPU FAISS, FAISS-level metadata filtering, multi-process index sharing, any other vector database.

---

*End of Phase 1 (Revision 3). This is a design only; no code has been written. Awaiting your approval before Phase 2.*
