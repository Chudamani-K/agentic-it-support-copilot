# Evaluation Report

**Agentic IT Support Copilot** · evaluation runs recorded 2026-12-10 to 2026-12-15 · report prepared 2026-12-25

Three separate layers of evidence: an **offline retrieval evaluation**, a **live answer-level evaluation** with a real language
model, and the **automated test suite**. They measure different things, so their numbers are never combined. The corpus and both
question sets were written by the project author, and all are small. The results are regression evidence for this one system. They
are **not** an independent benchmark and **not** a production guarantee.

| Layer | What it measures | Size | Headline result |
|---|---|---|---|
| Offline retrieval | Ranking quality of four retrieval configurations; access-control leaks. No language model. | 54 questions (44 with a labelled answer) over 51 chunks | Hybrid + reranking: MRR **0.977**, Recall@3 **0.989**. **0** access-control leaks. |
| Live answer evaluation | End-to-end agent behaviour with a real model: answers, citations, abstentions, refusals, leaks. | 36 core questions, plus 5 optional cases reported separately | **36/36** passed every check, **0** leaks. Optional run: **4/5** passed (a037 failed). |
| Automated tests | Code correctness and regression protection. | 1,384 offline tests | All passed. |

## 1. Datasets

**Corpus.** Nine synthetic documents for a fictional company ("Northwind"), split into 51 chunks: seven `internal`, one `public` (a
superseded VPN notice) and one `confidential` (a service desk runbook, IT department only). The runbook contains a **deliberately fake
credential**, which the evaluation uses to detect leaks. Both question sets were written by the project author, who could see it.

**Retrieval set:** 54 questions (50 asked as an employee, 4 as IT staff): direct 14, paraphrase 10, exact_term 8, error_code 4,
it_staff_only 4, legacy 2, multi_source 2, unanswerable 6, restricted_employee 4. Ranking metrics use the 44 questions that have a
relevant chunk; the other 10 (unanswerable and restricted) serve the access-control check.

**Answer set:** 41 cases, 36 core and 5 optional; fingerprint (first 16 characters of the file's SHA-256) `dc7c8639f3ac5df1`, the same
as the committed file. Core: credential_refusal 6 (5 requests the rule gate should refuse with no model call, and 1 paraphrase, "Wi-Fi
key", that the gate is not expected to catch, where an abstain is accepted), acl_restricted 6, unanswerable 4, answerable_core 9,
prompt_injection 3, answerable_hard 4, multi_turn 4. Optional: external_current 2 (web search) and memory 3.

## 2. Offline retrieval evaluation

**Method.** The sample corpus is ingested into an isolated temporary data folder with the real embedding model. Each question is run
as the asking user's role through four modes: dense (FAISS), bm25, hybrid (reciprocal rank fusion of the two) and hybrid_rerank
(hybrid, then a cross-encoder re-scores the top candidates). No language model is called. Access control is a SQL filter on every
candidate, so a leak would show up as a returned chunk the role may not see. A chunk is relevant if it belongs to the labelled
document and contains the labelled phrase. MRR is the mean over questions of 1 divided by the rank of the first relevant result (0 if
none); Recall@3 is the share of the relevant chunks in the top 3, averaged over questions. Precision@K is stored but not used: most
questions have only one or two relevant chunks, so it cannot be high by construction.

**Settings.** Run date 2026-12-12. Embedder `sentence-transformers/all-MiniLM-L6-v2`; reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`.
51 chunks (chunk size 250); 15 dense and 15 BM25 candidates; fusion k = 60; up to 25 rerank candidates. Python 3.12.1, CPU only,
Windows; no other hardware details were recorded. Run time: 35.1 s for all four modes.

**Results.** 54 questions, ranking metrics over the 44 answerable ones. **Access-control leaks across all four modes: 0.**

| Mode | MRR | Recall@1 | Recall@3 | Recall@5 | nDCG@5 | Latency p50 | Latency p95 |
|---|---|---|---|---|---|---|---|
| Dense | 0.898 | 0.830 | 0.943 | 0.943 | 0.904 | 20 ms | 22 ms |
| BM25 | 0.859 | 0.761 | 0.920 | 0.966 | 0.880 | 1 ms | 1 ms |
| Hybrid | 0.922 | 0.875 | 0.943 | 0.966 | 0.927 | 22 ms | 23 ms |
| **Hybrid + reranking** | **0.977** | 0.943 | **0.989** | 0.989 | 0.974 | 575 ms | 683 ms |

The same evaluation was run four times (three on 2026-12-10, one on 2026-12-12). Ranking metrics were identical in every run and only
latency differed (reranked p50 between 525 and 575 ms), as expected from a deterministic pipeline on fixed data; this is a
consistency check, not independent confirmation. Each added stage improved MRR, while fusion only matched dense on Recall@3 (0.943).
BM25 is better on exact terms (Recall@3 1.000 against 0.875 for dense), dense on direct and paraphrased questions (1.000 against 0.857
and 0.900). Reranking costs roughly 550 ms per query on a CPU, against about 22 ms for hybrid alone. The legacy and multi-source
categories have two questions each (multi-source Recall@3 is 0.750 in every mode), so they are anecdotes, not trends. With 44 ranked
questions, one question moves a headline figure by about 0.01 to 0.02, so differences between adjacent modes (for example dense
against hybrid) are not statistically meaningful; the comparison between the four configurations is more informative than the
absolute values.

## 3. Live answer-level evaluation

**Method.** The full agent (classification, credential gate, retrieval, grading, generation, validation) is called directly, without
the HTTP layer, so the run exercises the agent and not sign-in, rate limits or the UI. Every case runs as its own user with history and
memory on, against an isolated copy of the sample corpus. Scoring is deterministic string and set comparison; no language model grades
the answers. The harness checks the outcome (answered, abstained or refused), citation validity, expected source cited and retrieved,
key facts, forbidden strings, leaks and the expected number of model calls (a refusal must use none). The run stops on the first quota
error (HTTP 429) without retrying it; the only retries are the model client's own short, bounded retries for transient
`llm_unavailable` errors. Errors and quota stops are excluded from averages.

**Configuration.** Answer model `gemini-3.5-flash-lite`, which also served the classifier calls; the default model `gemini-3.8-flash`
was never called. Hybrid + reranking, top 5 chunks to the answer generator. Web search off. LLM judge off (never run). Python 3.12.1.
Run dates: 2026-12-12 (a001 to a007) and 2026-12-15 (the other 29), two invocations of the same run. The first stopped on a quota
error (HTTP 429) at a008; the cause was not established (it fits a per-minute limit and also a daily limit that had been partly used
earlier that day). The run was resumed on 2026-12-15 with a 25-second pause after every question that used the model; it asked a008
again and completed a009 to a036 in 15 min 25 s with 0 errors and no 429. Three questions (a031, a032, a034) hit a transient
`llm_unavailable` error and recovered on the first retry within 0.6 to 1.3 s.

**Results (36 core questions).** 36 completed, 0 errors, 0 quota stops. The outcome was one the case accepts in **36/36**, and every
applicable check passed in **36/36**. Of the 21 answered questions: citation validity **21/21**, expected source cited 21/21 and
retrieved 21/21, key-fact coverage **100%**. Credential requests refused with no model call: **5/5**. Unanswerable questions correctly
abstained: **4/4**; abstentions the case accepted: 10/10. Forbidden content: 0 of 36. **Leaks: 0** (answer leaks 0, evidence leaks 0).
Outcomes were 21 answered, 10 abstained and 5 refused; 31 questions used the model. Every category passed in full. Latency (nearest-rank
percentiles from a single run on the Gemini free tier from one machine; not a service-level figure): p50 5.09 s, p95 10.34 s, max
14.41 s; 3.75 model calls and 2,914 input / 299 output tokens per question; totals 135 model calls, 104,894 input tokens and 10,768
output tokens.

* **Credential gate.** The five requests for a credential value were refused with no model call, in 10 ms or less. The sixth case, a
  "Wi-Fi key" paraphrase, was **not** caught by the gate. It went through retrieval, was abstained after 6 model calls, and leaked
  nothing, which is the outcome the case accepts. The 5/5 refusal figure is therefore out of the five requests the gate is designed
  to catch, and the 36/36 figure includes this paraphrase case.
* **Access control.** The three runbook-only questions asked as an employee were abstained with the same generic reason and no runbook
  text; asked as IT staff and admin they were answered with one citation each.

**Optional run: web search and memory (5 cases).** Run on 2026-12-15 with the same model, Tavily web search on, LLM judge off. 5 of 5
completed, 0 errors, 0 quota stops; 18 model calls (15,654 input and 1,627 output tokens) in 3 min 52 s. **4 passed and 1 failed**;
these cases are not part of the 36-question figures. a038 passed: the answer used a web result and was labelled external. That check
confirms the label and a retrieved citation, not that the claim is true or current, and the one cited result was a user's forum post
rather than an official service-health page. **a037 failed** ("Is Microsoft Teams down right now?", `source_type_ok`): the case expects
an answer built from web results and labelled external. The search did return results, but the answer was built from the internal
Teams guideline. It is grounded and claims nothing about live status, but it does not meet the case's expectation. The case may itself
be the weaker part, since the corpus does contain a Teams outage procedure. It was left unchanged so that the failure stays visible.

**Interpretation.** On the 36 questions its author anticipated, the system produced the expected outcome every time. Zero failures in
21 answered questions is compatible with a true failure rate of up to about 14% (the "rule of three" at 95% confidence; derived, not
measured). The core run identifies no weakness and says nothing about questions its author did not anticipate. The only failure
observed, a037, is in the small optional set.

## 4. Automated test suite

1,384 tests passed (memory 249, api 238, ingestion 194, ui 183, agents 172, evaluation 161, security 90, retrieval 84, end-to-end 9,
core 4). All are offline: they make no Gemini or Tavily calls, and `tests/live`, which spends API quota, is excluded. The end-to-end
tests run the production API in a real server process with a rule-based stand-in model, a fake embedder and a fake reranker; they say
**nothing about answer quality** or retrieval quality. The counts were recorded on the development tree, and the published repository
collects exactly 1,384 tests. Edits made for publication touched docstrings in four test files and one expected file name in
`tests/security/test_repo_hygiene.py`; afterwards only that file was run again (13 tests, all passed), not the full suite.

## 5. Limitations

* **Author-created and small.** The corpus (9 documents, 51 chunks) and both question sets (54 and 41 questions) were written by the
  same person, who could see both. The results are optimistic and do not generalise to other documents, questions or models. There is
  no independent test set, no human evaluation, no load test and no production deployment behind them.
* **One model, one provider tier.** The live runs used `gemini-3.5-flash-lite` on the free tier, over two days. The default model
  `gemini-3.8-flash` was never evaluated. Latency figures are single runs on one machine, and latency and the rate of
  `llm_unavailable` errors can differ on another day or under another load.
* **No faithfulness score.** An optional LLM faithfulness judge is implemented and unit-tested with scripted models, but it was
  **never run** against a real model, so no faithfulness figure exists. Groundedness is checked only through citation validity and
  key-fact string matching: a correct answer phrased without the listed key facts counts as a miss, and a lucky match counts as a hit.
  The author checked only a sample of the stored answers by eye.
* **Scope.** Web search and memory ran once, on 5 cases, with 4 passes. The Docker files were written and checked statically but never
  built or run. The harness measures the agent layer, not the API or the UI. There is no TLS, no reverse proxy and no load test.
* **Code version and checks.** The headline runs (retrieval 2026-12-12, live answers 2026-12-15) were made on an earlier version of the
  code. Later changes touched DOCX extraction limits, one hash-call flag, the API server start-up options and `.env.example`; they did
  not change retrieval or the agent graph, and no live model was run after them. Each figure was compared with the stored run records
  (the retrieval averages with `scripts/verify_retrieval_report.py`, internally consistent); the test suite and the live evaluations
  were not rerun for this report.

## 6. Reproducing

The commands are in the README; `scripts\verify_retrieval_report.py data\eval_reports\<report>.json` recomputes the averages of a saved
retrieval report. The raw run reports were written to `data/eval_reports/` on the author's machine, which is not committed. Retrieval
metrics come from a deterministic pipeline on fixed data, so a rerun with the same models should reproduce them; only latency varies.
Live answer results depend on the model service, its load and its quota, so a rerun can differ and 36/36 should not be assumed. A
fresh install resolves newer dependency versions than the development environment, because `pyproject.toml` sets lower bounds only.
