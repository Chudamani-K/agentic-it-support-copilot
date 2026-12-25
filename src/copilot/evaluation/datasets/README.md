# Evaluation datasets

Both files were **authored by the project author, on the small sample corpus in `sample_docs/` that the same author wrote**.
They show how this system behaves on questions its author anticipated. The numbers they produce are optimistic and are
**not a benchmark**; they do not generalise to other documents, other questions or other models.

| File | Used by | What it holds |
|---|---|---|
| `retrieval_dataset.jsonl` | `scripts\run_retrieval_eval.py`, `POST /evaluation/run` | 54 questions with the document and phrase that answers each (no model involved) |
| `answer_dataset.jsonl` | `scripts\run_answer_eval.py` | 41 questions (5 optional) with expected outcome (answered / abstained / refused), expected source documents, key facts, forbidden strings and leak markers; see the module docstring of `answer_dataset.py` for every field |

`answer_dataset.jsonl` is checked against the corpus and the access-control rules by `validate_cases` (run it with
`scripts\run_answer_eval.py --validate-only`): unique ids, expected documents exist and are visible to the asking role, every key fact
occurs in the expected documents, and every leak marker of an access-denied case is real text from a document the role may not see.
Changing the file changes its digest, and a run that was started with another digest cannot be resumed.
