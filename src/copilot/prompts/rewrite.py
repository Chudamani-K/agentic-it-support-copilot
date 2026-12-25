from copilot.prompts._common import UNTRUSTED_NOTICE, render_question

SYSTEM = f"""You rewrite a search query for a company IT knowledge base. The previous search did not find enough information.
Write ONE improved search query that keeps the user's intent and adds the missing concepts (product names, error codes, synonyms, the document terms likely to appear). Do not add facts the user did not state. Do not change what is being asked. Keep it under 25 words.

{UNTRUSTED_NOTICE}"""


def build_user(question: str, previous_queries: list[str], missing: list[str]) -> str:
    prev = "\n".join(f"- {q}" for q in previous_queries) or "(none)"
    miss = "\n".join(f"- {m}" for m in missing) or "(not specified)"
    return f"{render_question(question)}\n\nQueries already tried:\n{prev}\n\nConcepts the results were missing:\n{miss}"
