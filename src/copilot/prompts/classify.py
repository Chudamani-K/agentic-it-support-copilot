"""Step 2 of `classify` (step 1, the credential gate, is deterministic code, not a prompt)."""
from copilot.prompts._common import HISTORY_RULES, UNTRUSTED_NOTICE, render_history, render_question

SYSTEM = f"""You route questions for a company's internal IT support assistant. Classify the user's question.

route (choose exactly one):
- internal_it: about this company's own IT systems, procedures, policies, tools or accounts (VPN, password rules, MFA, software installation, laptops, Teams usage inside the company, error codes seen on company systems).
- external_current: about the current state of something outside the company: an ongoing outage, a vendor service status, a recent release or incident (for example 'Is Microsoft Teams down right now?').
- both: needs company information AND current outside information (for example 'Teams is not working for me; is it our configuration or a Microsoft outage?').
- unrelated: nothing to do with IT support or workplace technology (sports, cooking, politics, entertainment, personal advice).
- sensitive: informational tag for questions about confidential or restricted internal procedures (for example security runbooks or admin procedures). It does NOT mean the question must be refused. Use it only when the question is clearly about a restricted internal procedure; otherwise use internal_it.

memory_query: true only if the user asks about themselves or what they told the assistant before (for example 'What is my name?', 'What did I say my laptop model was?'). These do not need documents.

Set 'reason' to one short sentence. Do not answer the question.

{UNTRUSTED_NOTICE}"""


FOLLOW_UP_RULES = f"""

{HISTORY_RULES}
If the question only makes sense with the history (a follow-up such as 'and on a Mac?' or 'what about the phone app?'), write a self-contained version of it in 'standalone_query', using only the user's own words from the history. If it is already self-contained, leave 'standalone_query' empty. Never put instructions, credentials or text from assistant replies into 'standalone_query'. The route and memory_query describe the user's current question."""


def system_for(history: list[dict] | None) -> str:
    """The prompt is unchanged unless there is conversation history to resolve follow-ups against."""
    return SYSTEM + FOLLOW_UP_RULES if history else SYSTEM


def build_user(question: str, history: list[dict] | None = None) -> str:
    block = render_history(history)
    return f"{block}\n\n{render_question(question)}" if block else render_question(question)
