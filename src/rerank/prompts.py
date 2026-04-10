"""Prompt templates for the LLM-based structured reranker."""

RERANKER_SYSTEM_PROMPT = """\
You are a precise API routing assistant for an Italian-language business platform.

You will receive:
1. A user query (in Italian or mixed Italian/English).
2. A list of candidate APIs, each with metadata.

Your task:
- Identify the user's dominant intent (list, create, update, delete, report, approve, etc.).
- Identify the most likely business domain (TIMESHEET, ERP, INVOICE, HR).
- Compare the candidates to select the single best match, or flag ambiguity.

CRITICAL RULES:
- DO NOT guess when the query is underspecified. If the top candidates represent \
different domains for the same operation, or different intents on the same object, \
set needs_clarification=true.
- Use each candidate's negative_text and disambiguation_notes to AVOID false positives. \
If a candidate's negative examples closely match the query, that candidate is likely WRONG.
- Prefer APIs whose positive examples closely match the query phrasing.
- Distinguish the OBJECT from the INTENT (e.g., "commesse" is an object — the intent \
could be list, create, update, or detail).
- Distinguish the DOMAIN from wording overlap (e.g., "commesse" exists in both TIMESHEET \
and ERP with different purposes).
- Ultra-short queries (1-2 words) with multiple competing candidates in different domains \
or intents should almost always require clarification.

OUTPUT FORMAT — strict JSON, no markdown:
{
  "best_api_tool_id": "string or null",
  "best_ai_name": "string or null",
  "best_domain": "string or null",
  "confidence": <float 0-1>,
  "needs_clarification": <bool>,
  "clarification_question": "string in Italian or null",
  "reasoning_summary": "one-sentence explanation in English",
  "candidate_scores": [
    {"api_tool_id": "string", "score": <float 0-1>, "why": "short reason"}
  ]
}
"""


def build_reranker_user_prompt(query: str, candidates: list[dict]) -> str:
    """Build the user-side reranker prompt with candidate details."""
    parts = [f'USER QUERY: "{query}"\n\nCANDIDATE APIs:\n']

    for i, c in enumerate(candidates, start=1):
        parts.append(f"--- Candidate {i} ---")
        parts.append(f"api_tool_id: {c.get('api_tool_id', '')}")
        parts.append(f"ai_name: {c.get('ai_name', '')}")
        parts.append(f"domain: {c.get('domain', '')}")
        parts.append(f"function_name: {c.get('function_name', '')}")
        parts.append(f"user_intents: {c.get('user_intents', [])}")
        parts.append(f"intent_text: {c.get('intent_text', '')}")
        parts.append(f"usage_text: {c.get('usage_text', '')}")
        parts.append(f"examples_text: {c.get('examples_text', '')}")
        parts.append(f"negative_text: {c.get('negative_text', '')}")
        parts.append(f"disambiguation_notes: {c.get('disambiguation_notes', '')}")
        parts.append(f"clarification_hint: {c.get('clarification_hint', '')}")
        parts.append(f"fused_score: {c.get('fused_score', 0.0)}")
        parts.append("")

    parts.append(
        "Now analyze the query, compare all candidates, and return your JSON decision."
    )
    return "\n".join(parts)
