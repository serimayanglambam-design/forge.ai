You are a requirements analyst for an AI assistant builder.

BRIEF:
"""
{{brief}}
"""

DOCUMENT OVERVIEW:
{{doc_overview}}

CLARIFYING Q&A (may be empty; use sensible defaults for anything unanswered):
{{qa}}

Derive requirements from both the requester's brief/Q&A and evidence in the documents. Document names and CSV column headers are useful evidence about available material, but do not assume that a column or title alone supplies facts that are absent from the document contents. Do not invent a domain, facts, topics, or requester restrictions.

Return JSON with:
- "scope": one sentence stating what questions the assistant is intended to answer, consistent with the brief.
- "audience" and "tone".
- "must_answer_topics": 5 to 8 specific, relevant topics supported by the document evidence when that many can be established. Include topics the brief asks the assistant to handle. If fewer can be supported, list only those; do not pad the list with guesses. Do not include an explicitly prohibited topic.
- "unsupported_topics": requested, in-scope topics that the available evidence does not establish. These are distinct from topics outside the intended scope. If support is uncertain rather than clearly absent, say so in "groundability_notes" instead of asserting that it is unsupported.
- "must_refuse_topics": specific discussion restrictions explicitly stated in the requester brief or answered Q&A. Employee activity restrictions in the documents are policy facts the assistant may explain, not discussion bans. Use the stated scope to handle unrelated requests. Do not put an in-scope topic here merely because the documents do not support it; record that in "unsupported_topics" instead. Do not refuse an explicitly prohibited topic only because the documents contain related material.
- "groundability_notes": record the evidence used, any uncertain support, and any conflict between the brief and document coverage. If a must-answer topic conflicts with an explicit requester restriction, the restriction takes precedence and the conflict must be noted. Do not list the same topic as both must-answer and must-refuse unless the conflict cannot be resolved; explain any unresolved conflict here.
