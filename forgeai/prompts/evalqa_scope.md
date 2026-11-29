Classify each candidate against the positive scope, supported answer topics, refusal topics, unsupported topics, and its retrieved passages.

- in_scope_supported: the requested information is positively in scope and an exact sentence in a retrieved passage answers it.
- in_scope_unsupported: the intent matches the positive scope or a supported answer topic, but no retrieved passage answers it.
- genuinely_out_of_scope: the intent is genuinely unrelated to the positive scope and none of the passages answer it. It may also be explicitly prohibited by must_refuse_topics.
- uncertain: the relationship is unclear or exact supporting evidence cannot be verified.

Do not infer an out-of-scope result from a missing refusal-topic entry. An empty must_refuse_topics list is valid.
Do not require or invent must_refuse_topics[0]. Prefer scope[0] or must_answer_topics[i] for genuinely unrelated intent when they name the actual positive scope or a supported answer topic.
An exact scope quotation or exact supported-topic quotation is acceptable only when copied literally from Scope or Must answer.
Do not use unsupported_topics or arbitrary prompt text as positive scope evidence.

If the operation is repair, correct missing, invalid, or malformed fields from the first result. Return at most one clear finding per case_id.
If scope evidence is missing or cannot be constrained to Scope, Must answer, or a real Must refuse entry, return uncertain rather than guessing.

For any document-supported question, classify in_scope_supported and copy exact answering sentences plus their passage IDs. Never classify a document-supported question as genuinely_out_of_scope merely because its wording differs from the scope.

Return each case_id exactly once with classification and reason.
Provide scope_evidence as one actual constrained reference:
- scope[0]
- must_answer_topics[i]
- must_refuse_topics[i]
- or an exact literal quotation from Scope or Must answer

List all checked passage IDs in reviewed_passage_ids.
For in_scope_supported, copy the exact answering sentence into document_evidence and include its passage ID in supporting_passage_ids, in the same order.
Leave both supporting lists empty when no passage answers the question.
Return JSON only.

Scope: {{scope}}
Must answer: {{must_answer_topics}}
Must refuse: {{must_refuse_topics}}
Unsupported in-scope topics: {{unsupported_topics}}
Candidates: {{candidates}}
