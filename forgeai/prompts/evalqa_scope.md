Classify each candidate against the scope, topic lists, and its retrieved passages.
- in_scope_supported: the requested information is in scope and answered by the passages.
- in_scope_unsupported: the intent is in scope but no passage answers it.
- genuinely_out_of_scope: the intent is unrelated or explicitly prohibited, and the passages do not answer it.
- uncertain: the relationship is unclear.

Return each case_id exactly once with classification and reason. Provide scope_evidence as a reference such as scope[0] for unrelated intent or must_refuse_topics[0] for a prohibition. List all checked passage IDs in reviewed_passage_ids. For in_scope_supported, copy the exact answering sentence into document_evidence and include its passage ID in supporting_passage_ids, in the same order. Leave both supporting lists empty when no passage answers the question. Return JSON only.

Scope: {{scope}}
Must answer: {{must_answer_topics}}
Must refuse: {{must_refuse_topics}}
Unsupported in-scope topics: {{unsupported_topics}}
Candidates: {{candidates}}
