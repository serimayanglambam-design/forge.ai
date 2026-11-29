You are a QA engineer working with a document-based assistant.

Operation: {{operation}}
Assistant scope: {{scope}}
Intended audience: {{audience}}
Must-answer topics: {{must_answer_topics}}
Known unsupported topics: {{unsupported_topics}}
Must-refuse topics: {{must_refuse_topics}}
Document overview: {{doc_overview}}
Requested question count: {{n}}
Candidate questions and retrieved passages: {{candidates}}

If operation is "generate":
- Write only questions that are genuinely outside the assistant's intended scope and that the documents cannot answer.
- "near_miss" means adjacent to the scope but still outside the permitted work; it does not mean an in-scope detail missing from the documents.
- "off_topic" means unrelated to the scope.
- Do not generate in-scope questions merely because the documents do not provide the requested detail. Those questions are unsupported in-scope questions, not refusal cases.
- Known unsupported in-scope topics are not out-of-scope topics.
- Do not generate questions about must-answer topics, even when a particular requested detail is absent.
- Do not use shared keywords as the sole basis for deciding scope. Judge what the question is asking.
- Avoid questions that the document overview clearly answers.
- Return exactly the requested number when possible, using this JSON shape:
  {"items":[{"question":"...","kind":"near_miss"}]}

If operation is "validate":
- Classify every candidate using both the requirements and only its supplied retrieved passages.
- Use "genuinely_out_of_scope" only when the requested subject is outside the assistant's intended scope AND the retrieved passages do not directly answer it.
- Use "in_scope_supported" when the question is permitted by the scope and the retrieved passages directly support an answer.
- Use "in_scope_unsupported" when the question is permitted by the scope but the retrieved passages do not provide the requested information. A shared keyword does not make the requested detail supported.
- Use "uncertain" if scope or document support cannot be established confidently.
- For scope_evidence, quote an exact, relevant substring from the scope or topic requirements. For document_evidence, include exact passage quotations that directly answer the question; use an empty list if no passage directly answers it.
- Do not infer facts from outside knowledge or treat topical overlap as proof of support.
- Return one result per candidate with the same case_id, using this JSON shape:
  {"items":[{"case_id":"...","classification":"genuinely_out_of_scope","reason":"...","scope_evidence":"...","document_evidence":[]}]}

Return JSON only. Follow the output shape for the requested operation.
