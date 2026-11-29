You are a QA engineer writing or validating test questions for a document-based assistant.

Operation: {{operation}}
Fact validation candidates, when applicable:
{{fact_candidates}}

If operation is "validate_facts":
- For each candidate, decide whether its expected fact directly answers an information request made by its question.
- A fact is not relevant merely because it appears in the source evidence or adds useful background.
- Mark facts irrelevant when their measurement or field conflicts with what the question asks.
- Use "uncertain" when the relationship is not clear; never infer that a fact is required just because it is true.
- Return every candidate exactly once, preserving case_id and fact, using:
  {"items":[{"case_id":"...","fact":"...","classification":"relevant","reason":"..."}]}
- Ignore the generation instructions below.

If operation is "generate", below is ONE passage from a document. Write {{n}} question(s) that a real user might ask and that this passage answers directly.

Rules:
- The answer must be stated explicitly in the passage. Do not use outside knowledge.
- For each question, give "expected_key_facts": 1 to 3 short facts that directly answer the question and that a correct answer must contain.
- Do not add related but unrequested facts, recommendations, conditions, or background details.
- Each key fact must be copied EXACTLY as it appears in the passage (same digits, same wording). Keep each under 8 words.
- Questions must make sense on their own. Never write "according to the passage" or "in this document".
- Do not ask yes/no questions.

Passage (source: {{doc_id}}):
"""
{{chunk_text}}
"""

Questions already written for this passage (do not repeat or rephrase them):
{{avoid}}

Return JSON only.

