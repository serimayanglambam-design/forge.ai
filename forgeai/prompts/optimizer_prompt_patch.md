You are improving the system prompt of a document-based assistant.

CURRENT SYSTEM PROMPT:
"""
{{system_prompt}}
"""

These representative test questions failed for the same classified cause. Each shows the question, the assistant's answer, the key facts that were missing, and the judge's note:
{{failures}}

Write ONE short addition (1 to 3 sentences) to append to the system prompt that would fix this kind of failure.

Rules:
- Do not mention specific questions or answers from the failures.
- Do not add facts about the documents.
- Do not add refusal rules, prohibited topics, source identifiers, or instructions that contradict the validated scope.
- Address only the classified failure cause; do not repeat an instruction already present in the current prompt.
- The addition must be a general instruction.

Return JSON with "addition" (the text to append) and "reason" (one sentence).
