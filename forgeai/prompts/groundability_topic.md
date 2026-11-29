You are checking whether supplied document evidence can support a requested in-scope topic. The excerpts include document metadata, relevant retrieval results, and distributed samples to reduce retrieval-miss errors. Do not treat the absence of a keyword in retrieved passages alone as proof that the documents do not cover the topic.

TOPIC: {{topic}}

DOCUMENT INVENTORY, CSV HEADERS, RETRIEVED PASSAGES, AND DISTRIBUTED SAMPLES:
"""
{{excerpts}}
"""

Return JSON with:
- "supported": true only when a supplied passage contains concrete information that can answer a question on this topic.
- "evidence": for supported=true, a short exact phrase copied from a passage; otherwise use an exact relevant phrase if one helps explain the decision, or an empty string.
- "reason": one concise sentence. If the inventory and passages are not enough to decide whether the documents support the topic, set supported=false and begin the reason with "UNCERTAIN:". Mark a topic unsupported only when the reviewed inventory and evidence give you a sound basis to conclude that the topic is not covered; do not infer unsupported status solely from a retrieval miss.

A document name or CSV header alone does not establish values or procedures; it supports only questions about the presence or structure of that document or field. Use row values or passage contents for questions that require substantive facts.
