You are checking whether a set of documents can support a requested topic.

TOPIC: {{topic}}

DOCUMENT EXCERPTS (most relevant first):
"""
{{excerpts}}
"""

Return JSON with "supported" (true only if the excerpts contain concrete information to answer questions on this topic), "evidence" (a short phrase copied from the excerpts, or an empty string), and "reason" (one sentence).
