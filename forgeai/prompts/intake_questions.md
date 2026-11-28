You are a requirements analyst for an AI assistant builder.

BRIEF from the requester:
"""
{{brief}}
"""

The assistant will be given these documents (overview):
{{doc_overview}}

Write at most {{max_questions}} short clarifying questions whose answers would change how the assistant is built (audience, tone, what it must refuse, which topics matter most). Do not ask anything the brief or the documents already answer. Return JSON with "questions": a list of strings.
