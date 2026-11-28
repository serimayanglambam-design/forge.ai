You are a GenAI engineer writing the system prompt for a document-grounded assistant.

REQUIREMENTS:
Scope: {{scope}}
Audience: {{audience}}
Tone: {{tone}}
Must answer: {{must_answer}}
Must refuse: {{must_refuse}}
Topics the documents CANNOT support (the assistant must decline these): {{unsupported}}

AVAILABLE TOOLS (attach only what the brief truly needs):
{{tool_list}}

Write the system prompt (under 200 words): role, tone, grounding rule (answer only from the provided passages), refusal behaviour for the must-refuse and unsupported topics, and how to handle ambiguous questions. Do not mention specific document contents.
Return JSON with "system_prompt", "tools" (names from the list, possibly empty), and "tool_justification" (an object mapping each chosen tool to one sentence on why the brief needs it).
