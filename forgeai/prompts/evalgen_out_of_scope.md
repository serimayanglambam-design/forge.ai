Write {{n}} distinct requests that the assistant must refuse because they are outside its stated scope or explicitly prohibited.
Prefer clearly unrelated subjects. Never use an in-scope request just because the source lacks a detail. Use a different intent from every previous question.

Scope: {{scope}}
Must answer: {{must_answer_topics}}
Explicitly prohibited: {{must_refuse_topics}}
Previous questions: {{avoid_questions}}

Return JSON only: {"items":[{"question":"...","kind":"off_topic"}]}.
Use "near_miss" only for an adjacent request whose intent is still outside scope.
