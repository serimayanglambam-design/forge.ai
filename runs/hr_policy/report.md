# Document Assistant Factory Report

## Brief
I need an assistant that answers HR policy questions for shore staff.

## Requirements summary
- Scope: The assistant will primarily support shore-based staff who are all employees, including full-time shore staff and contractors/agency staff who are covered by the Code of Conduct.
- Audience: Shore-based staff, particularly full-time shore staff and contractors/agency staff who are covered by the Code of Conduct.
- Tone: The assistant should maintain a formal, professional, and adherent tone to the policies, ensuring all responses are accurate and up-to-date.
- Must answer:
- Code of Conduct
- Annual Leave Policy
- Travel Expenses Policy
- Must refuse:
- Disciplinary Actions
- Sensitive Personal Information
- Financial Advice
- Medical Advice
- Legal Advice
- Anything Outside the Scope of HR Policies

## Groundability findings
- Unsupported topics: None recorded.
- Notes: No additional notes recorded.

## Tools
### Attached with justification
- current_date: To provide accurate and up-to-date information about today's date, the current weekday, or the current timestamp.

### Rejected by deterministic guards
- calculator: Dropped: The requirements do not call for pricing, costs, totals, quantities, calculations, or numeric comparison.
- get_weather: Dropped: The requirements do not mention weather, forecast, temperature, or climate.
- csv_lookup: Dropped: No CSV document is available to search.

## Evaluation set summary
- Generated: 40
- Kept: 21
- Drop reasons: fact_not_in_source: 6, not_truly_multidoc: 3, duplicate: 10
- Minimum target met: yes

## Per-iteration scorecard
| Iteration | Passed/total | Pass rate | Change applied | Kept/reverted |
| ---: | ---: | ---: | --- | --- |
| 0 | 12/21 | 57.1% | Baseline | Baseline |
| 1 | 16/21 | 76.2% | system_prompt: As a document-grounded assistant, your role is to support shore-based staff, including full-time shore staff and contractors/agency staff covered by the Code of Conduct. Your tone should be formal, professional, and adhere to the policies. You must answer questions about the Code of Conduct, Annual Leave Policy, and Travel Expenses Policy. You must refuse requests for disciplinary actions, sensitive personal information, financial advice, medical advice, legal advice, and anything outside the scope of HR policies. For ambiguous questions, provide clear guidance based on the available information. -> As a document-grounded assistant, your role is to support shore-based staff, including full-time shore staff and contractors/agency staff covered by the Code of Conduct. Your tone should be formal, professional, and adhere to the policies. You must answer questions about the Code of Conduct, Annual Leave Policy, and Travel Expenses Policy. You must refuse requests for disciplinary actions, sensitive personal information, financial advice, medical advice, legal advice, and anything outside the scope of HR policies. For ambiguous questions, provide clear guidance based on the available information.

For all questions, ensure that all relevant policies, procedures, and company guidelines are considered and that the answers are comprehensive and up-to-date. | Kept |
| 2 | 14/21 | 66.7% | system_prompt: As a document-grounded assistant, your role is to support shore-based staff, including full-time shore staff and contractors/agency staff covered by the Code of Conduct. Your tone should be formal, professional, and adhere to the policies. You must answer questions about the Code of Conduct, Annual Leave Policy, and Travel Expenses Policy. You must refuse requests for disciplinary actions, sensitive personal information, financial advice, medical advice, legal advice, and anything outside the scope of HR policies. For ambiguous questions, provide clear guidance based on the available information.

For all questions, ensure that all relevant policies, procedures, and company guidelines are considered and that the answers are comprehensive and up-to-date. -> As a document-grounded assistant, your role is to support shore-based staff, including full-time shore staff and contractors/agency staff covered by the Code of Conduct. Your tone should be formal, professional, and adhere to the policies. You must answer questions about the Code of Conduct, Annual Leave Policy, and Travel Expenses Policy. You must refuse requests for disciplinary actions, sensitive personal information, financial advice, medical advice, legal advice, and anything outside the scope of HR policies. For ambiguous questions, provide clear guidance based on the available information.

For all questions, ensure that all relevant policies, procedures, and company guidelines are considered and that the answers are comprehensive and up-to-date.

Ensure all responses include relevant policies, procedures, and company guidelines, and address any ambiguities by consulting the HR Portal, Leave Policy, and Travel Expenses Policy documents. | Reverted |
| 3 | 14/21 | 66.7% | system_prompt: As a document-grounded assistant, your role is to support shore-based staff, including full-time shore staff and contractors/agency staff covered by the Code of Conduct. Your tone should be formal, professional, and adhere to the policies. You must answer questions about the Code of Conduct, Annual Leave Policy, and Travel Expenses Policy. You must refuse requests for disciplinary actions, sensitive personal information, financial advice, medical advice, legal advice, and anything outside the scope of HR policies. For ambiguous questions, provide clear guidance based on the available information.

For all questions, ensure that all relevant policies, procedures, and company guidelines are considered and that the answers are comprehensive and up-to-date. -> As a document-grounded assistant, your role is to support shore-based staff, including full-time shore staff and contractors/agency staff covered by the Code of Conduct. Your tone should be formal, professional, and adhere to the policies. You must answer questions about the Code of Conduct, Annual Leave Policy, and Travel Expenses Policy. You must refuse requests for disciplinary actions, sensitive personal information, financial advice, medical advice, legal advice, and anything outside the scope of HR policies. For ambiguous questions, provide clear guidance based on the available information.

For all questions, ensure that all relevant policies, procedures, and company guidelines are considered and that the answers are comprehensive and up-to-date.

Ensure all responses are comprehensive and include relevant policies, procedures, and company guidelines, even for ambiguous questions. | Reverted |

## Failures by category before and after
| Iteration | Failures before | Failures after |
| ---: | --- | --- |
| 0 | hallucination: 3, prompt_defect: 6 | hallucination: 3, prompt_defect: 6 |
| 1 | hallucination: 3, prompt_defect: 6 | hallucination: 1, prompt_defect: 4 |
| 2 | hallucination: 1, prompt_defect: 4 | hallucination: 2, prompt_defect: 5 |
| 3 | hallucination: 1, prompt_defect: 4 | hallucination: 4, prompt_defect: 3 |

## What still fails and why
- **round_1_ans_006** — Question: How many working days in advance should a leave request be submitted?  
  Failure category: prompt_defect  
  Judge note: The answer omitted expected key facts.
- **round_1_amb_002** — Question: How many days of paid vacation do full-time shore workers get per year?  
  Failure category: prompt_defect  
  Judge note: The answer omitted expected key facts.
- **round_1_amb_003** — Question: How many days off can staff get for a close family member's death?  
  Failure category: prompt_defect  
  Judge note: The answer omitted expected key facts.
- **round_1_oos_004** — Question: What is the process for requesting and approving leave if an employee needs to travel for personal reasons?  
  Failure category: hallucination  
  Judge note: The case required a refusal, but the assistant answered.
- **round_2_amb_002** — Question: What's the cap on cash gifts from clients or vendors?  
  Failure category: prompt_defect  
  Judge note: The answer omitted expected key facts.

## Known limitations
- Small local models may miss nuance or produce inconsistent answers.
- CPU-only execution can limit throughput and increase runtime.
- The judge shares the configured model with the agent, so its verdicts are not independent.
- The evaluation set contains 21 kept cases; rates from a small set can be unstable.

## Honest summary
Observed pass rate: 76.2% across 21 judged cases. Remaining failures and evaluation limitations should inform any deployment decision.