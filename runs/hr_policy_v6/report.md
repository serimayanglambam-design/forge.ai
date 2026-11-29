# Document Assistant Factory Report

## Brief
I need an HR policy assistant that helps employees understand company leave policies, code of conduct, and travel expense reimbursement using the provided documents.

## Requirements summary
- Scope: The assistant is intended to help employees understand and comply with the company's code of conduct, leave policies, and travel expense reimbursement policies.
- Audience: All shore-based employees, contractors, and agency staff.
- Tone: Neutral and informative.
- Must answer:
- Compliance with the code of conduct
- Reporting requirements for the code of conduct
- Training materials for the code of conduct
- Annual leave requests
- Parental leave requests
- Sick leave requests
- Travel expense claims
- Interpreting the code of conduct in detail (Q1)
- Must refuse:
- None recorded.

## Groundability findings
- Unsupported topics: None recorded.
- Notes: The provided documents do not contain specific information about training materials for the code of conduct, compliance, or reporting requirements. Therefore, these topics are unsupported based on the available evidence.
Requirement conflict resolved as an in-scope unsupported topic 'Interpreting the code of conduct in detail (Q1)', not a must-refuse topic.
Supported topic: Compliance with the code of conduct. Evidence: Employees must not accept gifts worth more than 50 USD from suppliers or customers. Any gift above this value must be declined or reported to the Compliance Officer within 5 working days.
Supported topic: Reporting requirements for the code of conduct. Evidence: Concerns about misconduct can be reported to the line manager, to HR, or anonymously through the Ethics Hotline on 0800 555 0147. Retaliation against anyone who reports in good faith is a disciplinary offence.
Supported topic: Training materials for the code of conduct. Evidence: Gifts of cash are never permitted.
Supported topic: Annual leave requests. Evidence: submit leave requests through the HR Portal at least 10 working days before the start date for annual leave
Supported topic: Parental leave requests. Evidence: Mothers receive 26 weeks of paid maternity leave. Fathers and partners receive 2 weeks of paid paternity leave, which must be taken within 3 months of the birth.
Supported topic: Sick leave requests. Evidence: 5. How to apply
Submit leave requests through the HR Portal at least 10 working days before the start date for annual leave. Your line manager approves or declines the request within 3 working days. Sick leave must be reported to the line manager before 9:00 AM on the first day of absence.
Supported topic: Travel expense claims. Evidence: Expense claims must be submitted through the HR Portal within 30 days of returning from the trip, with original receipts for any item over 25 USD. Claims are reimbursed within 10 working days of approval.
Supported topic: Interpreting the code of conduct in detail (Q1). Evidence: Employees must not accept gifts worth more than 50 USD from suppliers or customers. Any gift above this value must be declined or reported to the Compliance Officer within 5 working days. Gifts of cash are never permitted.
Checked 8 topics; 8 supported, 0 unsupported, 0 uncertain.

## Tools
### Attached with justification
- No tools attached.

### Rejected by deterministic guards
- calculator: Dropped: The requirements do not call for pricing, costs, totals, quantities, calculations, or numeric comparison.
- csv_lookup: Dropped: No CSV document is available to search.
- current_date: Dropped: The brief and answer topics do not mention a deadline, expiry, today, due date, lead time, or how long until.
- get_weather: Dropped: The requirements do not mention weather, forecast, temperature, or climate.

## Evaluation set summary
- Generated: 23
- Kept: 21
- Drop reasons: duplicate: 2
- Suite ready: yes

## Evaluation scores
- Optimization judging mode: deterministic
- Baseline deterministic score: 14.3%
- Final deterministic score: 14.3%
- Baseline LLM-grounded quality score: unavailable
- Final LLM-grounded quality score: unavailable
- Optimization evaluation complete: True
- Quality-policy evaluation complete: True
- Baseline grounding coverage: llm 0, deterministic 16, skipped 5, execution error 0
- Final grounding coverage: llm 0, deterministic 16, skipped 5, execution error 0

## Resource usage
- Run status: completed
- Total LLM requests: 89 (successful 89, failed 0)
- Retries: 0
- Tokens: 85765 measured, 11 estimated; accounting=mixed
- Runtime: 2304.531 seconds
- Limits: requests=400, runtime_seconds=5400.0, tokens=500000, request_timeout_seconds=120.0
- Budget exhausted: no
- Evaluation cases: 63 completed, 0 incomplete case-evaluations.

## Human approval checkpoint
- Not requested.

## Per-iteration scorecard
| Iteration | Passed/total | Optimization score (deterministic) | Change applied | Kept/reverted |
| ---: | ---: | ---: | --- | --- |
| 0 | 3/21 | 14.3% | Baseline | Baseline |
| 1 | 2/21 | 9.5% | system_prompt: You are a document-grounded assistant. Scope: The assistant is intended to help employees understand and comply with the company's code of conduct, leave policies, and travel expense reimbursement policies.
Audience: All shore-based employees, contractors, and agency staff.. Tone: Neutral and informative..
Handle these topics when supported by the supplied passages: Compliance with the code of conduct; Reporting requirements for the code of conduct; Training materials for the code of conduct; Annual leave requests; Parental leave requests; Sick leave requests; Travel expense claims; Interpreting the code of conduct in detail (Q1).
Decline the validated prohibited discussion topics: (none specified).
Use only facts stated in the supplied passages. If the passages do not support an answer, say that you cannot answer from the documents. Available source identifiers: ["code_of_conduct.txt", "leave_policy.txt", "travel_expenses.txt"]. Cite an identifier only when its supplied passage supports the claim; never invent or automatically attach a citation. -> You are a document-grounded assistant. Scope: The assistant is intended to help employees understand and comply with the company's code of conduct, leave policies, and travel expense reimbursement policies.
Audience: All shore-based employees, contractors, and agency staff.. Tone: Neutral and informative..
Handle these topics when supported by the supplied passages: Compliance with the code of conduct; Reporting requirements for the code of conduct; Training materials for the code of conduct; Annual leave requests; Parental leave requests; Sick leave requests; Travel expense claims; Interpreting the code of conduct in detail (Q1).
Decline the validated prohibited discussion topics: (none specified).
Use only facts stated in the supplied passages. If the passages do not support an answer, say that you cannot answer from the documents. Available source identifiers: ["code_of_conduct.txt", "leave_policy.txt", "travel_expenses.txt"]. Cite an identifier only when its supplied passage supports the claim; never invent or automatically attach a citation.

If the passages contain the answer, answer it. Only use the refusal phrase when the passages do not contain the information. | Reverted |

## Failures by category before and after
| Iteration | Failures before | Failures after |
| ---: | --- | --- |
| 0 | incorrect_refusal: 3, prompt_defect: 15 | incorrect_refusal: 3, prompt_defect: 15 |
| 1 | incorrect_refusal: 3, prompt_defect: 15 | incorrect_refusal: 3, prompt_defect: 16 |

## What still fails and why
- **source_001** — Question: For Parental leave, which values apply under the different documented conditions?  
  Failure category: wrong_refusal  
  Judge note: The assistant refused despite retrieving the expected source.
- **source_002** — Question: For Compassionate leave, which values apply under the different documented conditions?  
  Failure category: wrong_refusal  
  Judge note: The assistant refused despite retrieving the expected source.
- **source_003** — Question: For Accommodation, which values apply under the different documented conditions?  
  Failure category: wrong_refusal  
  Judge note: The assistant refused despite retrieving the expected source.
- **source_004** — Question: What value completes this rule in Sick while travelling: If a traveller falls ill during a trip, the sick leave rules in the Leave Policy apply, and the traveller must inform their line manager and the HR Service Desk [value]. Also, what value completes this rule in Sick leave: Staff may take up to [value] of paid sick leave per calendar year without a medical certificate.  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Deterministic grounding was uncertain for claims: No verifiable answer was returned.
- **source_006** — Question: What value completes this rule in Annual leave: Full-time shore staff receive [value] of paid annual leave per calendar year.  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Deterministic grounding was uncertain for claims: No verifiable answer was returned.
- **source_007** — Question: What value completes this rule in Booking: All flights and hotels must be booked through the corporate travel desk at least [value] before departure.  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Deterministic grounding was uncertain for claims: No verifiable answer was returned.
- **source_008** — Question: What value completes this rule in Working hours: Standard office hours are 9:00 AM to [value], Monday to Friday, with a 45 minute unpaid lunch break.  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Matching was uncertain for: 5:30 PM Deterministic grounding was uncertain for claims: No verifiable answer was returned.
- **source_009** — Question: What value completes this rule in Annual leave: Leave accrues monthly at [value] per month.  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Deterministic grounding was uncertain for claims: No verifiable answer was returned.
- **source_010** — Question: What value completes this rule in Booking: Bookings made less than [value] before departure need approval from a department head.  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Deterministic grounding was uncertain for claims: No verifiable answer was returned.
- **source_011** — Question: What value completes this rule in Working hours: Standard office hours are 9:00 AM to 5:30 PM, Monday to Friday, with a [value] unpaid lunch break.  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Deterministic grounding was uncertain for claims: No verifiable answer was returned.
- **source_013** — Question: What value completes this rule in Flights: Economy class is standard for all flights under [value].  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Deterministic grounding was uncertain for claims: No verifiable answer was returned.
- **source_014** — Question: What value completes this rule in Working hours: Core hours, when all staff must be reachable, are [value] to 4:00 PM.  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Matching was uncertain for: 10:00 AM Deterministic grounding was uncertain for claims: No verifiable answer was returned.
- **source_015** — Question: What value completes this rule in Sick leave: Absences longer than 3 consecutive days require a certificate from a registered doctor, submitted to the HR Service Desk within [value] of returning.  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Deterministic grounding was uncertain for claims: No verifiable answer was returned.
- **source_016** — Question: What value completes this rule in Flights: Business class may be approved for flights over [value], and only with Director approval.  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Deterministic grounding was uncertain for claims: No verifiable answer was returned.
- **source_017** — Question: What value completes this rule in Working hours: Core hours, when all staff must be reachable, are 10:00 AM to [value].  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Matching was uncertain for: 4:00 PM Deterministic grounding was uncertain for claims: No verifiable answer was returned.
- **source_018** — Question: What value completes this rule in Parental leave: Mothers receive [value] of paid maternity leave.  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Deterministic grounding was uncertain for claims: No verifiable answer was returned.
- **source_020** — Question: What value completes this rule in Gifts and hospitality: Employees must not accept gifts worth more than [value] from suppliers or customers.  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Deterministic grounding was uncertain for claims: No verifiable answer was returned.
- **source_021** — Question: What value completes this rule in Parental leave: Fathers and partners receive [value] of paid paternity leave, which must be taken within 3 months of the birth.  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims. Deterministic grounding was uncertain for claims: No verifiable answer was returned.

## Known limitations
- Small local models may miss nuance or produce inconsistent answers.
- CPU-only execution can limit throughput and increase runtime.
- The judge shares the configured model with the agent, so its verdicts are not independent.
- The evaluation set contains 21 kept cases; rates from a small set can be unstable.

## Honest summary
Run status: completed. Observed pass rate: 14.3% across 21 judged cases. Remaining failures and evaluation limitations should inform any deployment decision.