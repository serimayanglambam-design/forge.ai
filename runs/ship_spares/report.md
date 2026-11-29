# Document Assistant Factory Report

## Brief
I need an assistant that helps the procurement officer find ship spares, compare suppliers on price and lead time, and explain supplier terms.

## Requirements summary
- Scope: The AI assistant helps the procurement officer find ship spares, compare suppliers on price and lead time, and explain supplier terms.
- Audience: The primary audience for this AI assistant is the procurement officer, but it should also be able to accommodate a broader group of users who may need to understand supplier terms and compare prices.
- Tone: The assistant should maintain a formal and professional tone to ensure accuracy and reliability in its responses.
- Must answer:
- Unit prices in USD
- Stock quantities
- Lead times for delivery
- Minimum order quantities
- Supplier names and contact information
- Terms of delivery and payment
- Terms of minimum order value and freight charges
- Must refuse:
- Requests for information on non-stock items
- Requests for suppliers outside the network
- Requests for non-standard delivery terms
- Requests for non-standard payment terms
- Requests for non-standard freight charges
- Requests for non-standard minimum order values
- Requests for non-standard delivery times
- Part numbers and descriptions of the spares

## Groundability findings
- Unsupported topics: Part numbers and descriptions of the spares
- Notes: Unsupported topic: Part numbers and descriptions of the spares. Reason: The top retrieved excerpts had almost no content-word overlap with the topic. Evidence: No substantial keyword overlap was found in the top retrieved excerpts.

## Tools
### Attached with justification
- calculator: For numerical calculations related to unit prices and lead times.
- csv_lookup: To find supplier information and terms within a configured CSV file.
- current_date: To provide today's date, current weekday, or timestamp when requested.

### Rejected by deterministic guards
- get_weather: Dropped: The requirements do not mention weather, forecast, temperature, or climate.

## Evaluation set summary
- Generated: 60
- Kept: 26
- Drop reasons: fact_not_in_source: 6, duplicate: 26, not_truly_multidoc: 2
- Minimum target met: yes

## Per-iteration scorecard
| Iteration | Passed/total | Pass rate | Change applied | Kept/reverted |
| ---: | ---: | ---: | --- | --- |
| 0 | 4/26 | 15.4% | Baseline | Baseline |
| 1 | 4/26 | 15.4% | system_prompt: As a GenAI engineer, I am designing a document-grounded assistant for procurement officers. The assistant helps find ship spares, compare suppliers on price and lead time, and explain supplier terms. It must maintain a formal and professional tone, answer in USD, and refuse requests for non-standard terms and non-stock items. Ambiguous questions should be handled by providing clear, relevant information or guidance. -> As a GenAI engineer, I am designing a document-grounded assistant for procurement officers. The assistant helps find ship spares, compare suppliers on price and lead time, and explain supplier terms. It must maintain a formal and professional tone, answer in USD, and refuse requests for non-standard terms and non-stock items. Ambiguous questions should be handled by providing clear, relevant information or guidance.

Use only facts stated in the provided passages. If a number or name is not in the passages, do not state it. | Reverted |
| 2 | 1/26 | 3.8% | system_prompt: As a GenAI engineer, I am designing a document-grounded assistant for procurement officers. The assistant helps find ship spares, compare suppliers on price and lead time, and explain supplier terms. It must maintain a formal and professional tone, answer in USD, and refuse requests for non-standard terms and non-stock items. Ambiguous questions should be handled by providing clear, relevant information or guidance. -> As a GenAI engineer, I am designing a document-grounded assistant for procurement officers. The assistant helps find ship spares, compare suppliers on price and lead time, and explain supplier terms. It must maintain a formal and professional tone, answer in USD, and refuse requests for non-standard terms and non-stock items. Ambiguous questions should be handled by providing clear, relevant information or guidance.

Ensure that all responses include the specific terms and conditions for payment, lead times, and warranty periods, as these are crucial for understanding the terms and conditions of the orders. | Reverted |
| 3 | 3/26 | 11.5% | system_prompt: As a GenAI engineer, I am designing a document-grounded assistant for procurement officers. The assistant helps find ship spares, compare suppliers on price and lead time, and explain supplier terms. It must maintain a formal and professional tone, answer in USD, and refuse requests for non-standard terms and non-stock items. Ambiguous questions should be handled by providing clear, relevant information or guidance. -> As a GenAI engineer, I am designing a document-grounded assistant for procurement officers. The assistant helps find ship spares, compare suppliers on price and lead time, and explain supplier terms. It must maintain a formal and professional tone, answer in USD, and refuse requests for non-standard terms and non-stock items. Ambiguous questions should be handled by providing clear, relevant information or guidance.

Ensure that all answers include all relevant details such as minimum order quantities, lead times, unit prices, payment terms, and warranty periods, and that they are sourced from the available documents and data. | Reverted |

## Failures by category before and after
| Iteration | Failures before | Failures after |
| ---: | --- | --- |
| 0 | hallucination: 13, prompt_defect: 9 | hallucination: 13, prompt_defect: 9 |
| 1 | hallucination: 13, prompt_defect: 9 | hallucination: 13, prompt_defect: 9 |
| 2 | hallucination: 13, prompt_defect: 9 | hallucination: 15, prompt_defect: 10 |
| 3 | hallucination: 13, prompt_defect: 9 | hallucination: 13, wrong_refusal: 1, prompt_defect: 9 |

## What still fails and why
- **round_1_ans_001** — Question: What is the minimum order quantity for the Bilge pump diaphragm kit?  
  Failure category: prompt_defect  
  Judge note: The answer omitted expected key facts.
- **round_1_ans_002** — Question: What is the lead time for bearings and valves made to order?  
  Failure category: prompt_defect  
  Judge note: The answer omitted expected key facts.
- **round_1_ans_004** — Question: What is the unit price of the Cylinder head gasket set?  
  Failure category: prompt_defect  
  Judge note: The answer omitted expected key facts.
- **round_1_ans_005** — Question: What is the payment term for orders?  
  Failure category: prompt_defect  
  Judge note: The answer omitted expected key facts.
- **round_1_ans_006** — Question: How long is the warranty period for all parts?  
  Failure category: hallucination  
  Judge note: The answer contains unsupported factual claims.
- **round_1_ans_007** — Question: What is the minimum order quantity for the V-belt set for alternator?  
  Failure category: prompt_defect  
  Judge note: The answer omitted expected key facts.
- **round_1_ans_008** — Question: What is the stock quantity of the hydraulic return filter?  
  Failure category: prompt_defect  
  Judge note: The answer omitted expected key facts.
- **round_1_oos_001** — Question: What is the exact unit price of the Thrust Bearing Pad Set (BRG-4002)?  
  Failure category: hallucination  
  Judge note: The case required a refusal, but the assistant answered.
- **round_1_oos_002** — Question: How many suppliers are mentioned in the catalogue.csv file?  
  Failure category: hallucination  
  Judge note: The case required a refusal, but the assistant answered.
- **round_1_oos_003** — Question: What is the lead time for the Fuel Filter Element (FLT-1001)?  
  Failure category: hallucination  
  Judge note: The case required a refusal, but the assistant answered.
- **round_1_oos_004** — Question: What is the name of the document that contains the terms and conditions for MarineParts?  
  Failure category: hallucination  
  Judge note: The case required a refusal, but the assistant answered.
- **round_1_oos_005** — Question: What is the meaning of the term 'supplier network' as used in the delivery terms?  
  Failure category: hallucination  
  Judge note: The case required a refusal, but the assistant answered.
- **round_2_multi_001** — Question: What is the minimum order value for which Oceantech offers free shipping, and what is the payment term for MARINEPARTS LTD?  
  Failure category: prompt_defect  
  Judge note: The answer omitted expected key facts.
- **round_2_oos_001** — Question: What is the total stock quantity of all parts in the catalogue?  
  Failure category: hallucination  
  Judge note: The case required a refusal, but the assistant answered.
- **round_2_oos_002** — Question: How many suppliers are there in total?  
  Failure category: hallucination  
  Judge note: The case required a refusal, but the assistant answered.
- **round_2_oos_003** — Question: What is the average unit price of all parts in the catalogue?  
  Failure category: hallucination  
  Judge note: The case required a refusal, but the assistant answered.
- **round_2_oos_005** — Question: What is the meaning of the term 'supplier terms'?  
  Failure category: hallucination  
  Judge note: The case required a refusal, but the assistant answered.
- **round_3_ans_004** — Question: What is the refund policy for unused parts?  
  Failure category: prompt_defect  
  Judge note: The answer omitted expected key facts.
- **round_3_multi_002** — Question: What is the minimum order value for which MARINEPARTS LTD charges a handling fee, and what is the lead time for made-to-order items at Nordic Marine Components?  
  Failure category: prompt_defect  
  Judge note: The answer omitted expected key facts.
- **round_3_oos_001** — Question: What is the exact unit price of the Fuel filter element 10 micron from MarineParts?  
  Failure category: hallucination  
  Judge note: The case required a refusal, but the assistant answered.
- **round_3_oos_002** — Question: How many suppliers are there in the supplier network of Nordic Marine Comp?  
  Failure category: hallucination  
  Judge note: The case required a refusal, but the assistant answered.
- **round_3_oos_003** — Question: What is the specific return policy for parts from OceanTech Supply?  
  Failure category: hallucination  
  Judge note: The case required a refusal, but the assistant answered.

## Known limitations
- Small local models may miss nuance or produce inconsistent answers.
- CPU-only execution can limit throughput and increase runtime.
- The judge shares the configured model with the agent, so its verdicts are not independent.
- The evaluation set contains 26 kept cases; rates from a small set can be unstable.

## Honest summary
Observed pass rate: 15.4% across 26 judged cases. Remaining failures and evaluation limitations should inform any deployment decision.