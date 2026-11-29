# ForgeAI

ForgeAI is a local-first document assistant factory. Given a natural-language brief and a folder of PDF, text, Markdown, or CSV sources, it derives requirements, checks whether requested topics are supported by the supplied evidence, generates an agent definition, creates evaluation cases, judges answers, and applies bounded prompt optimizations.

The system is designed to make agent construction auditable rather than to present a prompt as a black box. Each run can produce requirements, generated and filtered evaluations, provenance, baseline and iteration results, a scorecard, a Markdown report, events, resource usage, and the saved agent definition under `runs/<run-name>/`.

> ForgeAI is a GenAI engineering assignment implementation and local research/development tool. It is not claimed to be production-ready.

## Demo Video

[Watch the OceanAI ForgeAI demonstration](https://github.com/serimayanglambam-design/forge.ai/releases/tag/v1.0.0)

The video is linked to the repository's `v1.0.0` release. The local files and saved run artifacts remain the authoritative evidence for the software and demonstration details described below.

## Problem statement

Building a document-grounded assistant often mixes retrieval, prompting, evaluation, and optimization in ways that are difficult to reproduce or inspect. Model answers can be unsupported, wrong citations can look convincing, and simple prompt changes can regress existing behavior.

ForgeAI addresses these problems with a staged, artifact-producing pipeline:

- Infer answer scope and refusal scope from a brief.
- Detect brief/document mismatches before agent generation.
- Generate evidence-backed evaluation cases from source passages.
- Apply deterministic correctness, citation, retrieval, refusal, number, and grounding checks before optional LLM judgment.
- Compare candidate agent definitions against the baseline.
- Keep or revert prompt changes according to measured results.
- Record resource limits and stage outcomes for transparent early stopping.

The implementation supports unseen briefs and document folders; it is not hardcoded to a particular organization or domain.

## Key capabilities

- Domain-neutral document intake for PDF, TXT, MD, and CSV sources.
- Hybrid/BM25/embedding retrieval configuration.
- Pydantic v2 schemas and validated JSON-only LLM outputs.
- Prompt-file-based structured LLM calls with retries.
- Deterministic groundability classification for requested topics.
- Deterministic evaluation generation and QA filtering.
- Evidence provenance and source/citation diagnostics.
- Optional structured citation and evidence-selection response modes.
- Baseline and multi-iteration critic/optimizer loop.
- Candidate patch rejection and rollback.
- Per-run request, runtime, token, and timeout budgets.
- Optional CLI human approval checkpoint.
- CLI chat and React Agent Playground.
- FastAPI artifact browsing and optional local factory execution.
- JSON, Markdown, event, status, and resource-usage artifacts.

## System architecture

```mermaid
flowchart LR
    U["User brief + source documents"] --> CLI["Typer CLI"]
    U --> UI["React Agent Builder"]
    UI --> API["FastAPI"]
    API --> CLI

    CLI --> Intake["Intake and requirements"]
    Intake --> Ground["Deterministic and LLM-assisted<br/>groundability check"]
    Ground --> Generator["Agent definition generator"]
    Generator --> EvalGen["Evaluation generation"]
    EvalGen --> EvalQA["Evaluation QA and provenance"]
    EvalQA --> Gate{"Suite ready?"}
    Gate -->|No| Report["Incomplete run report"]
    Gate -->|Yes| Approval["Optional CLI human approval"]
    Approval --> Judge["Deterministic judge"]
    Judge --> Critic["Critic and failure classification"]
    Critic --> Patch["Prompt patch generation"]
    Patch --> Candidate["Candidate agent"]
    Candidate --> Judge
    Judge -->|Improved| Keep["Keep candidate"]
    Judge -->|Regressed or invalid| Rollback["Revert candidate"]
    Keep --> Iter["Iteration check"]
    Rollback --> Iter
    Iter -->|Budget or iteration limit| Final["Save agent, scorecard, report"]

    Ollama["Ollama local model"] --> CLI
    Ollama --> API
    Retrieval["BM25 / hybrid / embeddings"] --> Runner["Saved agent runner"]
    Docs["PDF, TXT, MD, CSV loader"] --> Retrieval
    Final --> Runs["runs/<run-name>/"]
    Runs --> UI
```

## Complete agent factory workflow

1. **Document loading**
   - Loads supported documents and creates chunks.
   - PDF, text, Markdown, and CSV content is available to retrieval and evaluation stages.

2. **Intake**
   - Converts the brief into Pydantic-validated requirements.
   - Interactive clarification is available only in the CLI.
   - Explicit requester restrictions are reconciliated with must-answer topics.
   - If clarification or requirements generation fails, the pipeline records a fallback or error state and continues only with the available safe definition.

3. **Groundability**
   - Retrieves and samples document passages for each answer topic.
   - Uses document inventory, retrieved passages, and distributed samples.
   - Reconciles supported, unsupported, and uncertain topics.
   - Unsupported topics are added to refusal or unsupported scope rather than silently answered.

4. **Agent generation**
   - Generates a system prompt, retrieval configuration, tools, tool justification, and output contract.
   - Tool attachment is guarded by requirements and document facts.
   - The baseline definition is saved as `agent_v1.json`.

5. **Evaluation generation**
   - Derives answerable, ambiguous, multi-document, and out-of-scope candidates from attributable source evidence.
   - Saves raw candidates and provenance for inspection.

6. **Evaluation QA**
   - Filters duplicates, unsupported facts, irrelevant questions, invalid scope, and incomplete category coverage.
   - Requires the configured minimum retained cases and required category coverage before optimization can start.
   - Saved QA reasons make dropped cases auditable.

7. **Human approval checkpoint**
   - With `--human-checkpoint`, the CLI prints requirements, unsupported topics, tools, evaluation counts, QA warnings, and the baseline agent location.
   - The terminal accepts `y`/`yes` or `n`/`no`.
   - Waiting time counts against the runtime budget.
   - Rejection stops optimization and records `stopped_by_human`.

8. **Baseline judging**
   - Runs the baseline agent over the retained evaluation cases.
   - Applies deterministic correctness and grounding checks.
   - LLM grounding is optional and is selected explicitly.

9. **Critic and patch generation**
   - Classifies failures into retrieval misses, incorrect refusals, invalid evidence IDs, unsupported claims, missing citations, grounding failures, missing expected facts, and prompt defects.
   - Generates a bounded prompt patch against validated requirements.

10. **Candidate evaluation**
    - Builds the candidate definition in a temporary directory.
    - Evaluates the candidate using the same deterministic suite and optional quality mode.

11. **Keep or rollback**
    - A candidate is kept only when it improves or sufficiently advances the optimization score without introducing an unacceptable regression.
    - Reverted and kept changes are both saved in iteration records.
    - No candidate can silently replace requirements or add unsupported scope.

12. **Finalization**
    - Saves `agent.json`, final results, evaluation scores, scorecard, report, run status, resource usage, and stage events.
    - Budget exhaustion or incomplete suites are recorded as early stopping rather than represented as successful execution.

## Technology stack

| Area | Technologies |
| --- | --- |
| Core | Python 3.11+, Pydantic v2, Typer |
| Local inference | Ollama, configurable chat and embedding models |
| Retrieval | BM25, FAISS, hybrid retrieval |
| Documents | pypdf, pandas |
| API | FastAPI, Uvicorn, python-multipart |
| Frontend | React 19, Vite 7, React Router, Recharts, Lucide |
| Testing | pytest, API/httpx-style test clients, mocked LLM components |

All LLM calls use the centralized `forgeai/llm.py::call_json(...)` interface. Responses are validated against Pydantic schemas and retried with validation errors appended to the retry prompt.

## Repository structure

```text
api/                FastAPI application, run/job, chat, artifact, and security services
data/               HR, maritime procurement, and sample demonstration documents
forgeai/
  cli.py            Typer CLI
  pipeline.py       End-to-end factory orchestration
  intake.py         Requirements intake and interactive clarification
  groundability.py  Document support checks
  generator.py      Agent definition generation
  evalgen.py        Evidence-derived evaluation generation
  evalqa.py         Evaluation quality filtering
  judge.py          Deterministic and optional LLM judge
  optimizer.py      Critic, patch, candidate, and rollback loop
  runner.py         Agent answering and evidence-selection mode
  llm.py            Ollama calls, Pydantic validation, retries, budgets
  report.py         Markdown and JSON report generation
  prompts/          Prompt templates used by the implementation
frontend/           React workspace and Agent Playground
runs/               Saved demonstration and factory artifacts
scripts/            Evaluation-generation and optimization helpers
tests/              Unit, integration, API, judge, optimizer, and regression tests
```

## Windows installation

Install Python 3.11 or newer and [Ollama](https://ollama.com/) before setup.

```powershell
git clone <your-repository-url>
cd forge.ai

py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-api.txt

cd frontend
npm install
cd ..
```

If PowerShell blocks virtual environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## Ollama model setup

The defaults come from `forgeai/config.py`:

- Chat model: `qwen2.5:3b`
- Embedding model: `nomic-embed-text`

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
ollama serve
```

Override models with environment variables in PowerShell:

```powershell
$env:FORGE_MODEL="qwen2.5:3b"
$env:FORGE_EMBED="nomic-embed-text"
```

Local model inference can be slow, especially on CPU-only systems. Factory runs and live chat require a running Ollama service.

## CLI usage

Run a factory pipeline:

```powershell
python -m forgeai run `
  --brief "Answer employee questions using the supplied HR policies." `
  --docs "data/hr_policy" `
  --out "runs/my_hr_demo" `
  --non-interactive `
  --min-cases 20 `
  --max-iters 3
```

Enable deterministic judge-only optimization:

```powershell
python -m forgeai run `
  --brief "Answer employee questions using the supplied HR policies." `
  --docs "data/hr_policy" `
  --out "runs/my_hr_demo" `
  --no-judge-llm `
  --max-iters 3
```

Enable interactive intake:

```powershell
python -m forgeai run --brief "..." --docs "data/hr_policy" --out "runs/interactive_demo" --interactive
```

Enable the CLI-only human approval checkpoint:

```powershell
python -m forgeai run --brief "..." --docs "data/hr_policy" --out "runs/approved_demo" --human-checkpoint
```

Chat with a saved agent:

```powershell
python -m forgeai chat --run "runs/my_hr_demo" --docs "data/hr_policy"
```

Run the fixed deterministic judge self-test:

```powershell
python -m forgeai judge-selftest --deterministic
```

Use resource budgets where needed:

```powershell
python -m forgeai run `
  --brief "..." `
  --docs "data/hr_policy" `
  --out "runs/bounded_demo" `
  --max-llm-calls 100 `
  --max-runtime-minutes 30 `
  --max-tokens 150000 `
  --request-timeout 120
```

## React and FastAPI startup

Start the API with execution disabled for artifact-only read access:

```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Start the API with local factory execution enabled:

```powershell
$env:FORGE_API_ENABLE_EXECUTION="1"
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Set this environment variable back to `0` or close the shell when finished if execution should be disabled.

Start the React/Vite frontend in a second terminal:

```powershell
cd frontend
npm run dev
```

Open the URL printed by Vite, normally `http://localhost:5173`.

Interactive intake and human approval are CLI-only. The API rejects run options that request these terminal interactions. API execution can also detect recent external CLI activity as a concurrency guard, but this detection is best-effort and should not be treated as a complete process or lock manager.

## Evidence-selection mode configuration

Two output controls are available:

```powershell
$env:FORGE_STRUCTURED_CITATIONS="1"
$env:FORGE_EVIDENCE_SELECTION="1"
```

- `FORGE_STRUCTURED_CITATIONS` enables structured evidence references from agent responses.
- `FORGE_EVIDENCE_SELECTION` selects verified statements by bare evidence IDs before the frontend or CLI renders the answer.
- The builder UI exposes a structured-citations checkbox and sends `structured_citations` to the API.
- A saved `AgentDefinition` can also set `output_contract.structured_citations` or `output_contract.evidence_selection`.

Evidence selection asks for only source statement IDs and validates answer/refusal decisions, unknown IDs, incomplete selection, irrelevant statements, and word limits. The application renders source passages and filenames from verified selection results.

## Completed OceanAI demonstrations

The results in this section are taken from completed artifacts in `runs/hr_policy_v6/` and `runs/ship_spares/`. They are demonstration observations, not deployment accuracy estimates.

### HR policy demonstration: `runs/hr_policy_v6/`

This run uses `data/hr_policy/` and an HR assistant brief covering code of conduct, leave policies, and travel expense reimbursement.

- **Generated candidates:** 23
- **Retained evaluation cases:** 21
- **Kept category distribution:** 15 answerable, 3 ambiguous, 1 multi-document, 2 out-of-scope
- **Dropped candidates:** 2 duplicates
- **Target readiness:** Met; all required categories were covered
- **Judge mode:** Deterministic
- **Baseline score:** 3/21 = **14.3%**
- **Final score:** 3/21 = **14.3%**
- **Optimization decision:** One candidate prompt patch was evaluated at 2/21 = 9.5%. It introduced 16 prompt defects/failures and was reverted.
- **Retained baseline score:** **14.3%**
- **Failure summary:** 3 incorrect refusals and 15 prompt defects; the remaining baseline failures include wrong refusals, missing citations, missing facts, and groundedness uncertainty.
- **Runtime:** 2304.531 seconds (38 minutes 24.531 seconds)
- **LLM usage:** 89 requests, all 89 successful, 0 retries
- **Token accounting:** 85,765 measured + 11 estimated tokens
- **Configured limits:** 400 LLM calls, 5400 seconds, 500,000 tokens, 120-second request timeout
- **Budget outcome:** Not exhausted
- **Evaluation completion:** 21 suite cases; 63 completed case evaluations across baseline/final runs; 0 incomplete
- **Human approval:** Not requested

HR v6 demonstrates that out-of-scope scope validation was corrected enough to retain 2 genuinely out-of-scope cases, while the local model still performed poorly on the 21-case suite. The optimization candidate did not improve accuracy: it scored 9.5%, so rollback retained the 14.3% baseline.

### Maritime procurement demonstration: `runs/ship_spares/`

This run uses `data/ship_spares/catalogue.csv`, `data/ship_spares/marineparts_terms.txt`, and `data/ship_spares/oceantech_nordic_terms.txt`.

- **Generated candidates:** 60
- **Retained evaluation cases:** 26
- **Target readiness:** Met
- **Judge mode:** Saved artifact's historical pass-rate scorecard
- **Baseline score:** 4/26 = **15.4%**
- **Final score:** 4/26 = **15.4%**
- **Optimization decisions:**
  - Iteration 1: unchanged at 4/26 = 15.4%; candidate reverted
  - Iteration 2: fell to 1/26 = 3.8%; candidate reverted
  - Iteration 3: recovered to 3/26 = 11.5%; candidate reverted
- **Final retained agent:** Baseline, with no candidate patch kept
- **Failure summary:** The saved report records 13 hallucination failures and 9 prompt defects at baseline.
- **Runtime:** Approximately 6,657 seconds (about 1 hour 50 minutes 57 seconds), based on event timestamps and stage durations
- **Stage timing:** Document/evaluation stages plus an approximately 5900-second optimization stage
- **LLM and token usage:** Not recorded in a `resource_usage.json` or `run_status.json` file in this historical run artifact
- **Budget outcome:** Not recorded in a structured resource file
- **Human approval:** Not requested

The maritime run also demonstrates exact CSV and calculator tool attachment, but the scorecard shows no retained optimization improvement. Its 15.4% result is a historical demonstration result, not evidence of reliable procurement-agent accuracy.

### Historical demonstrations

Older artifacts such as `runs/hr_policy/`, `runs/hr_policy_v4/`, and `runs/hr_policy_v5/` are retained for comparison and debugging. They must not be represented as the final HR v6 or maritime result.

In particular:

- `runs/hr_policy/` is an older 21-case artifact that recorded 61.9% final pass rate.
- `runs/hr_policy_v4/` recorded 20 kept cases with a 5.0% baseline/final deterministic and LLM-grounded quality score.
- `runs/hr_policy_v5/` was an incomplete readiness artifact: 27 candidates, 20 retained, with 0 out-of-scope cases and the category-readiness guard stopping evaluation.

## Evaluation generation and QA

Evaluation candidates are generated with document evidence:

- Answerable cases pair a question with source facts.
- Ambiguous cases preserve conflicting or conditional values.
- Multi-document cases require evidence across multiple sources.
- Out-of-scope cases test refusal behavior.

QA verifies source provenance and drops duplicate, unsupported, irrelevant, or under-covered cases. The pipeline reports:

- Candidates generated
- Cases retained
- Dropped cases and reasons
- Kept category counts
- Required-category coverage
- Minimum-case target status

Final demonstration scores must be based on a clearly identified run artifact and the exact suite, judge mode, model, and resource settings used.

## Groundability guard

Groundability is checked before the baseline agent is generated:

- Retrieved and distributed passages are inspected.
- Topics with supported evidence are marked supported.
- Missing or weakly supported topics are marked unsupported.
- Ambiguous or unverifiable support is marked uncertain where the check can identify it.
- Explicit requester restrictions are reconciled against must-answer and must-refuse requirements.
- The groundability stage can remove conflicts and prevent unsupported must-answer topics from reaching the agent unchanged.

This guard reduces unsupported scope, but it does not make all later model answers correct.

## Judge bias defenses

The judge does not depend on answer length or style alone:

- Deterministic fact, number, citation, refusal, retrieval, and source checks run first.
- LLM groundability is used only for uncertain claims or as explicitly enabled.
- The synthetic deterministic judge self-test checks short/long answer pairs to detect length-sensitive judgments.
- The self-test also reports false positives, false negatives, and per-case agreement.
- Refusals are checked against the evaluation case; an answer to an out-of-scope case cannot pass merely because it sounds complete.
- Evidence selection mode validates bare statement IDs and rejects unrelated or incomplete evidence.
- Final and baseline runs expose quality mode and grounding coverage separately from pass rate.

The current judge can share the configured model with the agent, and a local model acting as both agent and judge is not independent.

## Critic, optimization, and rollback

The optimizer:

- Runs a baseline and at least one candidate evaluation.
- Counts failures by classified category.
- Generates prompt patches for actual failure classes.
- Rejects patches that conflict with validated requirements.
- Keeps iteration definitions, answers, judgments, and change logs.
- Reverts candidates with lower score or candidate failures that recreate/reproduce unacceptable regressions.
- Records reverted patches separately from adopted patches.
- Stops on iteration limits, budget exhaustion, evaluation errors, or incomplete suites.

## Resource budgets

CLI flags:

| Flag | Purpose |
| --- | --- |
| `--max-llm-calls` | Maximum Ollama requests |
| `--max-runtime-minutes` | Maximum elapsed run time |
| `--max-tokens` | Maximum measured/estimated tokens |
| `--request-timeout` | Per-request transport timeout |

Environment equivalents:

```powershell
$env:FORGE_MAX_LLM_CALLS="100"
$env:FORGE_MAX_RUNTIME_MINUTES="30"
$env:FORGE_MAX_TOKENS="150000"
$env:FORGE_REQUEST_TIMEOUT="120"
```

The API can also configure runtime seconds, request count, token count, and timeout in the Agent Builder.

`resource_usage.json` separates measured and estimated token accounting and records successful, failed, retried, completed, and incomplete evaluations.

## Human approval checkpoint

Use `--human-checkpoint` for the CLI approval checkpoint. It appears after requirements, groundability, agent generation, and evaluation QA, and before baseline/optimization judging.

The API/React builder does not support interactive intake or human approval; those controls are intentionally CLI-only. A rejection is a terminal run state, not a silent acceptance.

## Agent Playground

The React workspace includes:

- Overview and pipeline monitoring
- Agent Builder
- Evaluation and optimization views
- Run history and report downloads
- Agent Playground chat
- Retrieved evidence and non-cited retrieved passages
- Tool call arguments/results
- Citation diagnostics and validation issues

The Playground sends each question independently and can inspect the saved agent definition and response evidence.

## Testing

The default offline-style test command is:

```powershell
pytest -m "not ollama"
```

Run all tests if local Ollama is configured and the live Ollama test marker is intentionally enabled:

```powershell
pytest
```

Frontend validation:

```powershell
cd frontend
npm run lint
npm run build
```

Judge self-test:

```powershell
python -m forgeai judge-selftest --deterministic
```

### Latest verified software regression result

At the latest verified offline regression snapshot:

- **269 passed**
- **1 skipped**
- **2 deselected**

The deterministic judge self-test was **22/22**.

These are software verification results. They verify test-suite behavior and deterministic judge agreement against fixed synthetic cases; they are not agent accuracy, live-model performance, or deployment reliability claims.

Do not run live component or Ollama tests unless a local model service and the intended test scope are available.

## Honest limitations

- Local CPU inference can be slow and model quality varies.
- CPU-only Ollama inference may add substantial latency to intake, evaluation, optimization, and chat responses.
- Response latency is highly dependent on model size, Ollama load, available memory, and CPU throughput.
- Agent reliability remains limited: saved demonstrations include wrong refusals, missing facts, unsupported claims, and missed citations.
- Ollama availability and model loading are external runtime dependencies.
- Small local models can miss nuance, omit facts, or refuse valid questions.
- The LLM judge is not independent when the agent and judge use the same model.
- Deterministic judging may miss unsupported prose that has no numeric or fact-pattern signal.
- Evaluation quality depends on document coverage and evidence extraction.
- Small suites and generated out-of-scope cases are not reliable deployment benchmarks.
- External CLI/process detection is best-effort.
- Interactive intake and human approval require a terminal and are unavailable through the web API.
- A successful regression suite does not demonstrate live agent accuracy.
- Evidence retrieval and source parsing can fail for complex layouts or documents.
- Historical scorecards reflect the model and configuration used for each saved run.

## Reproducibility instructions

1. Create and activate the Python virtual environment.
2. Install Ollama and pull the configured chat and embedding models.
3. Run the full offline test suite before live demonstrations.
4. Record the exact model names and resource limits in the run command or environment.
5. Use a fixed, version-controlled document folder.
6. Run the factory with `--no-judge-llm` for the deterministic judging mode or `--judge-llm` for optional LLM grounding.
7. Use `--human-checkpoint` only when terminal approval is intended.
8. Preserve the resulting `runs/<run-name>/` folder.
9. Report the exact artifacts: `evaluation_scores.json`, `scorecard.json`, `report.md`, `resource_usage.json`, `run_status.json`, and `events.jsonl`.
10. Distinguish software test results from live agent evaluation results.

Example bounded reproduction:

```powershell
$env:FORGE_MODEL="qwen2.5:3b"
$env:FORGE_EMBED="nomic-embed-text"

python -m forgeai run `
  --brief "Answer employee questions using the supplied HR policies." `
  --docs "data/hr_policy" `
  --out "runs/repro_hr" `
  --non-interactive `
  --no-judge-llm `
  --min-cases 20 `
  --max-iters 3 `
  --max-llm-calls 100 `
  --max-runtime-minutes 30 `
  --max-tokens 150000 `
  --request-timeout 120
```

### Reproduce the completed HR demonstration

```powershell
$env:FORGE_MODEL="qwen2.5:3b"
$env:FORGE_EMBED="nomic-embed-text"

python -m forgeai run `
  --brief "I need an HR policy assistant that helps employees understand company leave policies, code of conduct, and travel expense reimbursement using the provided documents." `
  --docs "data/hr_policy" `
  --out "runs/hr_policy_v6_repro" `
  --non-interactive `
  --no-judge-llm `
  --min-cases 20 `
  --max-iters 1 `
  --max-llm-calls 400 `
  --max-runtime-minutes 90 `
  --max-tokens 500000 `
  --request-timeout 120
```

This command provides a bounded reproduction shape for the HR v6 family. Live model output may vary by installed model, Ollama version, hardware, and runtime conditions.

### Reproduce the completed maritime procurement demonstration

```powershell
$env:FORGE_MODEL="qwen2.5:3b"
$env:FORGE_EMBED="nomic-embed-text"

python -m forgeai run `
  --brief "I need an assistant that helps the procurement officer find ship spares, compare suppliers on price and lead time, and explain supplier terms." `
  --docs "data/ship_spares" `
  --out "runs/ship_spares_repro" `
  --non-interactive `
  --no-judge-llm `
  --min-cases 20 `
  --max-iters 3 `
  --max-llm-calls 400 `
  --max-runtime-minutes 120 `
  --max-tokens 500000 `
  --request-timeout 120
```

Use the reproduction commands for demonstration, debugging, or comparison, not as a claim that the final score will match the saved artifacts. Preserve the resulting run directory and record model, hardware, judge mode, resource limits, and runtime with it.
