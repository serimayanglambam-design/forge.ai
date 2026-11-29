# ForgeAI

ForgeAI is a local-first document assistant factory. Given a natural-language brief and a folder of PDF, text, Markdown, or CSV sources, it derives requirements, checks whether requested topics are supported by the supplied evidence, generates an agent definition, creates evaluation cases, judges answers, and applies bounded prompt optimizations.

The system is designed to make agent construction auditable rather than to present a prompt as a black box. Each run can produce requirements, generated and filtered evaluations, provenance, baseline and iteration results, a scorecard, a Markdown report, events, resource usage, and the saved agent definition under `runs/<run-name>/`.

> ForgeAI is a GenAI engineering assignment implementation and local research/development tool. It is not claimed to be production-ready.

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

## HR policy demonstration

The saved HR run folders include `data/hr_policy` source variants, requirements, evaluations, agent versions, reports, and scorecards.

One historical HR demonstration is preserved at `runs/hr_policy/`:

- Generated: 60 evaluation candidates
- Kept: 21 cases
- Historical final pass rate: 61.9% across 21 judged cases
- Historical result: the final iteration improved from 11/21 to 13/21 in that artifact

A later historical HR artifact, `runs/hr_policy_v4/`, recorded 20 kept cases and 5.0% baseline/final deterministic and LLM-grounded quality scores, with the final patch reverted. These artifacts demonstrate that optimization does not guarantee improvement and that small, changing evaluation suites need cautious interpretation.

The historical numbers above are demonstrations, not deployment accuracy guarantees and not evidence that the current implementation has passed a live agent benchmark.

## Maritime procurement demonstration

The maritime procurement example in `runs/ship_spares/` uses:

- `data/ship_spares/catalogue.csv`
- `data/ship_spares/marineparts_terms.txt`
- `data/ship_spares/oceantech_nordic_terms.txt`

The historical artifact records a procurement brief for ship-spare lookup, supplier comparison, price/lead-time information, and supplier terms. It generated 60 candidates and retained 26 cases. The saved scorecard shows a historical baseline/final pass rate of 15.4%, with later patches reverted or not improving the baseline.

It also demonstrates exact CSV lookup and calculator tool attachment, but historical tool use and judge outcomes should not be generalized beyond the saved run.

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

## Final demonstration results

> **To be updated after a final, clearly identified live demonstration.**

- Run name:
- Date:
- Brief and document folder:
- Chat model:
- Embedding model:
- Judge mode:
- Evidence-selection/structured-citation mode:
- Minimum evaluation cases:
- Maximum optimization iterations:
- Kept case count:
- Baseline score:
- Final score:
- Human approval:
- Resource usage:
- Saved run path:
- Notes and known failures:
