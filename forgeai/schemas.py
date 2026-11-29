from pydantic import BaseModel, Field
from typing import Literal, Optional

class Requirements(BaseModel):
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str]
    must_refuse_topics: list[str]
    unsupported_topics: list[str] = []
    groundability_notes: str = ""

class RetrievalConfig(BaseModel):
    method: Literal["bm25", "embedding", "hybrid"] = "hybrid"
    chunk_size: int = 500
    chunk_overlap: int = 80
    top_k: int = 4

class OutputContract(BaseModel):
    require_citations: bool = True
    refusal_phrase: str = "I can't answer that from the provided documents."
    max_words: int = 150
    structured_citations: bool = False
    evidence_selection: bool = False

class AgentDefinition(BaseModel):
    name: str
    system_prompt: str
    retrieval: RetrievalConfig
    tools: list[str]
    tool_justification: dict[str, str]
    output_contract: OutputContract
    version: int = 1

class FactEvidence(BaseModel):
    fact_index: int
    doc_id: str
    passage_id: str
    quote: str


class EvalCase(BaseModel):
    id: str
    category: Literal["answerable", "out_of_scope", "edge_ambiguous", "edge_multidoc"]
    question: str
    expected_sources: list[str] = []
    expected_key_facts: list[str] = []
    should_refuse: bool = False
    evidence: list[FactEvidence] = Field(default_factory=list)
    generation_template: str | None = None

class DroppedCase(BaseModel):
    case_id: str
    reason: str
    detail: str

class EvalQAReport(BaseModel):
    generated: int
    kept: int
    dropped: list[DroppedCase]
    kept_by_category: dict[str, int]
    dropped_by_reason: dict[str, int]
    rounds_used: int = 0
    target_met: bool | None = None
    minimum_cases: int | None = None
    required_categories: list[str] = Field(default_factory=list)
    unreviewed_case_ids: list[str] = Field(default_factory=list)
    infeasible_categories: dict[str, str] = Field(default_factory=dict)
    candidates: list[EvalCase] = Field(default_factory=list)
    candidate_provenance: dict[str, list[str]] = Field(default_factory=dict)
    prompt_files: list[str] = Field(default_factory=list)

class GenItem(BaseModel):
    question: str
    expected_key_facts: list[str]

class GenItems(BaseModel):
    items: list[GenItem]

class OOSItem(BaseModel):
    question: str
    kind: Literal["near_miss", "off_topic"]

class OOSItems(BaseModel):
    items: list[OOSItem]

class CaseResult(BaseModel):
    case_id: str
    answer: str
    retrieved_sources: list[str]
    grounded: bool
    correct: bool
    refusal_ok: bool
    failure_category: Optional[Literal[
        "retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"
    ]] = None

class Change(BaseModel):
    iteration: int
    field_changed: str
    old_value: str
    new_value: str
    reason: str
    failures_addressed: list[str]
    score_before: float
    score_after: Optional[float] = None

class GroundedVerdict(BaseModel):
    verdict: Literal["supported", "unsupported"]
    unsupported_claim: str = ""

class JudgedCase(BaseModel):
    case_id: str
    category: str
    question: str
    answer: str
    refused: bool
    retrieved_sources: list[str]
    cited_sources: list[str]
    facts_found: list[str]
    facts_missing: list[str]
    retrieval_ok: bool
    citation_ok: bool
    refusal_ok: bool
    numbers_grounded: bool
    llm_grounded: bool | None
    grounded: bool
    correct: bool
    passed: bool
    disagreement: bool
    failure_category: Literal[
        "retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"
    ] | None
    failure_reasons: list[str] = Field(default_factory=list)
    grounding_method: Literal["deterministic", "llm", "skipped", "execution_error"] | None = None
    execution_error: str | None = None
    notes: str
    citation_diagnostics: dict[str, object] | None = None

class PromptPatch(BaseModel):
    addition: str
    reason: str

class IterationRecord(BaseModel):
    iteration: int
    score_before: float
    score_after: float
    total_cases: int
    change: Change | None
    reverted: bool
    failures_before: dict[str, int]
    failures_after: dict[str, int]
    failed_case_ids_before: list[str]
    newly_broken_case_ids: list[str]
    newly_fixed_case_ids: list[str]

class Questions(BaseModel):
    questions: list[str]

class TopicCheck(BaseModel):
    supported: bool
    evidence: str = ""
    reason: str = ""

class GeneratedAgent(BaseModel):
    system_prompt: str
    tools: list[str]
    tool_justification: dict[str, str]