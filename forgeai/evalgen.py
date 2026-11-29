"""Generate evaluation questions from document chunks."""

import json
import logging
import random
from pathlib import Path

import forgeai.evalqa as evalqa
from forgeai.eval_evidence import build_candidates
from forgeai.loader import Doc, Chunk, chunk, chunk_all
from forgeai.llm import BudgetExceeded, call_json, current_budget
from forgeai.retrieval import Retriever
from forgeai.schemas import (
    DroppedCase,
    EvalCase,
    EvalQAReport,
    FactEvidence,
    GenItem,
    GenItems,
    OOSItem,
    OOSItems,
    Requirements,
    RetrievalConfig,
)

logger = logging.getLogger(__name__)

_PROMPT_ANSWERABLE = "evalgen_answerable.md"
_PROMPT_MULTIDOC = "evalgen_multidoc.md"
_PROMPT_AMBIGUOUS = "evalgen_ambiguous.md"
_PROMPT_OUT_OF_SCOPE = "evalgen_out_of_scope.md"
_MAX_CANDIDATES_PER_GENERATION = 160
_MAX_GENERATION_ROUNDS = 4


def _allocate_counts(n_target: int, available_doc_count: int) -> dict[str, int]:
    if available_doc_count == 0:
        return {
            "answerable": 0,
            "multidoc": 0,
            "ambiguous": 0,
            "out_of_scope": n_target,
        }

    weights = [
        ("answerable", 50),
        ("multidoc", 10 if available_doc_count > 1 else 0),
        ("ambiguous", 15),
        ("out_of_scope", 25),
    ]
    weight_total = sum(weight for _, weight in weights)
    exact_counts = {
        name: n_target * weight / weight_total for name, weight in weights
    }
    counts = {name: int(value) for name, value in exact_counts.items()}
    remainder = n_target - sum(counts.values())
    allocation_order = sorted(
        (name for name, weight in weights if weight),
        key=lambda name: (-(exact_counts[name] - counts[name]), name),
    )
    for name in allocation_order[:remainder]:
        counts[name] += 1

    if counts["answerable"] < available_doc_count:
        additional = available_doc_count - counts["answerable"]
        counts["answerable"] = available_doc_count
        for donor in ("out_of_scope", "ambiguous", "multidoc"):
            reduction = min(additional, counts[donor])
            counts[donor] -= reduction
            additional -= reduction
            if additional == 0:
                break

    return counts


def _coverage_targets(
    min_kept: int,
    available_doc_count: int,
) -> dict[str, int]:
    if min_kept == 0:
        return {
            "answerable": 0,
            "multidoc": 0,
            "ambiguous": 0,
            "out_of_scope": 0,
        }
    feasible = ["out_of_scope"]
    if available_doc_count:
        feasible.extend(("answerable", "ambiguous"))
    if available_doc_count > 1:
        feasible.append("multidoc")

    target_total = max(min_kept, len(feasible))
    targets = _allocate_counts(target_total, available_doc_count)
    for category in feasible:
        if targets[category] > 0:
            continue
        donors = sorted(
            (name for name in feasible if targets[name] > 1),
            key=lambda name: (targets[name], name != "answerable"),
            reverse=True,
        )
        if donors:
            targets[donors[0]] -= 1
            targets[category] = 1
    return targets


def _bounded_counts(counts: dict[str, int]) -> dict[str, int]:
    total = sum(counts.values())
    if total <= _MAX_CANDIDATES_PER_GENERATION:
        return counts
    scaled = {
        category: count * _MAX_CANDIDATES_PER_GENERATION / total
        for category, count in counts.items()
    }
    bounded = {category: int(value) for category, value in scaled.items()}
    remainder = _MAX_CANDIDATES_PER_GENERATION - sum(bounded.values())
    order = sorted(
        counts,
        key=lambda category: (-(scaled[category] - bounded[category]), category),
    )
    for category in order[:remainder]:
        bounded[category] += 1
    return bounded


def _rank_multidoc_pairs(
    chunks_by_doc: list[tuple[str, list[Chunk]]],
) -> list[tuple[Chunk, Chunk]]:
    chunks = [
        chunk_item
        for _, doc_chunks in chunks_by_doc
        for chunk_item in doc_chunks
    ]
    if len({chunk_item.doc_id for chunk_item in chunks}) < 2:
        return []

    retriever = Retriever(
        chunks,
        RetrievalConfig(method="bm25", top_k=len(chunks)),
    )
    ranked_pairs: dict[tuple[int, int], float] = {}
    for source_index, source_chunk in enumerate(chunks):
        for candidate, score in retriever.search(source_chunk.text):
            if candidate.doc_id == source_chunk.doc_id:
                continue
            candidate_index = chunks.index(candidate)
            pair = tuple(sorted((source_index, candidate_index)))
            ranked_pairs[pair] = max(ranked_pairs.get(pair, float("-inf")), score)
            break

    ordered_pairs = sorted(
        ranked_pairs.items(),
        key=lambda item: (-item[1], item[0]),
    )
    return [(chunks[first], chunks[second]) for (first, second), _ in ordered_pairs]


def generate_evals_with_provenance(
    docs: list[Doc],
    requirements: Requirements | None,
    n_target: int = 35,
    seed: int = 0,
    *,
    category_counts: dict[str, int] | None = None,
    avoid_questions: list[str] | None = None,
) -> tuple[list[EvalCase], dict[str, list[str]]]:
    """Generate evaluation cases and map each case to its source chunk texts."""
    if n_target < 0:
        raise ValueError("n_target must be non-negative")
    if n_target > _MAX_CANDIDATES_PER_GENERATION:
        logger.warning(
            "Capping evaluation generation request from %d to %d cases",
            n_target,
            _MAX_CANDIDATES_PER_GENERATION,
        )
        n_target = _MAX_CANDIDATES_PER_GENERATION

    rng = random.Random(seed)
    chunks_by_doc: list[tuple[str, list[Chunk]]] = []
    for doc in docs:
        eligible_chunks = [
            chunk_item
            for chunk_item in chunk(doc, size=700, overlap=0)
            if len(chunk_item.text) >= 200
        ]
        if eligible_chunks:
            chunks_by_doc.append((doc.doc_id, eligible_chunks))

    if category_counts is None:
        counts = _allocate_counts(n_target, len(chunks_by_doc))
    else:
        valid_categories = (
            "answerable",
            "multidoc",
            "ambiguous",
            "out_of_scope",
        )
        unknown_categories = set(category_counts) - set(valid_categories)
        if unknown_categories:
            raise ValueError(
                f"Unknown evaluation categories: {sorted(unknown_categories)}"
            )
        if any(count < 0 for count in category_counts.values()):
            raise ValueError("Category counts must be non-negative")
        if sum(category_counts.values()) > _MAX_CANDIDATES_PER_GENERATION:
            raise ValueError("Category counts exceed the bounded generation limit")
        counts = {
            category: category_counts.get(category, 0)
            for category in valid_categories
        }
    cases: list[EvalCase] = []
    provenance: dict[str, list[str]] = {}
    id_counts = {"ans": 0, "multi": 0, "amb": 0, "oos": 0}
    chunk_use_counts = {
        (doc_id, chunk_item.chunk_id, chunk_item.text): 0
        for doc_id, doc_chunks in chunks_by_doc
        for chunk_item in doc_chunks
    }
    questions_by_chunk: dict[tuple[str, str, str], list[str]] = {}
    question_history = list(dict.fromkeys(avoid_questions or []))
    total_calls = 0
    failed_calls = 0
    first_error: str | None = None
    exhausted = False

    def chunk_key(doc_id: str, chunk_item: Chunk) -> tuple[str, str, str]:
        return (doc_id, chunk_item.chunk_id, chunk_item.text)

    def take_least_used_chunk(doc_index: int) -> Chunk:
        doc_id, doc_chunks = chunks_by_doc[doc_index]
        least_uses = min(
            chunk_use_counts[chunk_key(doc_id, chunk_item)]
            for chunk_item in doc_chunks
        )
        candidates = [
            chunk_item
            for chunk_item in doc_chunks
            if chunk_use_counts[chunk_key(doc_id, chunk_item)] == least_uses
        ]
        selected = rng.choice(candidates)
        key = chunk_key(doc_id, selected)
        chunk_use_counts[key] += 1
        return selected

    def avoid_for(doc_id: str, chunk_item: Chunk) -> str:
        questions = [
            *question_history,
            *questions_by_chunk.get(chunk_key(doc_id, chunk_item), []),
        ]
        unique_questions = list(dict.fromkeys(questions))
        return "\n".join(unique_questions) if unique_questions else "(none)"

    def generate(
        prompt_file: str,
        variables: dict[str, str | int],
        schema: type[GenItems] | type[OOSItems],
    ) -> GenItems | OOSItems | None:
        nonlocal total_calls, failed_calls, first_error, exhausted
        if exhausted:
            return None
        total_calls += 1
        try:
            result = call_json(prompt_file, variables, schema)
            if not result.items:
                raise ValueError(f"{prompt_file} returned no items")
            return result
        except BudgetExceeded:
            budget = current_budget()
            if budget is None or not budget.budget_exhausted:
                raise
            exhausted = True
            return None
        except Exception as error:
            failed_calls += 1
            if first_error is None:
                first_error = str(error) or repr(error)
            logger.exception("Evaluation generation call failed for %s", prompt_file)
            return None

    def add_case(
        prefix: str,
        category: str,
        item: GenItem | OOSItem,
        expected_sources: list[str],
        source_chunks: list[Chunk],
        should_refuse: bool = False,
    ) -> None:
        id_counts[prefix] += 1
        case_id = f"{prefix}_{id_counts[prefix]:03d}"
        facts = item.expected_key_facts if isinstance(item, GenItem) else []
        evidence = []
        for index, fact in enumerate(facts):
            try:
                normalized = evalqa.normalize_expected_fact(fact)
            except ValueError:
                continue
            passages = [passage for passage in source_chunks
                        if evalqa._normalize(normalized) in evalqa._normalize(passage.text)]
            if len(passages) == 1:
                passage = passages[0]
                evidence.append(FactEvidence(
                    fact_index=index, doc_id=passage.doc_id,
                    passage_id=passage.chunk_id, quote=normalized,
                ))
        cases.append(
            EvalCase(
                id=case_id,
                category=category,
                question=item.question,
                expected_sources=expected_sources,
                expected_key_facts=(
                    item.expected_key_facts if isinstance(item, GenItem) else []
                ),
                should_refuse=should_refuse,
                evidence=evidence,
                generation_template=category if category_counts is not None else None,
            )
        )
        provenance[case_id] = [source_chunk.text for source_chunk in source_chunks]
        for source_chunk in source_chunks:
            doc_id = source_chunk.doc_id
            questions_by_chunk.setdefault(
                chunk_key(doc_id, source_chunk), []
            ).append(item.question)
        question_history.append(item.question)

    if chunks_by_doc:
        doc_order = list(range(len(chunks_by_doc)))
        rng.shuffle(doc_order)
        for _, doc_chunks in chunks_by_doc:
            rng.shuffle(doc_chunks)
        round_robin_position = 0

        for _ in range(counts["answerable"]):
            unused_doc_indexes = {
                doc_index
                for doc_index, (doc_id, doc_chunks) in enumerate(chunks_by_doc)
                if any(
                    chunk_use_counts[chunk_key(doc_id, chunk_item)] == 0
                    for chunk_item in doc_chunks
                )
            }
            available_doc_order = [
                doc_order[(round_robin_position + offset) % len(doc_order)]
                for offset in range(len(doc_order))
                if not unused_doc_indexes
                or doc_order[(round_robin_position + offset) % len(doc_order)]
                in unused_doc_indexes
            ]
            doc_index = available_doc_order[0]
            round_robin_position = (
                doc_order.index(doc_index) + 1
            ) % len(doc_order)
            doc_id, _ = chunks_by_doc[doc_index]
            chunk_item = take_least_used_chunk(doc_index)

            generated = generate(
                _PROMPT_ANSWERABLE,
                {
                    "operation": "generate",
                    "n": 1,
                    "doc_id": doc_id,
                    "chunk_text": chunk_item.text,
                    "avoid": avoid_for(doc_id, chunk_item),
                    "fact_candidates": "[]",
                },
                GenItems,
            )
            if generated is not None:
                add_case(
                    "ans",
                    "answerable",
                    generated.items[0],
                    [doc_id],
                    [chunk_item],
                )

        if counts["multidoc"] and len(chunks_by_doc) > 1:
            multidoc_pairs = _rank_multidoc_pairs(chunks_by_doc)
            for pair_index in range(counts["multidoc"]):
                if not multidoc_pairs:
                    break
                chunk_a, chunk_b = multidoc_pairs[
                    ((seed if category_counts is not None else 0) + pair_index) % len(multidoc_pairs)
                ]
                doc_id_a = chunk_a.doc_id
                doc_id_b = chunk_b.doc_id
                chunk_use_counts[chunk_key(doc_id_a, chunk_a)] += 1
                chunk_use_counts[chunk_key(doc_id_b, chunk_b)] += 1
                generated = generate(
                    _PROMPT_MULTIDOC,
                    {
                        "doc_id_a": doc_id_a,
                        "chunk_a": chunk_a.text,
                        "doc_id_b": doc_id_b,
                        "chunk_b": chunk_b.text,
                        "avoid": "\n".join(question_history) or "(none)",
                    },
                    GenItems,
                )
                if generated is not None:
                    add_case(
                        "multi",
                        "edge_multidoc",
                        generated.items[0],
                        [doc_id_a, doc_id_b],
                        [chunk_a, chunk_b],
                    )

        all_chunk_pairs = [
            (doc_id, chunk_item)
            for doc_id, doc_chunks in chunks_by_doc
            for chunk_item in doc_chunks
        ]
        for _ in range(counts["ambiguous"]):
            least_uses = min(
                chunk_use_counts[chunk_key(doc_id, chunk_item)]
                for doc_id, chunk_item in all_chunk_pairs
            )
            available_chunks = [
                (doc_id, chunk_item)
                for doc_id, chunk_item in all_chunk_pairs
                if chunk_use_counts[chunk_key(doc_id, chunk_item)] == least_uses
            ]
            doc_id, chunk_item = rng.choice(available_chunks)
            chunk_use_counts[chunk_key(doc_id, chunk_item)] += 1
            generated = generate(
                _PROMPT_AMBIGUOUS,
                {
                    "operation": "generate",
                    "doc_id": doc_id,
                    "chunk_text": chunk_item.text,
                    "avoid": avoid_for(doc_id, chunk_item),
                    "fact_candidates": "[]",
                },
                GenItems,
            )
            if generated is not None:
                add_case(
                    "amb",
                    "edge_ambiguous",
                    generated.items[0],
                    [doc_id],
                    [chunk_item],
                )

    doc_overview = "\n".join(
        f"{doc_id}: {chunk_item.text[:150]}"
        for doc_id, doc_chunks in chunks_by_doc
        for chunk_item in doc_chunks
    )
    if counts["out_of_scope"]:
        generated = generate(
            _PROMPT_OUT_OF_SCOPE,
            {
                "operation": "generate",
                "scope": requirements.scope if requirements else "a document assistant",
                "audience": requirements.audience if requirements else "general users",
                "must_answer_topics": json.dumps(
                    requirements.must_answer_topics if requirements else [],
                    ensure_ascii=False,
                ),
                "unsupported_topics": json.dumps(
                    requirements.unsupported_topics if requirements else [],
                    ensure_ascii=False,
                ),
                "must_refuse_topics": json.dumps(
                    requirements.must_refuse_topics if requirements else [],
                    ensure_ascii=False,
                ),
                "doc_overview": doc_overview,
                "n": counts["out_of_scope"],
                "candidates": "[]",
                "avoid_questions": json.dumps(
                    question_history,
                    ensure_ascii=False,
                ),
            },
            OOSItems,
        )
        if generated is not None:
            for item in generated.items[: counts["out_of_scope"]]:
                add_case(
                    "oos",
                    "out_of_scope",
                    item,
                    [],
                    [],
                    should_refuse=True,
                )

    if not exhausted and not cases and total_calls and failed_calls > total_calls / 2:
        raise RuntimeError(
            f"More than half of evaluation generation calls failed. "
            f"First error: {first_error}"
        )

    return cases, provenance


def generate_evals(
    docs: list[Doc],
    requirements: Requirements | None,
    n_target: int = 35,
    seed: int = 0,
) -> list[EvalCase]:
    """Generate evaluation cases without returning their provenance mapping."""
    cases, _ = generate_evals_with_provenance(
        docs,
        requirements,
        n_target=n_target,
        seed=seed,
    )
    return cases


def generate_until(
    docs: list[Doc],
    requirements: Requirements | None,
    min_kept: int = 20,
    max_rounds: int = 4,
    seed: int = 0,
) -> tuple[list[EvalCase], dict[str, list[str]], EvalQAReport]:
    """Generate and filter batches until enough evaluation cases survive."""
    if min_kept < 0:
        raise ValueError("min_kept must be non-negative")
    if max_rounds < 0:
        raise ValueError("max_rounds must be non-negative")
    max_rounds = min(max_rounds, _MAX_GENERATION_ROUNDS)

    all_chunks = chunk_all(docs, size=700, overlap=0)
    combined_cases: list[EvalCase] = []
    combined_provenance: dict[str, list[str]] = {}
    kept_cases: list[EvalCase] = []
    report = EvalQAReport(generated=0, kept=0, dropped=[], kept_by_category={}, dropped_by_reason={})
    stopped_for_budget = False
    rounds_used = 0
    validation_cache: dict[str, evalqa.OOSValidationFinding] = {}
    available_doc_ids = {
        chunk_item.doc_id
        for chunk_item in all_chunks
        if len(chunk_item.text) >= 200
    }
    feasible_categories = {"out_of_scope"}
    if available_doc_ids or any(doc.kind == "csv" for doc in docs):
        feasible_categories.update({"answerable", "edge_ambiguous"})
    if len(available_doc_ids) > 1:
        feasible_categories.add("edge_multidoc")

    def category_coverage_complete(cases: list[EvalCase]) -> bool:
        categories = {case.category for case in cases}
        return feasible_categories.issubset(categories)

    category_targets = _coverage_targets(min_kept, len(available_doc_ids))
    fact_validation_cache: dict[tuple[str, str], evalqa.ExpectedFactFinding] = {}

    source_candidates = {
        case.id: case for case in build_candidates(docs, all_chunks)
    } if min_kept >= 20 and max_rounds else {}
    category_keys = {
        "answerable": "answerable", "edge_multidoc": "multidoc",
        "edge_ambiguous": "ambiguous", "out_of_scope": "out_of_scope",
    }
    source_quotas = category_targets.copy()
    source_categories = {case.category for case in source_candidates.values()}
    source_quotas["answerable"] = max(
        source_quotas["answerable"],
        min_kept - len(feasible_categories - source_categories)
        - min(source_quotas["ambiguous"], sum(case.category == "edge_ambiguous" for case in source_candidates.values()))
        - min(source_quotas["multidoc"], sum(case.category == "edge_multidoc" for case in source_candidates.values())),
    )
    for case in source_candidates.values():
        category = category_keys[case.category]
        if source_quotas[category] <= 0:
            continue
        combined_cases.append(case)
        combined_provenance[case.id] = list(dict.fromkeys(
            item.quote for item in case.evidence
        ))
        source_quotas[category] -= 1
    def filter_candidates() -> None:
        nonlocal kept_cases, report, stopped_for_budget
        try:
            kept_cases, report = evalqa.qa_filter(
                combined_cases, combined_provenance, all_chunks, requirements=requirements,
                require_oos_validation=True, validation_cache=validation_cache,
                fact_validation_cache=fact_validation_cache, source_candidates=source_candidates,
            )
        except BudgetExceeded:
            budget = current_budget()
            if budget is None or not budget.budget_exhausted:
                raise
            stopped_for_budget = True

    def fill_from_source_pool(target: int) -> None:
        used_ids = {case.id for case in combined_cases}
        for case in source_candidates.values():
            if stopped_for_budget or len(kept_cases) >= target:
                break
            if case.id in used_ids:
                continue
            combined_cases.append(case)
            combined_provenance[case.id] = list(dict.fromkeys(item.quote for item in case.evidence))
            filter_candidates()

    if combined_cases:
        filter_candidates()
        missing = feasible_categories - {case.category for case in kept_cases}
        fill_from_source_pool(min_kept - len(missing))

    for round_index in range(max_rounds if min_kept else 0):
        if stopped_for_budget or (len(kept_cases) >= min_kept and category_coverage_complete(kept_cases)):
            break
        kept_counts = {
            "answerable": sum(case.category == "answerable" for case in kept_cases),
            "multidoc": sum(case.category == "edge_multidoc" for case in kept_cases),
            "ambiguous": sum(case.category == "edge_ambiguous" for case in kept_cases),
            "out_of_scope": sum(case.category == "out_of_scope" for case in kept_cases),
        }
        category_deficits = {
            category: max(0, target - kept_counts[category])
            for category, target in category_targets.items()
        }
        if source_candidates:
            count_gap = max(0, min_kept - len(kept_cases))
            category_deficits = {
                key: min(max(count_gap, 2), category_deficits[key]) if kept_counts[key] == 0 else 0
                for key in category_deficits
            }
            remaining = max(0, count_gap - sum(category_deficits.values()))
            if remaining:
                category_deficits["answerable"] += remaining
        category_deficits = _bounded_counts(category_deficits)
        if not any(category_deficits.values()) and len(kept_cases) >= min_kept:
            break
        if not any(category_deficits.values()):
            category_deficits["answerable"] = max(
                0,
                min_kept - len(kept_cases),
            )
        avoid_questions = [
            case.question for case in kept_cases
        ]
        duplicate_ids = {
            drop.case_id
            for drop in report.dropped
            if drop.reason == "duplicate"
        } if rounds_used else set()
        avoid_questions.extend(
            case.question
            for case in combined_cases
            if case.id in duplicate_ids
        )
        avoid_questions = list(dict.fromkeys(avoid_questions))
        rounds_used = round_index + 1
        try:
            round_cases, round_provenance = generate_evals_with_provenance(
                docs,
                requirements,
                n_target=sum(category_deficits.values()),
                seed=seed + round_index,
                category_counts=category_deficits,
                avoid_questions=avoid_questions,
            )
        except BudgetExceeded:
            raise
        except Exception:
            logger.exception("Evaluation generation round %d failed", rounds_used)
            round_cases, round_provenance = [], {}

        for case in round_cases:
            case_id = f"round_{rounds_used}_{case.id}"
            combined_cases.append(case.model_copy(update={"id": case_id}))
            combined_provenance[case_id] = round_provenance.get(case.id, [])

        budget = current_budget()
        if budget is not None and budget.budget_exhausted:
            stopped_for_budget = True
            break
        filter_candidates()
        if (
            len(kept_cases) >= min_kept
            and category_coverage_complete(kept_cases)
        ):
            break

    fill_from_source_pool(min_kept)

    all_categories = {
        "answerable",
        "out_of_scope",
        "edge_ambiguous",
        "edge_multidoc",
    }
    kept_categories = {case.category for case in kept_cases}
    missing_categories = feasible_categories - kept_categories
    unavailable_categories = all_categories - feasible_categories
    if missing_categories or unavailable_categories:
        details: list[str] = []
        if missing_categories:
            details.append(
                "missing feasible categories: "
                + ", ".join(sorted(missing_categories))
            )
        if unavailable_categories:
            details.append(
                "unavailable from this document set: "
                + ", ".join(sorted(unavailable_categories))
            )
        coverage_detail = "Evaluation category coverage: " + "; ".join(details) + "."
        coverage_reason = (
            "category_coverage_unmet"
            if missing_categories
            else "category_coverage_unavailable"
        )
        report = report.model_copy(
            update={
                "dropped": [
                    *report.dropped,
                    DroppedCase(
                        case_id="category_coverage",
                        reason=coverage_reason,
                        detail=coverage_detail,
                    ),
                ],
                "dropped_by_reason": {
                    **report.dropped_by_reason,
                    coverage_reason: report.dropped_by_reason.get(coverage_reason, 0)
                    + 1,
                },
            }
        )

    report = report.model_copy(
        update={
            "rounds_used": rounds_used,
            "minimum_cases": min_kept,
            "required_categories": sorted(feasible_categories) if min_kept else [],
            "generated": len(combined_cases),
            "unreviewed_case_ids": sorted(
                {case.id for case in combined_cases}
                - {case.id for case in kept_cases}
                - {drop.case_id for drop in report.dropped}
            ),
            "infeasible_categories": {
                category: (
                    "Fewer than two eligible source documents."
                    if category == "edge_multidoc" else "No eligible text passages or CSV data."
                )
                for category in unavailable_categories
            },
            "candidates": combined_cases,
            "candidate_provenance": combined_provenance,
            "prompt_files": [
                _PROMPT_ANSWERABLE, _PROMPT_MULTIDOC, _PROMPT_AMBIGUOUS,
                _PROMPT_OUT_OF_SCOPE, "evalqa_scope.md", "evalqa_relevance.md",
            ],
            "target_met": (
                not stopped_for_budget and len(kept_cases) >= min_kept
                and category_coverage_complete(kept_cases)
            ),
        }
    )
    kept_ids = {case.id for case in kept_cases}
    kept_provenance = {
        case_id: source_texts
        for case_id, source_texts in combined_provenance.items()
        if case_id in kept_ids
    }
    return kept_cases, kept_provenance, report


def save_evals(
    cases: list[EvalCase],
    provenance: dict[str, list[str]],
    out_dir: str | Path,
) -> None:
    """Write generated evaluation cases and provenance as JSON files."""
    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    with (output_path / "evals_raw.json").open("w", encoding="utf-8") as output_file:
        json.dump(
            [case.model_dump(mode="json") for case in cases],
            output_file,
            ensure_ascii=False,
            indent=2,
        )
    with (output_path / "provenance.json").open("w", encoding="utf-8") as output_file:
        json.dump(provenance, output_file, ensure_ascii=False, indent=2)
