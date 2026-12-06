import re
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence


INSUFFICIENCY_MARKERS = (
    "not enough information",
    "insufficient context",
    "unable to generate",
    "generation was blocked",
    "generation failed",
    "cannot answer",
    "can't answer",
    "does not contain",
    "don't have enough",
)


@dataclass(frozen=True)
class AnswerQualityResult:
    query_id: str
    nugget_coverage: float
    nugget_covered_count: int
    nugget_total_count: int
    correct_abstention: bool
    incorrect_abstention: bool
    gold_retrieved: bool
    answer_abstained: bool
    failure_type: str


def _tokens(text: str) -> set[str]:
    return {
        token.lower()
        for token in re.findall(r"[A-Za-z0-9_]+", text)
        if len(token) >= 3
    }


def answer_abstained(answer: str) -> bool:
    normalized = (answer or "").lower()
    return any(marker in normalized for marker in INSUFFICIENCY_MARKERS)


def nugget_coverage(
    answer: str,
    nuggets: Iterable[str],
    coverage_threshold: float = 0.45,
) -> tuple[float, int, int]:
    nugget_texts = [str(nugget).strip() for nugget in nuggets if str(nugget).strip()]
    if not nugget_texts:
        return 0.0, 0, 0

    answer_tokens = _tokens(answer)
    covered = 0
    total_coverage = 0.0

    for nugget in nugget_texts:
        nugget_tokens = _tokens(nugget)
        if not nugget_tokens:
            continue
        coverage = len(answer_tokens.intersection(nugget_tokens)) / len(nugget_tokens)
        total_coverage += coverage
        if coverage >= coverage_threshold:
            covered += 1

    denominator = len(nugget_texts)
    return total_coverage / denominator, covered, denominator


def classify_answer(
    query_id: str,
    answer: str,
    nuggets: Sequence[str],
    relevant_corpus_ids: Iterable[str],
    retrieved_document_ids: Iterable[str],
) -> AnswerQualityResult:
    coverage, covered_count, total_count = nugget_coverage(answer, nuggets)
    gold_ids = set(str(doc_id) for doc_id in relevant_corpus_ids)
    retrieved_ids = set(str(doc_id) for doc_id in retrieved_document_ids)
    gold_retrieved = bool(gold_ids.intersection(retrieved_ids))
    abstained = answer_abstained(answer)

    correct_abstention = abstained and not gold_retrieved
    incorrect_abstention = abstained and gold_retrieved

    if gold_retrieved and coverage < 0.45:
        failure_type = "generation"
    elif not gold_retrieved:
        failure_type = "retrieval"
    else:
        failure_type = "success"

    return AnswerQualityResult(
        query_id=query_id,
        nugget_coverage=coverage,
        nugget_covered_count=covered_count,
        nugget_total_count=total_count,
        correct_abstention=correct_abstention,
        incorrect_abstention=incorrect_abstention,
        gold_retrieved=gold_retrieved,
        answer_abstained=abstained,
        failure_type=failure_type,
    )


def result_to_dict(result: AnswerQualityResult) -> dict:
    return asdict(result)
