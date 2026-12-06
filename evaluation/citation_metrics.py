import json
import re
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence


DOCUMENT_ID_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])"
    r"[A-Za-z0-9][A-Za-z0-9_.\-]*(?:/[A-Za-z0-9_.\-]+)+"
)


@dataclass(frozen=True)
class CitationSupportResult:
    answer: str
    cited_document_ids: list[str]
    relevant_corpus_ids: list[str]
    citation_precision: float
    citation_recall: float
    supported_claim_count: int
    unsupported_claim_count: int
    judge_method: str


def extract_cited_document_ids(
    answer: str,
    retrieved_document_ids: Iterable[str] = (),
) -> list[str]:
    """Extract explicit corpus IDs without relying on all retrieved chunks."""
    candidates = set(str(doc_id) for doc_id in retrieved_document_ids)

    for match in DOCUMENT_ID_PATTERN.findall(answer or ""):
        candidates.add(match)

    document_id_markers = re.findall(
        r"(?:DOCUMENT\s*ID|SOURCE(?:S)?|CITATION)\s*[:=-]\s*([^\n\],;]+)",
        answer or "",
        flags=re.IGNORECASE,
    )
    for marker in document_id_markers:
        candidates.update(
            part.strip().strip("[](){}<>")
            for part in re.split(r"[,\s]+", marker)
            if part.strip()
        )

    explicit_citations = sorted(
        candidate
        for candidate in candidates
        if candidate in (answer or "")
    )
    return explicit_citations


def citation_precision_recall(
    cited_document_ids: Iterable[str],
    relevant_corpus_ids: Iterable[str],
) -> tuple[float, float]:
    cited = set(str(doc_id) for doc_id in cited_document_ids)
    relevant = set(str(doc_id) for doc_id in relevant_corpus_ids)

    precision = (
        len(cited.intersection(relevant)) / len(cited)
        if cited else 0.0
    )
    recall = (
        len(cited.intersection(relevant)) / len(relevant)
        if relevant else 0.0
    )
    return precision, recall


def lexical_claim_support(
    claim: str,
    chunk_text: str,
    min_coverage: float = 0.40,
) -> bool:
    """Low-cost fallback support check for environments without an Azure judge."""
    claim_tokens = {
        token.lower()
        for token in re.findall(r"[A-Za-z0-9_]+", claim)
        if len(token) >= 4
    }
    chunk_tokens = {
        token.lower()
        for token in re.findall(r"[A-Za-z0-9_]+", chunk_text)
        if len(token) >= 4
    }
    if not claim_tokens:
        return False
    coverage = len(claim_tokens.intersection(chunk_tokens)) / len(claim_tokens)
    return coverage >= min_coverage


class AzureCitationJudge:
    """LLM-as-judge fallback that validates each citation against its source chunk."""

    def __init__(self):
        from openai import AzureOpenAI

        from app.config import get_settings

        settings = get_settings()
        self.client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )
        self.model = settings.azure_openai_deployment

    def evaluate(
        self,
        question: str,
        answer: str,
        chunks: Sequence[dict],
    ) -> dict:
        chunk_context = "\n\n".join(
            f"DOCUMENT ID: {chunk['id']}\nCONTENT:\n{chunk['text']}"
            for chunk in chunks
        )

        prompt = f"""
Evaluate whether the answer is supported by the provided source chunks.

QUESTION:
{question}

ANSWER:
{answer}

SOURCE CHUNKS:
{chunk_context}

Return a JSON object with exactly these fields:
- supported_claim_count: integer
- unsupported_claim_count: integer
- citation_precision: number from 0 to 1
- citation_recall: number from 0 to 1
- cited_document_ids: array of document IDs explicitly used to support claims

Rules:
1. Count factual claims separately.
2. A citation is supported only if the cited chunk directly supports that claim.
3. Do not count a chunk merely because it appears in a source list.
4. Do not use external knowledge.
5. Return valid JSON only.
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict citation-support evaluator.",
                },
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError("Citation judge returned invalid JSON") from exc


def evaluate_citation_support(
    answer: str,
    retrieved_chunks: Sequence[dict],
    relevant_corpus_ids: Iterable[str] = (),
    question: str = "",
    use_llm_judge: bool = False,
) -> CitationSupportResult:
    retrieved_ids = [str(chunk["id"]) for chunk in retrieved_chunks]
    cited_ids = extract_cited_document_ids(answer, retrieved_ids)

    precision, recall = citation_precision_recall(
        cited_ids,
        relevant_corpus_ids,
    )

    if use_llm_judge:
        judge = AzureCitationJudge()
        judged = judge.evaluate(question, answer, retrieved_chunks)
        supported_claim_count = int(judged.get("supported_claim_count", 0))
        unsupported_claim_count = int(judged.get("unsupported_claim_count", 0))
        judged_citations = [
            str(doc_id)
            for doc_id in judged.get("cited_document_ids", [])
        ]
        if judged_citations:
            cited_ids = judged_citations
            precision = float(judged.get("citation_precision", precision))
            recall = float(judged.get("citation_recall", recall))
        judge_method = "azure_llm"
    else:
        chunk_by_id = {
            str(chunk["id"]): str(chunk.get("text", ""))
            for chunk in retrieved_chunks
        }
        supported = 0
        unsupported = 0
        claims = [
            claim.strip()
            for claim in re.split(r"(?<=[.!?])\s+", answer)
            if len(claim.strip()) >= 20
        ]
        for claim in claims:
            matching_support = any(
                doc_id in cited_ids
                and lexical_claim_support(
                    claim,
                    chunk_by_id.get(doc_id, ""),
                )
                for doc_id in cited_ids
            )
            if matching_support:
                supported += 1
            else:
                unsupported += 1

        supported_claim_count = supported
        unsupported_claim_count = unsupported
        judge_method = "lexical_fallback"

    return CitationSupportResult(
        answer=answer,
        cited_document_ids=cited_ids,
        relevant_corpus_ids=[
            str(doc_id)
            for doc_id in relevant_corpus_ids
        ],
        citation_precision=precision,
        citation_recall=recall,
        supported_claim_count=supported_claim_count,
        unsupported_claim_count=unsupported_claim_count,
        judge_method=judge_method,
    )


def result_to_dict(result: CitationSupportResult) -> dict:
    return asdict(result)
