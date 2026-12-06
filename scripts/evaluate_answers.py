import argparse
import json
from pathlib import Path

from datasets import load_dataset

from app.rag import RAGAssistant
from evaluation.citation_metrics import (
    evaluate_citation_support,
    result_to_dict,
)
from evaluation.answer_metrics import (
    classify_answer,
    result_to_dict as answer_result_to_dict,
)
from evaluation.splits import load_splits


DATASET_NAME = "freshstack/queries-oct-2024"


def relevant_ids(row: dict) -> set[str]:
    relevant: set[str] = set()
    for nugget in row.get("nuggets", []):
        relevant.update(
            str(doc_id)
            for doc_id in nugget.get("relevant_corpus_ids", [])
        )
    return relevant


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG answers and citations on the holdout split."
    )
    parser.add_argument(
        "--splits",
        default="evaluation/splits.json",
    )
    parser.add_argument(
        "--output",
        default="evaluation/results/citation_holdout.jsonl",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=81,
        help="Maximum number of holdout questions to evaluate. Use 81 for full holdout evaluation.",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Use Azure GPT as a stricter citation-support judge.",
    )
    parser.add_argument(
        "--summary",
        default="evaluation/results/citation_summary.json",
        help="Output aggregate JSON path.",
    )
    args = parser.parse_args()

    split_path = Path(args.splits)
    if not split_path.exists():
        raise FileNotFoundError(
            f"{split_path} does not exist. Run: python -m evaluation.splits"
        )

    splits = load_splits(split_path)
    holdout_ids = set(splits["holdout"])

    dataset = load_dataset(DATASET_NAME, "langchain", split="test")
    rows = [
        dict(row)
        for row in dataset
        if str(row["query_id"]) in holdout_ids
    ]
    rows.sort(key=lambda row: str(row["query_id"]))
    rows = rows[:args.limit]

    rag = RAGAssistant()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    precisions: list[float] = []
    recalls: list[float] = []
    gold_relative_precisions: list[float] = []
    gold_relative_recalls: list[float] = []
    nugget_coverages: list[float] = []
    supported_claims = 0
    unsupported_claims = 0
    correct_abstentions = 0
    incorrect_abstentions = 0
    failure_counts = {
        "success": 0,
        "retrieval": 0,
        "generation": 0,
    }
    nugget_covered = 0
    nugget_total = 0
    judge_methods: set[str] = set()

    with output_path.open("w", encoding="utf-8") as output_file:
        for index, row in enumerate(rows, start=1):
            question = (
                f"{str(row.get('query_title') or '').strip()}\n\n"
                f"{str(row.get('query_text') or '').strip()}".strip()
            )
            chunks = rag.retriever.retrieve(question, k=10)
            generation_error = None
            try:
                response = rag.generator.generate(question, chunks)
            except Exception as exc:
                generation_error = f"{type(exc).__name__}: {exc}"
                response = (
                    "Unable to generate a grounded answer: the Azure OpenAI "
                    "generation request failed."
                )
                print(
                    f"Generation error for query {row['query_id']}: "
                    f"{generation_error}"
                )
            gold_ids = relevant_ids(row)
            try:
                citation = evaluate_citation_support(
                    answer=response,
                    retrieved_chunks=chunks,
                    relevant_corpus_ids=gold_ids,
                    question=question,
                    use_llm_judge=args.llm_judge,
                )
            except Exception as exc:
                if not args.llm_judge:
                    raise
                citation = evaluate_citation_support(
                    answer=response,
                    retrieved_chunks=chunks,
                    relevant_corpus_ids=gold_ids,
                    question=question,
                    use_llm_judge=False,
                )
                print(
                    f"Azure judge fallback to lexical for query "
                    f"{row['query_id']}: {exc}"
                )

            nuggets = [
                str(nugget.get("text") or "")
                for nugget in row.get("nuggets", [])
            ]
            answer_quality = classify_answer(
                query_id=str(row["query_id"]),
                answer=response,
                nuggets=nuggets,
                relevant_corpus_ids=gold_ids,
                retrieved_document_ids=[
                    str(chunk["id"])
                    for chunk in chunks
                ],
            )

            record = {
                "question": question,
                "query_id": str(row["query_id"]),
                "reference_answer": str(row.get("answer_text") or ""),
                "nuggets": nuggets,
                "answer": response,
                "generation_error": generation_error,
                "retrieved_sources": [
                    str(chunk["id"])
                    for chunk in chunks
                ],
                "citation_support": result_to_dict(citation),
                "answer_quality": answer_result_to_dict(answer_quality),
            }
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

            precisions.append(citation.citation_precision)
            recalls.append(citation.citation_recall)
            cited_ids = set(citation.cited_document_ids)
            gold_corpus_ids = set(citation.relevant_corpus_ids)
            gold_relative_precisions.append(
                len(cited_ids.intersection(gold_corpus_ids)) / len(cited_ids)
                if cited_ids else 0.0
            )
            gold_relative_recalls.append(
                len(cited_ids.intersection(gold_corpus_ids)) / len(gold_corpus_ids)
                if gold_corpus_ids else 0.0
            )
            nugget_coverages.append(answer_quality.nugget_coverage)
            supported_claims += citation.supported_claim_count
            unsupported_claims += citation.unsupported_claim_count
            correct_abstentions += int(answer_quality.correct_abstention)
            incorrect_abstentions += int(answer_quality.incorrect_abstention)
            nugget_covered += answer_quality.nugget_covered_count
            nugget_total += answer_quality.nugget_total_count
            failure_counts[answer_quality.failure_type] += 1
            judge_methods.add(citation.judge_method)
            print(
                f"Evaluated holdout question {index}/{len(rows)} "
                f"(query_id={row['query_id']})"
            )

    claim_total = supported_claims + unsupported_claims
    question_count = len(rows)
    summary = {
        "question_count": question_count,
        "holdout_size": len(holdout_ids),
        "judge_methods": sorted(judge_methods),
        "judge_method_requested": "azure_llm" if args.llm_judge else "lexical_fallback",
        "mean_citation_precision": (
            sum(precisions) / len(precisions) if precisions else 0.0
        ),
        "mean_citation_recall": (
            sum(recalls) / len(recalls) if recalls else 0.0
        ),
        "gold_relative_citation_precision": (
            sum(gold_relative_precisions) / len(gold_relative_precisions)
            if gold_relative_precisions else 0.0
        ),
        "gold_relative_citation_recall": (
            sum(gold_relative_recalls) / len(gold_relative_recalls)
            if gold_relative_recalls else 0.0
        ),
        "average_nugget_coverage": (
            sum(nugget_coverages) / len(nugget_coverages) if nugget_coverages else 0.0
        ),
        "nugget_coverage_count": {
            "covered": nugget_covered,
            "total": nugget_total,
        },
        "supported_claim_count": supported_claims,
        "unsupported_claim_count": unsupported_claims,
        "supported_claim_rate": (
            supported_claims / claim_total if claim_total else 0.0
        ),
        "unsupported_claim_rate": (
            unsupported_claims / claim_total if claim_total else 0.0
        ),
        "correct_abstention_count": correct_abstentions,
        "incorrect_abstention_count": incorrect_abstentions,
        "correct_abstention_rate": (
            correct_abstentions / question_count if question_count else 0.0
        ),
        "incorrect_abstention_rate": (
            incorrect_abstentions / question_count if question_count else 0.0
        ),
        "failure_type_counts": failure_counts,
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Wrote {output_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()