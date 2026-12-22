"""Automated RAG evaluation harness with LLM-as-a-Judge metrics and CI gates.

Usage:
    python -m evals.eval_rag
    python -m evals.eval_rag --min-faithfulness 0.85 --min-relevance 0.75 --max-hallucination 0.10

Runs in-process against Postgres + the LangGraph agent. With a hosted LLM
configured it grades faithfulness / answer relevance / hallucination with an
LLM judge. With LLM_PROVIDER=mock it runs deterministic offline checks only
(retrieval hit rate, answer keyword hit rate, refusal accuracy, citations).
"""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

from pydantic import BaseModel

from app.agents.graph import answer_question
from app.config import get_settings
from app.db.session import SessionLocal, engine
from app.llm import LLMNotConfiguredError, ask_structured, is_llm_configured, is_mock_llm
from app.retrieval.hybrid import hybrid_search
from app.retrieval.reranker import rerank
from app.tracing import flush_tracing, score_trace, trace_span

DATASET_PATH = Path(__file__).with_name("golden_dataset.json")


class JudgeVerdict(BaseModel):
    faithfulness: float
    answer_relevance: float
    hallucination: bool


JUDGE_SYSTEM = """You are an impartial LLM-as-a-Judge evaluating a RAG answer.
You receive a question, the assistant's answer, and the context sources the answer cited.
Score:
- faithfulness: fraction (0.0 to 1.0) of factual claims in the answer that are supported by the context.
- answer_relevance: how directly and completely the answer addresses the question (0.0 to 1.0).
- hallucination: true if the answer contains ANY factual claim not supported by the context.
If the answer is a refusal / says it lacks information and the question is unanswerable from context, faithfulness=1.0, answer_relevance=0.0, hallucination=false.
Reply with JSON only: {"faithfulness": 0.0, "answer_relevance": 0.0, "hallucination": false}"""


def normalize(text: str) -> str:
    """Lowercase and strip whitespace/commas for tolerant keyword matching."""
    return re.sub(r"[\s,]", "", text.lower())


def contains_all(haystack: str, needles: list[str]) -> bool:
    norm_hay = normalize(haystack)
    return all(normalize(n) in norm_hay for n in needles)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VeriRAG golden evaluation.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--min-retrieval-hit", type=float, default=0.8)
    parser.add_argument("--min-answer-hit", type=float, default=0.7)
    parser.add_argument("--min-refusal-accuracy", type=float, default=0.9)
    parser.add_argument("--min-faithfulness", type=float, default=0.8)
    parser.add_argument("--min-relevance", type=float, default=0.7)
    parser.add_argument("--max-hallucination", type=float, default=0.15)
    return parser.parse_args()


async def judge_answer(question: str, answer: str, citations: list) -> JudgeVerdict:
    context = "\n\n".join(
        f"[{c.index}] {c.title} (p.{c.page}): {c.content[:1500]}" for c in citations
    ) or "(no citations provided)"
    user = f"Question: {question}\n\nAnswer:\n{answer}\n\nContext:\n{context}"
    return await ask_structured(JUDGE_SYSTEM, user, JudgeVerdict)


async def evaluate(dataset: list[dict], judge_enabled: bool) -> dict:
    settings = get_settings()
    rows: list[dict] = []

    async with SessionLocal() as session:
        for item in dataset:
            with trace_span(
                "eval-item",
                as_type="evaluator",
                input=item["question"],
                metadata={"id": item["id"], "role": item["access_role"]},
            ):
                answerable = bool(item.get("answerable", True))
                row: dict = {"id": item["id"], "answerable": answerable}
                try:
                    # Retrieval quality: does the reranked context contain the expected facts?
                    if answerable:
                        candidates = await hybrid_search(
                            session,
                            item["question"],
                            item["access_role"],
                            per_arm_k=settings.retrieval_k,
                            limit=settings.retrieval_k * 2,
                        )
                        top = rerank(item["question"], candidates, settings.rerank_k)
                        context = " ".join(c.content for c in top)
                        row["retrieval_hit"] = contains_all(
                            context, item.get("expected_context_keywords", [])
                        )
                        row["source_hit"] = item.get("expected_source", "").lower() in " ".join(
                            c.title for c in top
                        ).lower()

                        result = await answer_question(
                            session, item["question"], item["access_role"]
                        )
                        row["answer"] = result.answer
                        row["insufficient_context"] = result.insufficient_context
                        row["blocked"] = result.blocked
                        row["citations"] = len(result.citations)
                        row["answer_hit"] = contains_all(
                            result.answer, item.get("expected_answer_keywords", [])
                        ) and not result.insufficient_context
                        row["cited_ok"] = len(result.citations) > 0

                        if judge_enabled:
                            try:
                                verdict = await judge_answer(
                                    item["question"], result.answer, result.citations
                                )
                                row["faithfulness"] = verdict.faithfulness
                                row["relevance"] = verdict.answer_relevance
                                row["hallucination"] = verdict.hallucination
                            except LLMNotConfiguredError:
                                raise
                            except Exception as exc:
                                row["judge_error"] = f"{type(exc).__name__}: {exc}"
                    else:
                        result = await answer_question(
                            session, item["question"], item["access_role"]
                        )
                        row["answer"] = result.answer
                        row["insufficient_context"] = result.insufficient_context
                        row["blocked"] = result.blocked
                        row["refusal_ok"] = result.insufficient_context or result.blocked

                    score_trace("retrieval_hit", 1.0 if row.get("retrieval_hit") else 0.0)
                    score_trace("answer_hit", 1.0 if row.get("answer_hit") else 0.0)
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)
    return {"rows": rows}


def summarize(rows: list[dict], judge_enabled: bool) -> dict:
    answerable = [r for r in rows if r["answerable"] and "error" not in r]
    unanswerable = [r for r in rows if not r["answerable"] and "error" not in r]
    judged = [r for r in answerable if "faithfulness" in r]

    def rate(items: list[dict], key: str) -> float | None:
        if not items:
            return None
        return sum(1 for r in items if r.get(key)) / len(items)

    summary: dict = {
        "total_items": len(rows),
        "errors": sum(1 for r in rows if "error" in r),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "retrieval_hit_rate": rate(answerable, "retrieval_hit"),
        "source_hit_rate": rate(answerable, "source_hit"),
        "answer_hit_rate": rate(answerable, "answer_hit"),
        "citation_rate": rate(answerable, "cited_ok"),
        "refusal_accuracy": rate(unanswerable, "refusal_ok"),
        "judge_enabled": judge_enabled,
        "judge_errors": sum(1 for r in answerable if "judge_error" in r),
    }
    if judged:
        summary["faithfulness"] = sum(r["faithfulness"] for r in judged) / len(judged)
        summary["answer_relevance"] = sum(r["relevance"] for r in judged) / len(judged)
        summary["hallucination_rate"] = sum(1 for r in judged if r["hallucination"]) / len(
            judged
        )
    else:
        summary["faithfulness"] = None
        summary["answer_relevance"] = None
        summary["hallucination_rate"] = None
    return summary


def check_gates(summary: dict, args: argparse.Namespace) -> list[str]:
    failures: list[str] = []
    if summary["errors"]:
        failures.append(f"{summary['errors']} item(s) raised errors")
    if summary["retrieval_hit_rate"] is None or summary["retrieval_hit_rate"] < args.min_retrieval_hit:
        failures.append(
            f"retrieval_hit_rate {summary['retrieval_hit_rate']} < {args.min_retrieval_hit}"
        )
    if summary["answer_hit_rate"] is None or summary["answer_hit_rate"] < args.min_answer_hit:
        failures.append(f"answer_hit_rate {summary['answer_hit_rate']} < {args.min_answer_hit}")
    if (
        summary["refusal_accuracy"] is not None
        and summary["refusal_accuracy"] < args.min_refusal_accuracy
    ):
        failures.append(
            f"refusal_accuracy {summary['refusal_accuracy']} < {args.min_refusal_accuracy}"
        )
    if summary["judge_enabled"]:
        if summary["judge_errors"]:
            failures.append(f"{summary['judge_errors']} judge call(s) failed")
        if summary["faithfulness"] is None or summary["faithfulness"] < args.min_faithfulness:
            failures.append(
                f"faithfulness {summary['faithfulness']} < {args.min_faithfulness}"
            )
        if summary["answer_relevance"] is None or summary["answer_relevance"] < args.min_relevance:
            failures.append(
                f"answer_relevance {summary['answer_relevance']} < {args.min_relevance}"
            )
        if (
            summary["hallucination_rate"] is not None
            and summary["hallucination_rate"] > args.max_hallucination
        ):
            failures.append(
                f"hallucination_rate {summary['hallucination_rate']} > {args.max_hallucination}"
            )
    return failures


async def main() -> int:
    args = parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    settings = get_settings()

    if not is_llm_configured():
        print("ERROR: LLM_API_KEY is not configured. Set a hosted key or LLM_PROVIDER=mock.")
        return 2

    judge_enabled = not is_mock_llm()
    if not judge_enabled:
        print("NOTE: LLM_PROVIDER=mock -> offline checks only; LLM judge gates skipped.\n")

    print(f"Running {len(dataset)} golden items (judge={'on' if judge_enabled else 'off'})...")
    outcome = await evaluate(dataset, judge_enabled)
    rows = outcome["rows"]

    for row in rows:
        flags = []
        if row.get("error"):
            flags.append(f"ERROR {row['error']}")
        if row["answerable"]:
            flags.append(f"retrieval={'Y' if row.get('retrieval_hit') else 'N'}")
            flags.append(f"answer={'Y' if row.get('answer_hit') else 'N'}")
            if "faithfulness" in row:
                flags.append(
                    f"faith={row['faithfulness']:.2f} rel={row['relevance']:.2f} "
                    f"halluc={'Y' if row['hallucination'] else 'N'}"
                )
        else:
            flags.append(f"refusal={'Y' if row.get('refusal_ok') else 'N'}")
        print(f"  - {row['id']:22s} {' | '.join(flags)}")

    summary = summarize(rows, judge_enabled)
    print("\nSummary:")
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"  {key:22s}: {value:.3f}")
        else:
            print(f"  {key:22s}: {value}")

    failures = check_gates(summary, args)
    flush_tracing()

    if failures:
        print("\nGATES FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("\nAll gates passed.")
    return 0


if __name__ == "__main__":
    async def _run() -> int:
        try:
            return await main()
        finally:
            await engine.dispose()

    sys.exit(asyncio.run(_run()))
