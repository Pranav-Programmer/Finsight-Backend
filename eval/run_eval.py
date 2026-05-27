"""
eval/run_eval.py
----------------
Standalone Ragas evaluation harness for the FinSight RAG pipeline.

Usage
-----
    # from the finsight-backend/ root directory:
    python eval/run_eval.py

Requirements
------------
    pip install "ragas==0.1.21" langchain-google-genai datasets

Before running
--------------
1.  Your .env file must be present in finsight-backend/ with GEMINI_API_KEY set.
2.  Edit eval/ground_truth.json — fill in "ground_truth_answer" for each entry
    and replace "replace-with-actual-doc-id" with a real doc_id from your Qdrant
    collection (GET /documents returns the list).
3.  The backend does NOT need to be running — this script calls the Python
    services directly, not via HTTP.

What it measures
----------------
Ragas 0.1.x evaluates three RAG-specific metrics using Gemini as the judge LLM:

  faithfulness      — Is every claim in the answer supported by the retrieved context?
                      Score 1.0 = fully grounded, 0.0 = hallucinated.
  answer_relevancy  — Does the answer address the question asked?
                      Score 1.0 = directly relevant, 0.0 = off-topic.
  context_recall    — Does the retrieved context contain the information needed
                      to produce the ground-truth answer?
                      Score 1.0 = all ground-truth info was retrieved.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup — allow imports from finsight-backend/ root
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent   # finsight-backend/
sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv
load_dotenv(_ROOT / ".env")

# ---------------------------------------------------------------------------
# Third-party imports (all available after pip install)
# ---------------------------------------------------------------------------
from datasets import Dataset
from langchain_google_genai import ChatGoogleGenerativeAI
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_recall, faithfulness

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
from config import get_settings
from services.embedding import embed_batch, embed_query
from services.generator import generate_answer
from services.retrieval import (
    build_bm25_index,
    get_all_documents,
    hybrid_search,
    init_qdrant_collection,
)
from services.reranker import rerank_chunks

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_EVAL_DIR = Path(__file__).resolve().parent          # eval/
_GROUND_TRUTH_FILE = _EVAL_DIR / "ground_truth.json"
_SCORES_HISTORY_FILE = _EVAL_DIR / "scores_history.jsonl"


# ---------------------------------------------------------------------------
# Helper: run one question through the full RAG pipeline
# ---------------------------------------------------------------------------
def _run_pipeline(question: str, doc_id: str, settings) -> dict:
    """
    Runs the complete RAG pipeline (non-streaming) for a single question.

    Returns
    -------
    dict with keys:
        answer      : str   — generated answer
        contexts    : list[str] — text of the top-k reranked chunks
        latency_ms  : int
        token_stats : dict  — {input_tokens, output_tokens}
    """
    t0 = time.perf_counter()

    # 1. Embed query
    query_vec = embed_query(question)

    # 2. Hybrid search
    hybrid_results = hybrid_search(
        query=question,
        query_embedding=query_vec,
        doc_id=doc_id,
        top_k=settings.top_k_vector,
    )

    if not hybrid_results:
        return {
            "answer": "This information is not available in the uploaded document.",
            "contexts": [],
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "token_stats": {"input_tokens": 0, "output_tokens": 0},
        }

    # 3. Rerank
    reranked = rerank_chunks(
        query=question,
        chunks=hybrid_results,
        top_k=settings.top_k_final,
    )

    # 4. Generate (non-streaming — gives us token usage)
    answer, token_stats = generate_answer(question, reranked)

    return {
        "answer": answer,
        "contexts": [c["text"] for c in reranked],
        "latency_ms": int((time.perf_counter() - t0) * 1000),
        "token_stats": token_stats,
    }


# ---------------------------------------------------------------------------
# Helper: pretty print results table
# ---------------------------------------------------------------------------
def _print_table(scores: dict[str, float], previous: dict[str, float] | None) -> None:
    col_w = 22
    print("\n" + "═" * 52)
    print(f"  {'METRIC':<{col_w}} {'SCORE':>7}   {'CHANGE':>8}")
    print("─" * 52)
    for metric, score in scores.items():
        score_str = f"{score:.4f}" if score is not None else "  N/A  "
        if previous and metric in previous and previous[metric] is not None:
            delta = score - previous[metric]
            sign = "+" if delta >= 0 else ""
            change_str = f"{sign}{delta:.4f}"
        else:
            change_str = "   —"
        print(f"  {metric:<{col_w}} {score_str:>7}   {change_str:>8}")
    print("═" * 52 + "\n")


# ---------------------------------------------------------------------------
# Helper: load the most recent scores for delta comparison
# ---------------------------------------------------------------------------
def _load_previous_scores() -> dict[str, float] | None:
    if not _SCORES_HISTORY_FILE.exists():
        return None
    lines = _SCORES_HISTORY_FILE.read_text(encoding="utf-8").strip().splitlines()
    if not lines:
        return None
    try:
        last = json.loads(lines[-1])
        return last.get("scores", None)
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    # ── 0. Validate environment ─────────────────────────────────────────────
    if not _GROUND_TRUTH_FILE.exists():
        print(f"[ERROR] Ground-truth file not found: {_GROUND_TRUTH_FILE}")
        print("  Run  python eval/create_test_set.py  to generate a template,")
        print("  then fill in the 'ground_truth_answer' field for each entry.")
        sys.exit(1)

    settings = get_settings()

    # ── 1. Load ground truth ────────────────────────────────────────────────
    ground_truth_entries: list[dict] = json.loads(
        _GROUND_TRUTH_FILE.read_text(encoding="utf-8")
    )

    # Filter out any entries that still have empty answers
    ready = [e for e in ground_truth_entries if e.get("ground_truth_answer", "").strip()]
    skipped = len(ground_truth_entries) - len(ready)

    if not ready:
        print("[ERROR] No entries with a ground_truth_answer found.")
        print("  Open eval/ground_truth.json and fill in the answers first.")
        sys.exit(1)

    print(f"\n FinSight RAG Evaluation")
    print(f" Questions to evaluate : {len(ready)}")
    if skipped:
        print(f" Skipped (no answer)   : {skipped}")
    print(f" Judge LLM             : gemini-1.5-flash (via langchain-google-genai)")
    print(f" Pipeline model        : {settings.gemini_generation_model}\n")

    # ── 2. Initialise Qdrant (collection must already exist) ────────────────
    init_qdrant_collection()

    # ── 3. Run pipeline for every question ─────────────────────────────────
    questions: list[str] = []
    ground_truths: list[str] = []
    answers: list[str] = []
    contexts_list: list[list[str]] = []
    per_question_meta: list[dict] = []

    total_start = time.perf_counter()

    for i, entry in enumerate(ready, start=1):
        q = entry["question"]
        gt = entry["ground_truth_answer"]
        doc_id = entry["doc_id"]

        print(f"  [{i}/{len(ready)}] {q[:72]}{'…' if len(q) > 72 else ''}")
        result = _run_pipeline(q, doc_id, settings)

        questions.append(q)
        ground_truths.append(gt)
        answers.append(result["answer"])
        # Ragas expects contexts as list[list[str]] — one list of strings per question
        contexts_list.append(result["contexts"] if result["contexts"] else [""])

        per_question_meta.append({
            "question": q,
            "doc_id": doc_id,
            "ground_truth_answer": gt,
            "generated_answer": result["answer"],
            "contexts": result["contexts"],
            "latency_ms": result["latency_ms"],
            "input_tokens": result["token_stats"]["input_tokens"],
            "output_tokens": result["token_stats"]["output_tokens"],
        })

        # Small delay between questions to stay within Gemini free-tier rate limits
        if i < len(ready):
            time.sleep(2)

    total_latency_ms = int((time.perf_counter() - total_start) * 1000)
    print(f"\n  Pipeline complete — {total_latency_ms:,} ms total\n")

    # ── 4. Build Ragas HuggingFace Dataset ──────────────────────────────────
    # Ragas 0.1.x expects a Dataset with exactly these four columns:
    #   question      : list[str]
    #   answer        : list[str]
    #   contexts      : list[list[str]]
    #   ground_truth  : list[str]  (note: singular, not "ground_truths")
    hf_dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,    # ragas 0.1.x column name
    })

    # ── 5. Configure judge LLM (Gemini via LangChain) ───────────────────────
    # Ragas uses the judge LLM to break answers into claims (faithfulness),
    # generate synthetic questions (answer_relevancy), and check coverage
    # against ground truth (context_recall).
    judge_llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",          # use flash — cheaper for evaluation
        google_api_key=settings.gemini_api_key,  # type: ignore[call-arg]
        temperature=0,                      # deterministic scoring
    )

    print("  Running Ragas evaluation (this calls Gemini multiple times)…\n")

    from ragas.dataset_schema import EvaluationResult
    _eval_result = evaluate(
        dataset=hf_dataset,
        metrics=[faithfulness, answer_relevancy, context_recall],
        llm=judge_llm,
        raise_exceptions=False,             # don't crash on individual metric errors
    )
    assert isinstance(_eval_result, EvaluationResult), "evaluate() returned an Executor unexpectedly"
    result = _eval_result

    # ── 6. Extract scores ───────────────────────────────────────────────────
    import statistics
    def _mean(vals: list[float]) -> float:
        finite = [v for v in vals if v is not None]
        return statistics.mean(finite) if finite else 0.0

    scores: dict[str, float] = {
        "faithfulness": round(_mean(result["faithfulness"]), 4),
        "answer_relevancy": round(_mean(result["answer_relevancy"]), 4),
        "context_recall": round(_mean(result["context_recall"]), 4),
    }

    previous_scores = _load_previous_scores()
    _print_table(scores, previous_scores)

    # ── 7. Save scores history (append one line per run) ────────────────────
    _EVAL_DIR.mkdir(parents=True, exist_ok=True)

    run_timestamp = datetime.now(tz=timezone.utc).isoformat()
    history_entry = {
        "timestamp": run_timestamp,
        "num_questions": len(ready),
        "scores": scores,
        "total_latency_ms": total_latency_ms,
        "model": settings.gemini_generation_model,
    }
    with _SCORES_HISTORY_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(history_entry, ensure_ascii=False) + "\n")

    print(f"  Scores appended to : {_SCORES_HISTORY_FILE}")

    # ── 8. Save detailed per-question results ───────────────────────────────
    ts_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    detail_file = _EVAL_DIR / f"results_{ts_slug}.json"

    # Attach per-question Ragas scores from the result DataFrame
    result_df = result.to_pandas()
    faith_col = result_df["faithfulness"].tolist() if "faithfulness" in result_df.columns else [0] * len(per_question_meta)
    relevancy_col = result_df["answer_relevancy"].tolist() if "answer_relevancy" in result_df.columns else [0] * len(per_question_meta)
    recall_col = result_df["context_recall"].tolist() if "context_recall" in result_df.columns else [0] * len(per_question_meta)
    for i in range(len(per_question_meta)):
        per_question_meta[i]["ragas_faithfulness"] = round(float(faith_col[i] or 0), 4)
        per_question_meta[i]["ragas_answer_relevancy"] = round(float(relevancy_col[i] or 0), 4)
        per_question_meta[i]["ragas_context_recall"] = round(float(recall_col[i] or 0), 4)

    detail_output = {
        "run_timestamp": run_timestamp,
        "summary_scores": scores,
        "num_questions": len(ready),
        "total_latency_ms": total_latency_ms,
        "model": settings.gemini_generation_model,
        "questions": per_question_meta,
    }
    detail_file.write_text(
        json.dumps(detail_output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"  Detailed results   : {detail_file}\n")


if __name__ == "__main__":
    main()
