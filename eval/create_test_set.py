"""
eval/create_test_set.py
-----------------------
Reads real query logs from the running backend's GET /logs endpoint and
writes a ground_truth.json template pre-filled with those queries.

You then open the file, add "ground_truth_answer" for each entry, and
run eval/run_eval.py to score the pipeline.

Usage
-----
    # Backend must be running (locally OR on Render):
    python eval/create_test_set.py

    # Point at a non-default backend URL:
    BACKEND_URL=https://finsight-backend.onrender.com python eval/create_test_set.py

The script writes to eval/ground_truth.json.
If the file already exists you will be asked whether to overwrite or merge.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

try:
    import httpx
except ImportError:
    import urllib.request as _urllib_request
    httpx = None  # type: ignore  — fallback to stdlib

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_DEFAULT_BACKEND = "http://localhost:8000"
_BACKEND_URL = os.environ.get("BACKEND_URL", _DEFAULT_BACKEND).rstrip("/")
_EVAL_DIR = Path(__file__).resolve().parent
_OUTPUT_FILE = _EVAL_DIR / "ground_truth.json"
_REQUEST_TIMEOUT = 60   # seconds — accounts for Render cold-start


# ---------------------------------------------------------------------------
# Fetch logs
# ---------------------------------------------------------------------------
def _fetch_logs() -> list[dict]:
    url = f"{_BACKEND_URL}/logs"
    print(f"  Fetching logs from {url} …")

    if httpx:
        response = httpx.get(url, timeout=_REQUEST_TIMEOUT)
        response.raise_for_status()
        return response.json()
    else:
        # stdlib fallback (no third-party deps needed)
        import urllib.request
        req = urllib.request.urlopen(url, timeout=_REQUEST_TIMEOUT)
        return json.loads(req.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Build entries from logs
# ---------------------------------------------------------------------------
def _logs_to_entries(logs: list[dict]) -> list[dict]:
    """
    Convert query_processed log events into ground_truth.json entries.
    Deduplicates by (question, doc_id) so the same question isn't listed twice.
    Only includes query_processed events (skips document_uploaded etc.).
    """
    seen: set[tuple[str, str]] = set()
    entries: list[dict] = []

    for event in logs:
        if event.get("event") != "query_processed":
            continue

        question = event.get("query", "").strip()
        doc_id = event.get("doc_id", "").strip()

        if not question or not doc_id:
            continue
        if (question, doc_id) in seen:
            continue
        seen.add((question, doc_id))

        entries.append({
            "question": question,
            "ground_truth_answer": "",   # <-- fill this in manually
            "doc_id": doc_id,
            # Include metadata as hints — NOT used by the eval script
            "_hint_latency_ms": event.get("latency_ms"),
            "_hint_chunks_used": event.get("chunks_sent_to_llm"),
        })

    return entries


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("\n FinSight — Create Eval Test Set")
    print(f" Backend : {_BACKEND_URL}\n")

    # ── 1. Fetch logs ───────────────────────────────────────────────────────
    try:
        logs = _fetch_logs()
    except Exception as exc:
        print(f"[ERROR] Could not reach backend: {exc}")
        print("  Make sure the backend is running and BACKEND_URL is correct.")
        sys.exit(1)

    if not logs:
        print("[WARNING] /logs returned an empty list.")
        print("  Use the app to ask some questions first, then re-run this script.")
        sys.exit(0)

    print(f"  Got {len(logs)} log events from /logs\n")

    # ── 2. Build entries ────────────────────────────────────────────────────
    new_entries = _logs_to_entries(logs)

    if not new_entries:
        print("[WARNING] No query_processed events found in logs.")
        sys.exit(0)

    print(f"  Found {len(new_entries)} unique question/doc_id pairs\n")

    # ── 3. Handle existing file ─────────────────────────────────────────────
    if _OUTPUT_FILE.exists():
        existing_raw = json.loads(_OUTPUT_FILE.read_text(encoding="utf-8"))
        existing_keys = {
            (e["question"], e["doc_id"])
            for e in existing_raw
            if "question" in e and "doc_id" in e
        }
        added = [
            e for e in new_entries
            if (e["question"], e["doc_id"]) not in existing_keys
        ]

        if not added:
            print("  No new questions to add — ground_truth.json is already up to date.")
            sys.exit(0)

        answer = input(
            f"  {_OUTPUT_FILE.name} already exists with {len(existing_raw)} entries.\n"
            f"  Merge {len(added)} new entries? [y/N] "
        ).strip().lower()

        if answer != "y":
            print("  Aborted — file not changed.")
            sys.exit(0)

        merged = existing_raw + added
        _OUTPUT_FILE.write_text(
            json.dumps(merged, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\n  Merged {len(added)} new entries into {_OUTPUT_FILE}")
    else:
        _EVAL_DIR.mkdir(parents=True, exist_ok=True)
        _OUTPUT_FILE.write_text(
            json.dumps(new_entries, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"  Written {len(new_entries)} entries to {_OUTPUT_FILE}")

    # ── 4. Instructions ─────────────────────────────────────────────────────
    print("""
 Next steps
 ----------
 1. Open  eval/ground_truth.json
 2. For each entry, fill in "ground_truth_answer" with the correct answer
    (look it up in the actual PDF — this is your ground truth label)
 3. Leave "ground_truth_answer": "" for any question you want to skip
 4. Run:  python eval/run_eval.py
""")


if __name__ == "__main__":
    main()
