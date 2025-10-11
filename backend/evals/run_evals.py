"""Eval harness: run the full agent pipeline against the golden set, score it
with the RAGAS-style metrics, and fail (exit 1) if any mean metric drops below
its threshold. Run in CI on every change.

Usage (from backend/, with the fixture corpus ingested):
    python -m scripts.ingest_once --fixture evals/fixtures/corpus.jsonl
    python -m evals.run_evals [--golden evals/golden_set.jsonl] [--out evals/results.json]
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from app.agent.loop import research
from app.db import close_pool

from . import metrics

EVALS_DIR = Path(__file__).parent


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


async def evaluate_item(item: dict) -> dict:
    question = item["question"]
    ground_truth = item["ground_truth"]

    t0 = time.monotonic()
    final = await research(question)
    elapsed = time.monotonic() - t0

    answer = final.get("answer", "")
    contexts = [s["text"] for s in final.get("sources", [])]

    cp, cr, faith, rel = await asyncio.gather(
        metrics.context_precision(question, contexts),
        metrics.context_recall(question, ground_truth, contexts),
        metrics.faithfulness(answer, contexts),
        metrics.answer_relevance(question, answer),
    )
    return {
        "id": item.get("id"),
        "question": question,
        "answer": answer,
        "grounded": final.get("grounded"),
        "groundedness": final.get("groundedness"),
        "n_contexts": len(contexts),
        "seconds": round(elapsed, 1),
        "metrics": {
            "context_precision": round(cp, 3),
            "context_recall": round(cr, 3),
            "faithfulness": round(faith, 3),
            "answer_relevance": round(rel, 3),
        },
    }


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default=str(EVALS_DIR / "golden_set.jsonl"))
    parser.add_argument("--out", default=str(EVALS_DIR / "results.json"))
    args = parser.parse_args()

    golden = load_jsonl(Path(args.golden))
    thresholds = json.loads((EVALS_DIR / "thresholds.json").read_text(encoding="utf-8"))

    results = []
    for item in golden:  # sequential: each run streams tokens + fans out judge calls
        print(f"→ {item['id']}: {item['question'][:80]}", flush=True)
        result = await evaluate_item(item)
        print(f"   {result['metrics']}  ({result['seconds']}s)", flush=True)
        results.append(result)

    metric_names = ["context_precision", "context_recall", "faithfulness", "answer_relevance"]
    means = {
        name: round(sum(r["metrics"][name] for r in results) / len(results), 3)
        for name in metric_names
    }

    print("\n=== mean metrics over", len(results), "golden questions ===")
    failed = []
    for name in metric_names:
        threshold = thresholds[name]
        ok = means[name] >= threshold
        print(f"  {name:20s} {means[name]:.3f}  (threshold {threshold})  {'PASS' if ok else 'FAIL'}")
        if not ok:
            failed.append(name)

    Path(args.out).write_text(
        json.dumps({"means": means, "thresholds": thresholds, "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nresults written to {args.out}")

    await close_pool()
    if failed:
        print(f"FAILED: {', '.join(failed)} below threshold", file=sys.stderr)
        return 1
    print("all metrics above thresholds")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
