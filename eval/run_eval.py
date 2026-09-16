"""
run_eval.py — Runs the SupportAgent over every example in the golden set,
producing:
  - predictions.json (for metrics.py: intent + escalate decisions)
  - predictions_for_judge.json (for llm_judge.py: includes draft replies +
    grounding context)

This is the "reproduce our headline results" entrypoint mentioned in the
README — run this, then metrics.py and llm_judge.py, and you have every
number in the report.
"""

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import SupportAgent
from llm_client import get_llm_client


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True)
    ap.add_argument("--threads", required=True)
    ap.add_argument("--intent-labels", required=True)
    ap.add_argument("--out-predictions", default="eval/predictions_agent.json")
    ap.add_argument("--out-judge-input", default="eval/predictions_for_judge.json")
    ap.add_argument("--mock", action="store_true",
                     help="Use MockLLM instead of a real API call (offline dev/testing only)")
    ap.add_argument("--limit", type=int, default=None,
                     help="Only run the first N golden examples (useful for a quick smoke test)")
    args = ap.parse_args()

    with open(args.intent_labels, encoding="utf-8") as f:
        labels = json.load(f)

    llm = get_llm_client(prefer_mock=args.mock)
    agent = SupportAgent(args.threads, labels, llm=llm)

    with open(args.golden, encoding="utf-8") as f:
        golden_rows = list(csv.DictReader(f))

    if args.limit:
        golden_rows = golden_rows[:args.limit]

    predictions = {}
    judge_inputs = {}

    for i, row in enumerate(golden_rows):
        tid = row["thread_id"]
        message = row["customer_message"]
        print(f"[{i+1}/{len(golden_rows)}] thread {tid}: {message[:60]}...")

        result = agent.handle(message)

        predictions[tid] = {
            "intent": result.intent,
            "intent_confidence": result.intent_confidence,
            "escalate": result.escalate,
            "escalation_reason": result.escalation_reason,
        }

        context_str = "\n".join(
            f"- {c['customer_text']} -> {c['brand_resolution_text']}"
            for c in result.retrieved_cases
        )
        judge_inputs[tid] = {
            "customer_message": message,
            "draft_reply": result.draft_reply,
            "retrieved_context": context_str,
        }

    with open(args.out_predictions, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2)
    with open(args.out_judge_input, "w", encoding="utf-8") as f:
        json.dump(judge_inputs, f, indent=2)

    print(f"\nWrote {len(predictions)} predictions to {args.out_predictions}")
    print(f"Wrote {len(judge_inputs)} judge inputs to {args.out_judge_input}")
    print("\nNext steps:")
    print(f"  python eval/metrics.py --golden {args.golden} --predictions {args.out_predictions}")
    print(f"  python eval/llm_judge.py --predictions {args.out_judge_input}")


if __name__ == "__main__":
    main()
