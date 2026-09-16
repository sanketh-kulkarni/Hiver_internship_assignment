"""
baselines.py — The assignment requires comparing against at least two
baselines: a trivial one and a simple one. Both are implemented here so the
"results vs baselines" section of the report has real numbers, not just the
LLM agent's own scores in isolation (a single number with no baseline is
one of the classic "misleading headline number" traps).

Baseline 1 — TRIVIAL: always predict the single most common intent, and
    always decide "auto_handle" (never escalate). This establishes the
    floor: what does doing nothing intelligent get you? On an imbalanced
    intent distribution this can look deceptively decent on accuracy alone
    (see report note).

Baseline 2 — SIMPLE: keyword/rule-based classifier (if/elif on keyword
    presence) for intent, and a simple rule for escalation (escalate if
    message contains any of a small set of high-frustration/fraud keywords).
    This is what a reasonable engineer might ship in an afternoon without
    any ML — the bar the LLM agent actually needs to clear to justify its
    complexity and cost.
"""

import argparse
import csv
import json
from collections import Counter


FRUSTRATION_KEYWORDS = [
    "fraud", "scam", "lawsuit", "legal", "ridiculous", "unacceptable",
    "cancel my", "years", "manager", "still no resolution", "worst",
]

INTENT_KEYWORDS = {
    "technical_issue": ["down", "outage", "crash", "disconnect", "not working", "bug"],
    "billing_dispute": ["charge", "bill", "refund", "fraud", "payment failed", "deducted"],
    "plan_change_request": ["upgrade", "downgrade", "cancel", "discount", "plan", "subscription"],
}


def trivial_baseline(golden_rows):
    """Most-common-class + never-escalate baseline."""
    intents = [r["gold_intent"] for r in golden_rows if r.get("gold_intent")]
    most_common_intent = Counter(intents).most_common(1)[0][0] if intents else "general_inquiry"

    predictions = {}
    for row in golden_rows:
        tid = row["thread_id"]
        predictions[tid] = {"intent": most_common_intent, "escalate": False}
    return predictions, {"most_common_intent_used": most_common_intent}


def simple_rule_baseline(golden_rows):
    """Keyword-matching classifier + keyword-triggered escalation rule."""
    predictions = {}
    for row in golden_rows:
        text = row["customer_message"].lower()
        tid = row["thread_id"]

        matched_intent = "general_inquiry"
        for intent, keywords in INTENT_KEYWORDS.items():
            if any(kw in text for kw in keywords):
                matched_intent = intent
                break

        escalate = any(kw in text for kw in FRUSTRATION_KEYWORDS)

        predictions[tid] = {"intent": matched_intent, "escalate": escalate}
    return predictions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True)
    ap.add_argument("--out-trivial", default="eval/predictions_trivial.json")
    ap.add_argument("--out-simple", default="eval/predictions_simple.json")
    args = ap.parse_args()

    with open(args.golden, encoding="utf-8") as f:
        golden_rows = list(csv.DictReader(f))

    trivial_preds, trivial_info = trivial_baseline(golden_rows)
    simple_preds = simple_rule_baseline(golden_rows)

    with open(args.out_trivial, "w", encoding="utf-8") as f:
        json.dump(trivial_preds, f, indent=2)
    with open(args.out_simple, "w", encoding="utf-8") as f:
        json.dump(simple_preds, f, indent=2)

    print(f"Trivial baseline info: {trivial_info}")
    print(f"Wrote {len(trivial_preds)} trivial predictions to {args.out_trivial}")
    print(f"Wrote {len(simple_preds)} simple-rule predictions to {args.out_simple}")
    print("\nRun metrics.py against each of these + your agent's predictions "
          "to get the three-way comparison table for your report.")


if __name__ == "__main__":
    main()
