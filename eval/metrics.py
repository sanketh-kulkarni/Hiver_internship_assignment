"""
metrics.py — Automated metrics comparing agent predictions against the
hand-labeled golden set.

Covers:
  - Intent classification: accuracy, per-class precision/recall/F1
  - Escalation decision: accuracy, precision/recall (with an explicit note
    on which error type — false auto-handle vs false escalate — is worse,
    since they are NOT equally bad and the report must say so)
  - Reply quality is NOT scored here — that's llm_judge.py's job, since
    reply quality isn't a simple label-match problem.

Run this after populating the golden CSV and after running the agent over
the same golden examples (see run_eval.py which ties it together).
"""

import argparse
import csv
import json

from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix
)


def load_golden(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def load_predictions(path):
    with open(path, encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f).items()}


def intent_metrics(golden_rows, predictions):
    y_true, y_pred = [], []
    for row in golden_rows:
        tid = int(row["thread_id"])
        gold_intent = row.get("gold_intent", "").strip()
        if not gold_intent or tid not in predictions:
            continue
        y_true.append(gold_intent)
        y_pred.append(predictions[tid]["intent"])

    if not y_true:
        return {"error": "No labeled examples with matching predictions found."}

    acc = accuracy_score(y_true, y_pred)
    labels = sorted(set(y_true) | set(y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        lbl: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
        for lbl, p, r, f, s in zip(labels, precision, recall, f1, support)
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    return {
        "n_examples": len(y_true),
        "accuracy": acc,
        "per_class": per_class,
        "confusion_matrix": {"labels": labels, "matrix": cm},
    }


def escalation_metrics(golden_rows, predictions):
    y_true, y_pred = [], []
    for row in golden_rows:
        tid = int(row["thread_id"])
        gold_raw = row.get("gold_escalate (TRUE/FALSE)", "").strip().upper()
        if gold_raw not in ("TRUE", "FALSE") or tid not in predictions:
            continue
        y_true.append(gold_raw == "TRUE")
        y_pred.append(bool(predictions[tid]["escalate"]))

    if not y_true:
        return {"error": "No labeled examples with matching predictions found."}

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[True, False], zero_division=0
    )

    # False negatives here = agent said AUTO_HANDLE but gold says ESCALATE.
    # This is explicitly worse than the reverse: a wrongly-escalated ticket
    # just costs a human's time, but a wrongly-auto-handled ticket that
    # should have been escalated can mean an angry/fraud/legal case gets a
    # templated bot reply — this asymmetry MUST be called out in the report
    # ("what's misleading about my headline number").
    false_auto_handles = sum(1 for t, p in zip(y_true, y_pred) if t and not p)

    return {
        "n_examples": len(y_true),
        "accuracy": acc,
        "precision_escalate": float(precision[0]),
        "recall_escalate": float(recall[0]),
        "f1_escalate": float(f1[0]),
        "false_auto_handles_of_should_escalate": false_auto_handles,
        "note": ("false_auto_handles_of_should_escalate is the dangerous error "
                 "type (should have escalated but didn't) — weight this more "
                 "than overall accuracy in the report."),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True, help="Hand-labeled golden CSV")
    ap.add_argument("--predictions", required=True,
                     help="JSON file: {thread_id: {intent, escalate, ...}}")
    ap.add_argument("--out", default="eval/metrics_report.json")
    args = ap.parse_args()

    golden_rows = load_golden(args.golden)
    predictions = load_predictions(args.predictions)

    report = {
        "intent_classification": intent_metrics(golden_rows, predictions),
        "escalation_decision": escalation_metrics(golden_rows, predictions),
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nWrote full report to {args.out}")


if __name__ == "__main__":
    main()
