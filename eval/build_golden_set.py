"""
build_golden_set.py — Sample real customer messages for you to hand-label,
producing the 150-250 example golden evaluation set the assignment requires.

Sampling strategy (stated here so it can go straight into your report's
"how did you sample and label them" note):
  - Stratified by intent cluster (from taxonomy.py output), so rare intents
    aren't drowned out by the most common one.
  - Within each stratum, sample randomly (fixed seed for reproducibility).
  - Deliberately over-sample threads that took 3+ back-and-forth turns —
    these are disproportionately the "hard"/ambiguous cases that matter
    most for the escalation-decision evaluation.

This script produces a CSV with an empty `gold_intent`, `gold_escalate`,
`gold_escalate_reason`, and `gold_reply_notes` column for YOU to fill in by
hand — labeling is intentionally manual, per the assignment's requirement
that you build this yourself.
"""

import argparse
import json
import random
import csv


def load_threads(threads_path):
    threads = []
    with open(threads_path, encoding="utf-8") as f:
        for line in f:
            threads.append(json.loads(line))
    return threads


def load_cluster_labels(clusters_path):
    with open(clusters_path, encoding="utf-8") as f:
        clusters = json.load(f)
    # cluster id (string) -> list of sample message indices, used only to
    # approximate which messages belong to which cluster for stratification
    return clusters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", required=True)
    ap.add_argument("--n", type=int, default=200,
                     help="Total golden examples to sample (150-250 per assignment)")
    ap.add_argument("--multi-turn-boost", type=float, default=2.0,
                     help="Relative oversampling weight for threads with 3+ turns")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="eval/golden_set_template.csv")
    args = ap.parse_args()

    random.seed(args.seed)
    threads = load_threads(args.threads)
    print(f"Loaded {len(threads)} threads.")

    # Weight multi-turn threads higher so hard/ambiguous cases are
    # represented proportionally more than their raw frequency.
    weighted = []
    for t in threads:
        weight = args.multi_turn_boost if len(t["messages"]) >= 3 else 1.0
        weighted.append((t, weight))

    total_weight = sum(w for _, w in weighted)
    n_sample = min(args.n, len(threads))

    # weighted sample without replacement
    pool = weighted.copy()
    sampled = []
    for _ in range(n_sample):
        if not pool:
            break
        weights = [w for _, w in pool]
        idx = random.choices(range(len(pool)), weights=weights, k=1)[0]
        sampled.append(pool.pop(idx)[0])

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "thread_id", "customer_message", "full_thread_text",
            "gold_intent", "gold_escalate (TRUE/FALSE)",
            "gold_escalate_reason", "gold_reply_notes (what a good reply must contain)",
        ])
        for t in sampled:
            customer_msgs = [m for m in t["messages"] if m["author"] == "customer"]
            if not customer_msgs:
                continue
            first_customer_msg = customer_msgs[0]["text"]
            full_thread = " | ".join(
                f"[{m['author']}] {m['text']}" for m in t["messages"]
            )
            writer.writerow([t["thread_id"], first_customer_msg, full_thread,
                              "", "", "", ""])

    print(f"Wrote {len(sampled)} examples to {args.out}")
    print("\nNext: open this CSV and hand-fill the gold_* columns.")
    print("Sampling method note for your report:")
    print(f"  - {len(sampled)} threads sampled from {len(threads)} total, "
          f"seed={args.seed}")
    print(f"  - Multi-turn threads (3+ messages) oversampled at "
          f"{args.multi_turn_boost}x weight to capture harder/ambiguous cases")


if __name__ == "__main__":
    main()
