"""
llm_judge.py — LLM-as-judge for reply quality, PLUS the human-agreement
check the assignment explicitly requires ("evidence of how well your judge
agrees with a human").

Design:
  - The judge scores each (customer_message, draft_reply, grounding_context)
    on a 1-5 rubric across a few dimensions, not a single vague "quality" score.
  - To validate the judge, YOU also hand-score a subset (e.g. 30-40 of the
    golden set) on the same rubric, then this script computes agreement
    (exact match rate + Cohen's kappa) between your scores and the judge's.
  - If agreement is weak, that's a real, reportable finding for the
    "misleading headline number" section — a judge that doesn't agree with
    humans makes the whole reply-quality metric suspect, and the report
    should say so rather than hide it.

Rubric dimensions (1-5 each):
  - grounded: does the reply match the brand's actual historical pattern,
    or does it invent a resolution style not seen in the retrieved cases?
  - relevant: does it actually address what this specific customer said?
  - tone: appropriate, on-brand, not robotic/generic?
  - actionable: does it move the conversation forward (e.g. asks for the
    right info, states a next step) rather than being a non-committal
    platitude?
"""

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sklearn.metrics import cohen_kappa_score

from llm_client import get_llm_client


JUDGE_SYSTEM_PROMPT = """You are evaluating a draft customer-support reply. \
Score it on 4 dimensions, each 1-5 (5 = best):

- grounded: does the reply match the brand's actual historical resolution \
pattern shown in the provided past cases, rather than inventing something \
not supported by them?
- relevant: does it directly address what THIS customer said?
- tone: appropriate and on-brand, not generic/robotic?
- actionable: does it give a clear next step rather than a vague platitude?

Respond in JSON only:
{"grounded": <1-5>, "relevant": <1-5>, "tone": <1-5>, "actionable": <1-5>, "rationale": "<one sentence>"}"""


def judge_reply(llm, customer_message: str, draft_reply: str, retrieved_context: str) -> dict:
    user_prompt = (
        f"Customer message: {customer_message}\n"
        f"Draft reply: {draft_reply}\n"
        f"Retrieved past cases (grounding context):\n{retrieved_context}"
    )
    raw = llm.chat(JUDGE_SYSTEM_PROMPT, user_prompt, json_mode=True)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"grounded": None, "relevant": None, "tone": None,
                "actionable": None, "rationale": "PARSE_ERROR", "raw": raw}


def compute_agreement(human_scores: list[int], judge_scores: list[int]):
    """
    Binarizes each dimension at >=4 = "good" for a simple, interpretable
    agreement check, then reports both exact-match rate and Cohen's kappa
    (kappa corrects for chance agreement, which matters since most scores
    cluster at 4-5 and raw agreement alone would look artificially high).
    """
    human_bin = [1 if s >= 4 else 0 for s in human_scores]
    judge_bin = [1 if s >= 4 else 0 for s in judge_scores]

    exact_match = sum(h == j for h, j in zip(human_bin, judge_bin)) / len(human_bin)
    kappa = cohen_kappa_score(human_bin, judge_bin) if len(set(human_bin)) > 1 else float("nan")

    return {"exact_match_rate": exact_match, "cohen_kappa": kappa,
            "n": len(human_scores),
            "interpretation": _interpret_kappa(kappa)}


def _interpret_kappa(kappa):
    if kappa != kappa:  # NaN check
        return "undefined (no variance in human labels — need more diverse examples)"
    if kappa < 0.2:
        return "slight agreement — judge scores should NOT be trusted alone"
    if kappa < 0.4:
        return "fair agreement — use judge scores as a signal, not ground truth"
    if kappa < 0.6:
        return "moderate agreement — reasonably usable with spot-checks"
    if kappa < 0.8:
        return "substantial agreement"
    return "near-perfect agreement"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True,
                     help="JSON: {thread_id: {customer_message, draft_reply, retrieved_context}}")
    ap.add_argument("--human-scores-csv", default=None,
                     help="Optional CSV with thread_id + human_overall_score (1-5) "
                          "for a subset, to compute judge/human agreement")
    ap.add_argument("--out", default="eval/judge_scores.json")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    llm = get_llm_client(prefer_mock=args.mock)

    with open(args.predictions, encoding="utf-8") as f:
        preds = json.load(f)

    judge_results = {}
    for tid, p in preds.items():
        judge_results[tid] = judge_reply(
            llm, p["customer_message"], p["draft_reply"],
            p.get("retrieved_context", "")
        )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(judge_results, f, indent=2)
    print(f"Wrote judge scores for {len(judge_results)} examples to {args.out}")

    if args.human_scores_csv:
        human_scores, judge_overall = [], []
        with open(args.human_scores_csv, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                tid = row["thread_id"]
                if tid not in judge_results:
                    continue
                jr = judge_results[tid]
                if jr.get("grounded") is None:
                    continue
                judge_overall_score = round(
                    (jr["grounded"] + jr["relevant"] + jr["tone"] + jr["actionable"]) / 4
                )
                human_scores.append(int(row["human_overall_score"]))
                judge_overall.append(judge_overall_score)

        if human_scores:
            agreement = compute_agreement(human_scores, judge_overall)
            print("\n=== Judge vs Human Agreement ===")
            print(json.dumps(agreement, indent=2))
            with open("eval/judge_human_agreement.json", "w", encoding="utf-8") as f:
                json.dump(agreement, f, indent=2)
        else:
            print("No overlapping examples between human scores and judge results.")


if __name__ == "__main__":
    main()
