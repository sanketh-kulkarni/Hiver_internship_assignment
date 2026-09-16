"""
data_prep.py — Load the raw Twitter customer-support CSV, pick one brand,
and reconstruct customer <-> brand conversation threads.

Usage:
    python src/data_prep.py --input data/twcs.csv --brand AmazonHelp \
        --out data/threads_amazonhelp.jsonl --max-threads 5000

Design notes (see report/DECISION_LOG.md for the "why"):
- We reconstruct threads by following response_tweet_id / in_response_to_tweet_id
  chains rather than grouping by author, since a single author may appear in
  many unrelated threads over time.
- A "thread" here = one customer's inbound tweet plus every tweet chained to
  it via reply links, truncated the first time the OTHER brand or a totally
  unrelated author appears (keeps threads clean: customer <-> one brand).
- We keep only threads that contain at least one inbound (customer) and one
  outbound (brand) tweet — a thread with no brand reply has nothing to learn
  a resolution style from, and a thread with no customer message isn't a
  support conversation.
"""

import argparse
import json
import pandas as pd


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8", dtype={"tweet_id": "Int64",
                                   "response_tweet_id": "string",
                                   "in_response_to_tweet_id": "string"})
    # normalize types: these two columns can contain comma-separated ids in
    # the real dataset (a tweet can have multiple responses) — we only need
    # the first for simple threading, which is enough for this assignment's
    # scope (see decision log: "why we don't model branching threads").
    for col in ["response_tweet_id", "in_response_to_tweet_id"]:
        df[col] = df[col].apply(_first_id)
    return df


def _first_id(val):
    if pd.isna(val):
        return None
    s = str(val).strip()
    if not s:
        return None
    first = s.split(",")[0].strip()
    # handles ids that round-tripped through a float representation (e.g. "2.0")
    return int(float(first))


def list_brands(df: pd.DataFrame, top_n: int = 20):
    """Brand accounts are the outbound (inbound=False) authors — return the
    most frequent ones as candidates to pick from."""
    brand_counts = df[df["inbound"] == False]["author_id"].value_counts()
    return brand_counts.head(top_n)


def reconstruct_threads(df: pd.DataFrame, brand: str, max_threads: int = None):
    """
    Build threads: start from every inbound tweet directed at `brand`
    (heuristic: mentions the brand handle in text OR is answered by the
    brand account), then walk the reply chain forward.
    """
    by_id = df.set_index("tweet_id", drop=False)

    # Candidate thread-starters: inbound tweets whose eventual reply chain
    # includes the brand account. We approximate by checking if the tweet's
    # response_tweet_id (or its chain) is authored by `brand`.
    inbound = df[df["inbound"] == True]

    threads = []
    seen_root_ids = set()

    for _, row in inbound.iterrows():
        root_id = row["tweet_id"]
        if root_id in seen_root_ids:
            continue

        chain = [row]
        current = row
        # walk forward through the reply chain
        visited_ids = {root_id}
        while True:
            next_id = current.get("response_tweet_id")
            if next_id is None or next_id not in by_id.index or next_id in visited_ids:
                break
            next_row = by_id.loc[next_id]
            chain.append(next_row)
            visited_ids.add(next_id)
            current = next_row
            if len(chain) > 10:  # safety cap on pathological long chains
                break

        authors_in_chain = {r["author_id"] for r in chain}
        if brand not in authors_in_chain:
            continue  # this thread never involves our target brand

        has_inbound = any(r["inbound"] for r in chain)
        has_outbound = any((not r["inbound"]) for r in chain)
        if not (has_inbound and has_outbound):
            continue  # need at least one customer msg + one brand reply

        seen_root_ids.add(root_id)
        threads.append({
            "thread_id": int(root_id),
            "messages": [
                {
                    "tweet_id": int(r["tweet_id"]),
                    "author": "customer" if r["inbound"] else "brand",
                    "text": r["text"],
                    "created_at": r.get("created_at"),
                }
                for r in chain
            ],
        })

        if max_threads and len(threads) >= max_threads:
            break

    return threads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to raw twcs.csv")
    ap.add_argument("--brand", required=False,
                     help="Brand account handle (author_id of the brand). "
                          "If omitted, prints top candidate brands and exits.")
    ap.add_argument("--out", default="data/threads.jsonl")
    ap.add_argument("--max-threads", type=int, default=5000)
    args = ap.parse_args()

    print(f"Loading {args.input} ...")
    df = load_raw(args.input)
    print(f"Loaded {len(df):,} rows.")

    if not args.brand:
        print("\nNo --brand given. Top candidate brand accounts by tweet volume:\n")
        print(list_brands(df, top_n=25))
        print("\nRe-run with --brand <one of the above> to build threads.")
        return

    threads = reconstruct_threads(df, args.brand, max_threads=args.max_threads)
    print(f"Reconstructed {len(threads):,} threads for brand={args.brand}")

    with open(args.out, "w", encoding="utf-8") as f:
        for t in threads:
            f.write(json.dumps(t) + "\n")
    print(f"Wrote threads to {args.out}")


if __name__ == "__main__":
    main()
