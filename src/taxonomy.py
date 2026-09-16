"""
taxonomy.py — Derive a small intent taxonomy FROM THE DATA rather than
inventing categories upfront.

Approach (see DECISION_LOG.md for rationale):
1. Clean customer messages: strip @mentions, URLs, and hashtag symbols —
   these dominate raw tweet text (e.g. "@AmericanAir", "https://t.co/...")
   and would otherwise swamp the TF-IDF signal with brand-handle noise
   instead of actual topic content.
2. De-duplicate exact-duplicate message text — the raw Twitter dataset
   contains genuine duplicate tweets (same text, different tweet_id), which
   otherwise bias clustering toward whatever happens to be duplicated most.
3. TF-IDF vectorize the cleaned, de-duplicated messages, with max_df tuned
   to drop near-universal terms (a word like "flight" appearing in >60% of
   messages carries little discriminative signal for an airline brand).
4. K-means cluster into k groups (k chosen via silhouette score over a
   small range, capped to keep the taxonomy "small" per the assignment).
5. For each cluster, surface the top TF-IDF terms + a few representative
   messages, and the developer (you) assigns a human-readable intent label.
6. Save the resulting label map — labels are then used to few-shot-prompt
   the LLM classifier in agent.py, so the LLM classifies into YOUR taxonomy,
   not a generic one it invents.

This is deliberately a human-in-the-loop step, not fully automatic: the
assignment says "a small set of intents that you define from the data" —
clustering finds the structure, you name it. That naming choice is worth
a line in the decision log.
"""

import argparse
import json
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


MENTION_RE = re.compile(r"@\w+")
URL_RE = re.compile(r"https?://\S+")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Strip @mentions and URLs, which otherwise dominate TF-IDF signal on
    tweet text (the brand handle appears in nearly every message, so
    without this step every cluster centroid is just '<brand> flight
    thanks' regardless of actual topic)."""
    text = MENTION_RE.sub("", text)
    text = URL_RE.sub("", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def load_customer_messages(threads_path: str, dedupe: bool = True):
    texts, thread_ids = [], []
    seen_texts = set()
    n_raw = 0
    for line in open(threads_path, encoding="utf-8"):
        t = json.loads(line)
        for m in t["messages"]:
            if m["author"] != "customer":
                continue
            n_raw += 1
            cleaned = clean_text(m["text"])
            if not cleaned:
                continue
            if dedupe:
                if cleaned in seen_texts:
                    continue
                seen_texts.add(cleaned)
            texts.append(cleaned)
            thread_ids.append(t["thread_id"])

    if dedupe and n_raw > len(texts):
        print(f"Removed {n_raw - len(texts)} exact-duplicate customer "
              f"messages out of {n_raw} raw messages (known data quality "
              f"issue in this dataset — see DECISION_LOG.md).")
    return texts, thread_ids


def pick_k(X, k_min=4, k_max=10, seed=42):
    """Try a small range of k and pick the best silhouette score. Capped
    range keeps the taxonomy 'small' as the assignment asks for."""
    best_k, best_score = k_min, -1
    n_samples = X.shape[0]
    for k in range(k_min, min(k_max, n_samples - 1) + 1):
        if k < 2:
            continue
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(X)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(X, labels)
        if score > best_score:
            best_k, best_score = k, score
    return best_k, best_score


def cluster_messages(texts, k=None, k_min=4, k_max=10, seed=42):
    n_docs = len(texts)
    # Scale min_df/max_df to corpus size so this doesn't crash on small
    # inputs (e.g. a lower-volume brand, or a quick --max-threads test run)
    # while still filtering noise on large, real corpora.
    min_df = 3 if n_docs >= 30 else 1
    max_df = 0.5 if n_docs >= 30 else 1.0

    vectorizer = TfidfVectorizer(
        max_features=2000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,  # dampens the influence of very frequent terms within a doc
    )
    X = vectorizer.fit_transform(texts)

    if k is None:
        k, score = pick_k(X, k_min=k_min, k_max=k_max)
        print(f"Auto-selected k={k} (silhouette={score:.3f})")
        if score < 0.05:
            print("WARNING: silhouette score is very low — clusters may not "
                  "be well-separated. Consider: (a) manually forcing a "
                  "smaller --k, (b) inspecting cluster sizes below for a "
                  "dominant mega-cluster, or (c) collecting more/cleaner "
                  "messages. See README troubleshooting section.")

    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(X)

    terms = np.array(vectorizer.get_feature_names_out())
    order_centroids = km.cluster_centers_.argsort()[:, ::-1]

    clusters = {}
    for i in range(k):
        top_terms = [terms[ind] for ind in order_centroids[i, :10]]
        member_idxs = [j for j, lab in enumerate(labels) if lab == i]
        sample_msgs = [texts[j] for j in member_idxs[:5]]
        clusters[i] = {
            "top_terms": top_terms,
            "size": len(member_idxs),
            "pct_of_total": round(100 * len(member_idxs) / len(texts), 1),
            "sample_messages": sample_msgs,
        }
    return labels, clusters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", required=True, help="Path to threads .jsonl from data_prep.py")
    ap.add_argument("--k", type=int, default=None, help="Force a specific number of clusters")
    ap.add_argument("--k-min", type=int, default=4)
    ap.add_argument("--k-max", type=int, default=10)
    ap.add_argument("--no-dedupe", action="store_true",
                     help="Disable exact-duplicate message removal (on by default)")
    ap.add_argument("--out", default="data/intent_clusters.json")
    args = ap.parse_args()

    texts, thread_ids = load_customer_messages(args.threads, dedupe=not args.no_dedupe)
    print(f"Loaded {len(texts)} customer messages from {args.threads}")

    if len(texts) < 4:
        print("Too few messages to cluster meaningfully — this is expected "
              "on the tiny synthetic dev set. Run on the real dataset for "
              "real clusters.")

    if args.k is None:
        labels, clusters = cluster_messages(texts, k=None, k_min=args.k_min, k_max=args.k_max)
    else:
        labels, clusters = cluster_messages(texts, k=args.k)

    print("\n=== Candidate intent clusters (name these yourself) ===\n")
    for cid, info in clusters.items():
        print(f"Cluster {cid}  (n={info['size']}, {info['pct_of_total']}% of messages)")
        print(f"  top terms: {', '.join(info['top_terms'])}")
        for msg in info["sample_messages"][:3]:
            print(f"    - {msg[:100]}")
        print()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(clusters, f, indent=2)
    print(f"Wrote cluster details to {args.out}")
    print("\nNext step: open this file, assign a short intent label to each "
          "cluster id, and save that mapping to data/intent_labels.json, e.g.:")
    print(json.dumps({"0": "billing_dispute", "1": "outage_report"}, indent=2))


if __name__ == "__main__":
    main()
