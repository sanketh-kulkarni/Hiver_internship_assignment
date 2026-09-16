# Decision Log

Plain list of non-obvious decisions made while building this, and why.

1. **Threading by reply-chain, not by author.** A customer or brand account
   appears across many unrelated conversations over time; grouping by
   author_id alone would merge unrelated issues into one "thread." We
   instead follow `response_tweet_id` / `in_response_to_tweet_id` chains
   from each inbound tweet.

2. **Threads capped at 10 messages when walking the reply chain.** Real
   Twitter threads can occasionally have malformed or looping reply
   references. A hard cap prevents a pathological chain from hanging the
   pipeline, at the cost of truncating a small number of unusually long
   real conversations.

3. **Only keep threads with ≥1 customer message AND ≥1 brand reply.** A
   thread with no brand reply has no resolution pattern to learn from and
   can't be used for grounding; a thread with no customer message isn't a
   support conversation at all.

4. **Intent taxonomy is human-in-the-loop, not fully automatic.** K-means
   clustering finds structure in the data, but naming clusters
   ("billing_dispute" vs. "payment_issue") is a judgment call the
   assignment explicitly asks the builder to make ("a small set of intents
   that you define from the data"). Full automation here would just be
   outsourcing that judgment call to the LLM, which defeats the point.

5. **k for clustering chosen via silhouette score over a capped range
   (4-10), not a fixed number.** Different brands will have different
   natural numbers of common issue types; hardcoding k would bias the
   taxonomy toward whatever number we guessed rather than what the data
   supports.

6. **Retrieval uses TF-IDF, not neural embeddings.** Tradeoff made
   explicitly for reproducibility and speed: TF-IDF needs no model
   download, runs fully offline once threads are loaded, and is fast enough
   over thousands of threads without a vector DB. Cost: it will miss
   semantically-similar-but-differently-worded past cases (e.g. "wifi
   keeps dropping" vs. "internet disconnecting constantly" may not match
   as strongly as they should). Flagged as a "what I'd do next" item.

7. **"Resolved" is approximated as the brand's last message in a thread.**
   We don't have an explicit satisfaction signal in the raw data. This is a
   simplification — a thread that ends with the brand's reply isn't
   necessarily one where the issue was actually fixed. A v2 could look for
   customer thank-you/closure language in a final customer message, where
   present.

8. **Escalation decision fails safe.** If the LLM's escalation-decision
   response can't be parsed as valid JSON, we default to `escalate=True`
   rather than `False`. An unnecessary human review costs a few minutes of
   staff time; a wrongly-auto-handled ticket that should have been
   escalated (e.g. a fraud claim) is a much worse failure mode.

9. **The agent pipeline is four separate function calls
   (classify → retrieve → draft → decide), not one combined prompt.** This
   makes each stage independently testable and means failure analysis can
   point to a specific stage ("classification got the intent right but
   escalation missed it") instead of vague end-to-end blame.

10. **Golden set sampling oversamples multi-turn (3+ message) threads at
    2x weight.** Single-exchange threads are usually the easy/routine
    cases; threads that took several back-and-forths are disproportionately
    where ambiguous intent and escalation-worthy situations live. A pure
    random sample would under-represent exactly the hard cases the
    evaluation most needs to catch.

11. **LLM-as-judge is validated against human scores via Cohen's kappa, not
    raw agreement.** Reply-quality scores tend to cluster at 4-5 out of 5,
    which makes raw percent-agreement look artificially high by chance.
    Kappa corrects for this and is reported alongside an explicit
    interpretation string so a low-but-plausible-looking agreement number
    can't be misread as "the judge works."

12. **Judge rubric has 4 separate dimensions (grounded / relevant / tone /
    actionable) instead of one overall quality score.** A single number
    hides which failure mode is occurring — e.g. a reply can be
    well-written (tone: 5) but ungrounded (grounded: 2, i.e. hallucinated a
    resolution the brand doesn't actually offer), which matters a lot more
    for trust than tone does.

13. **Baselines (trivial + simple-rule) are run through the exact same
    metrics.py as the real agent**, rather than being reported separately
    with different logic. This guarantees the comparison is apples-to-apples
    and isn't accidentally flattering the agent via a different scoring
    method.

14. **A MockLLM stand-in was built for offline development**, since the
    development sandbox used to build this pipeline had no internet access
    to call a real LLM API or download the actual Kaggle dataset. All
    pipeline logic (threading, clustering, retrieval, the four agent
    stages, metrics, judge scoring, agreement calculation) was verified
    against a small synthetic dataset before being handed off to run for
    real. This is disclosed in the README so it's clear the synthetic data
    was a development aid, not part of the actual submission's results.

15. **Groq was chosen as the LLM provider** over a fully local model,
    despite the "no API key yet" starting constraint, because free-tier
    signup is instant and inference is fast enough that the eval harness
    (which makes many calls per run) doesn't become a bottleneck — a real
    consideration given the assignment's own 15-minute reproduction
    requirement.

16. **Stripped @mentions and URLs before intent clustering, and
    de-duplicated exact-repeat message text.** First real run on
    AmericanAir data (5,000 threads, 8,868 customer messages) produced a
    silhouette score of only 0.015 with one mega-cluster holding 63% of
    all messages — a clear sign the clustering was picking up on the
    brand handle and URL noise rather than topic content, and that exact
    duplicate tweets (a known data-quality issue in this dataset) were
    skewing cluster centroids toward whatever text happened to repeat
    most. Fixed by cleaning text before vectorizing (strip `@mentions`,
    `https://...` URLs) and de-duplicating exact-match message text, plus
    tuning `max_df`/`min_df` on the vectorizer so near-universal terms
    (e.g. "flight" in an airline dataset) don't dominate every cluster.

17. **All file I/O uses explicit `encoding="utf-8"`.** The real dataset
    contains non-ASCII text (accented characters, emoji, non-English
    tweets) which crashed on Windows with a `UnicodeDecodeError` — Python's
    `open()` defaults to the OS's preferred encoding (often cp1252 on
    Windows) rather than UTF-8, unlike on Linux/Mac where UTF-8 is
    typically the default. Every file read/write across the codebase now
    passes `encoding="utf-8"` explicitly so behavior is identical across
    operating systems.

18. **TF-IDF's `min_df`/`max_df` scale with corpus size instead of being
    fixed constants.** The fixed values tuned for the real ~9k-message
    dataset (`min_df=3`, `max_df=0.5`) throw a `ValueError` on small
    corpora (e.g. a lower-volume brand, or a quick smoke test with very
    few threads) because the two thresholds can mathematically conflict
    when there are few documents. Below 30 documents, both fall back to
    permissive values (`min_df=1`, `max_df=1.0`) so the script degrades
    gracefully instead of crashing, while large-corpus behavior (the
    actual submission) is unchanged.
