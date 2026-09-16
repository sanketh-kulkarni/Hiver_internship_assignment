# Hiver SDE Intern Assignment — AI Support Agent

An AI agent that classifies customer support tweets into a data-derived
intent taxonomy, drafts a reply grounded in how the brand has historically
resolved similar issues, and decides whether to auto-handle or escalate to
a human — with a stated reason.

Brand used: **[FILL IN — e.g. AmazonHelp, AppleSupport, etc.]**

---

## Quickstart (reproduce headline results in <15 min)

### 1. Setup (2 min)

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Get a free Groq API key at **https://console.groq.com** (no credit card),
then:

```bash
export GROQ_API_KEY="your-key-here"
```

### 2. Get the dataset (3-5 min)

Download `twcs.csv` from Kaggle:
**https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter**

Place it at `data/twcs.csv`. (Requires a free Kaggle account + the `kaggle`
CLI, or download manually from the browser.)

```bash
# Option A: Kaggle CLI (requires ~/.kaggle/kaggle.json credentials)
kaggle datasets download -d thoughtvector/customer-support-on-twitter -p data/ --unzip

# Option B: download manually from the Kaggle page above and place the
# extracted twcs.csv into data/
```

### 3. Pick a brand and build threads (1 min)

```bash
# See which brands have the most volume:
python3 src/data_prep.py --input data/twcs.csv

# Then build threads for your chosen brand (subsample is expected/encouraged
# per the assignment — we cap at 5000 threads by default):
python3 src/data_prep.py --input data/twcs.csv --brand AmazonHelp \
    --out data/threads.jsonl --max-threads 5000
```

### 4. Derive the intent taxonomy (2 min)

```bash
python3 src/taxonomy.py --threads data/threads.jsonl --out data/intent_clusters.json
```

This prints candidate clusters with top terms + sample messages. Open
`data/intent_clusters.json`, assign a short label to each cluster id, and
save the mapping as a plain list to `data/intent_labels.json`:

```json
["technical_issue", "billing_dispute", "plan_change_request", "general_inquiry"]
```

(See `report/DECISION_LOG.md` for how we approached naming clusters.)

**Troubleshooting: low silhouette score / one mega-cluster dominating.**
If you see a silhouette score under ~0.05 and one cluster holding most of
the messages, the script already strips `@mentions`/URLs and de-duplicates
exact-repeat messages to reduce this — but some brands' tweet text is
still noisy enough that clusters won't separate cleanly. Try:
- `--k 5` (or another explicit value) to override auto-selection
- `--k-min`/`--k-max` to search a different range
- Inspect `data/intent_clusters.json` — even a noisy clustering usually
  still surfaces a few clearly-readable clusters (e.g. "thanks/praise"
  messages) alongside a messier catch-all; it's fine to manually merge the
  catch-all into 2-3 labels based on skimming its sample messages instead
  of relying purely on the automatic cluster boundaries.

### 5. Build the golden evaluation set (5-10 min of your time to hand-label)

```bash
python3 eval/build_golden_set.py --threads data/threads.jsonl --n 200 \
    --out eval/golden_set.csv
```

Open `eval/golden_set.csv` and fill in the `gold_intent`,
`gold_escalate (TRUE/FALSE)`, `gold_escalate_reason`, and
`gold_reply_notes` columns by hand. This is the part that must be done by a
human (you) — see the assignment's requirement that you build this yourself.

### 6. Run the agent over the golden set (~2-5 min depending on API latency)

```bash
python3 eval/run_eval.py --golden eval/golden_set.csv --threads data/threads.jsonl \
    --intent-labels data/intent_labels.json
```

### 7. Run baselines + metrics (1 min)

```bash
python3 eval/baselines.py --golden eval/golden_set.csv
python3 eval/metrics.py --golden eval/golden_set.csv --predictions eval/predictions_agent.json --out eval/metrics_agent.json
python3 eval/metrics.py --golden eval/golden_set.csv --predictions eval/predictions_trivial.json --out eval/metrics_trivial.json
python3 eval/metrics.py --golden eval/golden_set.csv --predictions eval/predictions_simple.json --out eval/metrics_simple.json
```

### 8. Run the LLM-as-judge + human agreement check (2-3 min)

```bash
python3 eval/llm_judge.py --predictions eval/predictions_for_judge.json
```

To validate the judge, hand-score ~30-40 examples yourself on the same 1-5
scale into a CSV (`thread_id,human_overall_score`) and re-run with
`--human-scores-csv your_scores.csv` to get the agreement report.

---

## Repository structure

```
├── data/
│   ├── data_prep.py            # (see src/) load raw CSV, filter brand, build threads
│   ├── twcs.csv                 # NOT included — download per step 2 above
│   ├── threads.jsonl            # generated: reconstructed conversation threads
│   ├── intent_clusters.json     # generated: candidate clusters for labeling
│   ├── intent_labels.json       # YOU create this: final intent label list
│   └── make_synthetic_dev_data.py / synthetic_twcs_sample.csv
│       # ⚠️ SYNTHETIC data used only during offline development of this
│       # pipeline (no real dataset was available in the dev sandbox). Not
│       # used for the actual submission — see report/DECISION_LOG.md.
├── src/
│   ├── data_prep.py       # brand filtering + thread reconstruction
│   ├── taxonomy.py         # data-driven intent clustering
│   ├── retrieval.py         # TF-IDF grounding retrieval over resolved cases
│   ├── llm_client.py        # Groq API wrapper + MockLLM (offline dev only)
│   └── agent.py              # classify -> retrieve -> draft -> escalate pipeline
├── eval/
│   ├── build_golden_set.py  # stratified sampling for hand-labeling
│   ├── run_eval.py           # runs the agent over the golden set
│   ├── baselines.py           # trivial + simple-rule baselines
│   ├── metrics.py              # automated intent/escalation metrics
│   └── llm_judge.py             # LLM-as-judge + human-agreement check
├── report/
│   ├── REPORT.md              # the required written report
│   └── DECISION_LOG.md         # 10-15 non-obvious decisions + why
└── requirements.txt
```

## Design overview

1. **Threading** (`data_prep.py`): reconstructs customer↔brand conversations
   by following `response_tweet_id`/`in_response_to_tweet_id` chains, kept
   to threads that contain at least one customer message and one brand
   reply.
2. **Intent taxonomy** (`taxonomy.py`): TF-IDF + K-means clustering of
   customer messages, with silhouette-score-guided k selection, capped
   small. Cluster → label mapping is a human-in-the-loop step (you name the
   clusters), not fully automatic — see decision log for why.
3. **Retrieval grounding** (`retrieval.py`): TF-IDF cosine similarity over
   historically-resolved threads (approximated as: the brand's last message
   in a thread). Deliberately simple/fast/offline rather than a neural
   embedding model — see decision log.
4. **Agent pipeline** (`agent.py`): four independently-callable stages
   (classify → retrieve → draft → escalate-decide) rather than one giant
   prompt, so each stage can be evaluated and debugged independently.
5. **Evaluation**: automated metrics for the two label-based stages
   (intent, escalation), plus an LLM-as-judge for reply quality — validated
   against a human-labeled subset via Cohen's kappa, since raw agreement
   alone is misleading when scores cluster near the top of the scale.

## Known limitations (see REPORT.md for full failure analysis)

- Retrieval uses TF-IDF, not semantic embeddings — will miss
  paraphrased-but-semantically-similar past cases.
- "Resolved" is approximated as "brand's last message in the thread" — we
  don't verify the customer was actually satisfied (no explicit thank-you
  detection in v1).
- Intent taxonomy is brand-specific and won't transfer to another brand
  without re-running `taxonomy.py`.

## AI usage disclosure

AI assistance (Claude) was used to help design this pipeline's architecture
and generate/debug the initial implementation of each module. All code was
reviewed and tested (including against synthetic data, since the dev
sandbox had no internet access to the real dataset). See
`report/DECISION_LOG.md` for specifics on what was borrowed vs. original
reasoning, per the assignment's citation requirement.
