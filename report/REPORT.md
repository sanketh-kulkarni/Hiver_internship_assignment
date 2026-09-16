# Report — AI Support Agent for [BRAND NAME]

*Fill in the [bracketed] parts after running the pipeline on the real
dataset. Everything else is structural scaffolding — keep the section
headers, replace the guidance text with your actual findings.*

---

## 1. Problem framing

**What "good" means for this brand:**
[Write 3-5 sentences. Base this on what you actually saw in the data —
e.g. "For [BRAND], most inbound volume is outage reports and billing
disputes. A 'good' agent for this brand should prioritize fast, correctly
grounded acknowledgement of outages (customers mostly want to know it's
known and being fixed, not a novel diagnosis), and should be conservative
about auto-handling anything involving money, since [X]% of billing
threads in our sample involved a dispute over an amount, not just a
question."]

**What I chose not to build, and why:**
- [e.g. "No sentiment/emotion classifier separate from escalation — folded
  frustration signals directly into the escalation decision instead, since
  a separate emotion score with no downstream use would just be another
  unvalidated number in the report."]
- [e.g. "No support for images/media in tweets — [X]% of threads in the
  sample referenced a screenshot; out of scope given the time budget, and
  noted as a limitation."]
- [Add 2-4 more real scoping decisions]

## 2. Results vs. baselines

| Metric | Trivial baseline | Simple-rule baseline | Our agent |
|---|---|---|---|
| Intent accuracy | [ ] | [ ] | [ ] |
| Intent macro-F1 | [ ] | [ ] | [ ] |
| Escalation accuracy | [ ] | [ ] | [ ] |
| Escalation recall (catching true escalations) | [ ] | [ ] | [ ] |
| False auto-handles of should-escalate | [ ] | [ ] | [ ] |
| Judge score: grounded (avg /5) | n/a | n/a | [ ] |
| Judge score: relevant (avg /5) | n/a | n/a | [ ] |
| Judge score: tone (avg /5) | n/a | n/a | [ ] |
| Judge score: actionable (avg /5) | n/a | n/a | [ ] |

*(Generate these by running `eval/metrics.py` against
`predictions_trivial.json`, `predictions_simple.json`, and
`predictions_agent.json`, plus `eval/llm_judge.py` for the judge rows.)*

[1-2 paragraphs interpreting the table — where does the agent actually earn
its complexity vs. the simple baseline, and where does it not?]

## 3. Failure analysis — top 5 failure modes

For each: 1-2 real examples (thread_id + text) + your hypothesis for why it happens.

1. **[Failure mode name, e.g. "Ungrounded reply on rare intents"]**
   - Example: thread [ID] — [what happened]
   - Hypothesis: [why — e.g. "retrieval found no close TF-IDF match because
     the customer used unusual phrasing, so the draft prompt had no real
     grounding and the LLM filled in a plausible-sounding but unverified
     resolution."]

2. **[Failure mode 2]**
   - Example: ...
   - Hypothesis: ...

3. **[Failure mode 3]**
   - Example: ...
   - Hypothesis: ...

4. **[Failure mode 4]**
   - Example: ...
   - Hypothesis: ...

5. **[Failure mode 5]**
   - Example: ...
   - Hypothesis: ...

## 4. What is misleading about my headline number?

*(Mandatory section — be genuinely self-critical here, this is what
signals real rigor to the reviewer.)*

[Write 3-5 honest caveats. Real candidates based on this pipeline's design:]

- **Golden set size and sampling bias**: [X] examples is enough for a
  directional read, not a tight confidence interval — a single-digit swing
  in correct/incorrect on escalation recall changes the headline number by
  several points given the small N.
- **"Resolved" is approximated, not verified**: retrieval grounding is
  built on "brand's last message in a thread," which doesn't confirm the
  customer was actually satisfied — some fraction of "resolved" examples
  the agent learned from may not have actually resolved the issue.
- **Judge-human agreement**: [state your actual Cohen's kappa here and
  what it implies] — e.g. "kappa of [X] means judge scores should be read
  as a rough signal, not ground truth, which means the 'reply quality'
  numbers in the results table are softer than the intent/escalation
  numbers."
- **Single-brand result**: everything here is tuned to [BRAND]'s specific
  patterns (taxonomy, retrieval corpus) — these numbers say nothing about
  how this would perform on a different brand without rebuilding the
  taxonomy and retrieval index.
- **Subsampled data**: per the assignment's own instructions, this ran on
  a subsample, not the full 3M-tweet dataset — rare intents may be
  under-represented in both the training-adjacent retrieval corpus and the
  golden set itself.

## 5. What I'd do next with one more week

1. [e.g. "Swap TF-IDF retrieval for a proper sentence embedding model
   (e.g. all-MiniLM) — would directly address the paraphrase-matching gap
   noted in failure mode #X."]
2. [e.g. "Build a real 'resolved' detector (thank-you/closure language in
   the customer's final message) instead of approximating with 'brand's
   last message.'"]
3. [e.g. "Expand the golden set to 400-500 examples and get a second human
   labeler for a subset, to also report inter-annotator agreement on the
   gold labels themselves, not just judge-vs-human."]
4. [Add 2-3 more real next steps]

## 6. Decision log

See [`DECISION_LOG.md`](./DECISION_LOG.md) for the full list of 15
non-obvious decisions made during development.

---

## Appendix: reproduction

See main [`README.md`](../README.md) for exact commands. Headline numbers
in this report were produced by:

```bash
python3 src/data_prep.py --input data/twcs.csv --brand [BRAND] --out data/threads.jsonl --max-threads 5000
python3 src/taxonomy.py --threads data/threads.jsonl
# [hand-label intent clusters into data/intent_labels.json]
python3 eval/build_golden_set.py --threads data/threads.jsonl --n [N] --out eval/golden_set.csv
# [hand-label eval/golden_set.csv]
python3 eval/run_eval.py --golden eval/golden_set.csv --threads data/threads.jsonl --intent-labels data/intent_labels.json
python3 eval/baselines.py --golden eval/golden_set.csv
python3 eval/metrics.py --golden eval/golden_set.csv --predictions eval/predictions_agent.json --out eval/metrics_agent.json
python3 eval/llm_judge.py --predictions eval/predictions_for_judge.json --human-scores-csv [your hand-scored subset]
```
