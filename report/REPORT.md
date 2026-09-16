Report — AI Support Agent for American Airlines (@AmericanAir)

Fill in the [bracketed] parts after running the pipeline on the real dataset. Everything else is structural scaffolding — keep the section headers, replace the guidance text with your actual findings.

## 1. Problem framing

**What "good" means for this brand:**

Across the golden set, inbound volume splits into five recurring intents — poor_service_complaint, flight_delay_disruption, loyalty_billing_issue, general_inquiry, and positive_feedback — plus a long tail that the original five-way taxonomy couldn't hold without distortion (baggage, lost items, safety/regulatory questions, and non-customer or non-actionable noise). A "good" agent for @AmericanAir should be conservative about auto-closing anything tied to an active disruption (delay, misconnect, cancellation) or money (fare disputes, fee waivers), since those are the cases where a wrong or generic reply is worse than a slower correct one. It should be fast and low-friction on the high-volume, low-risk cases — positive feedback, routine policy questions — where a templated acknowledgment is genuinely sufficient. It should never attempt to resolve safety, regulatory, or discrimination-adjacent complaints inline; those need to route to a human process regardless of how confident the model is in a plausible-sounding reply.

**What I chose not to build, and why:**

- No separate sentiment/emotion classifier — frustration signals were folded directly into the escalation decision instead. A standalone emotion score with no downstream action attached would just be another unvalidated number in the report.
- No handling of embedded images/screenshots, even though several threads in the sample (e.g. broken IFE screens, boarding pass discrepancies) reference an attached photo as load-bearing context. Out of scope given the time budget; flagged as a limitation in Section 4.
- No automatic language detection/routing at first, despite two Spanish-language complaints turning up in the sample (one a serious discrimination allegation) — added a `language` field to the golden set retroactively rather than building full multilingual drafting, since the sample size didn't justify a dedicated pipeline yet.
- No dedicated PII-redaction step — two threads in the sample contained a live phone number and a PNR posted publicly. Handled as a boolean `contains_pii` flag with a fixed rule ("route to DM, do not echo the PII in any drafted reply") rather than a general redaction model, since the failure mode is narrow and the fix doesn't need ML.
- [Add 1-2 more real scoping decisions specific to your pipeline, e.g. retrieval method chosen, whether you built confidence thresholds, whether you did per-thread vs per-tweet classification]

## 2. Results vs. baselines

**TODO — do not fill with estimated numbers.** Generate this table by running:

```
python3 eval/baselines.py --golden eval/golden_set.csv
python3 eval/metrics.py --golden eval/golden_set.csv --predictions eval/predictions_agent.json --out eval/metrics_agent.json
python3 eval/llm_judge.py --predictions eval/predictions_for_judge.json --human-scores-csv [your hand-scored subset]
```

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

[1-2 paragraphs interpreting the table once populated. Worth specifically checking: does the agent's escalation recall meaningfully beat the simple-rule baseline on the PII and safety/regulatory rows identified below — those are the cases where a keyword rule alone (e.g. "fraud", "manager", "45 minutes" as in the current MockLLM heuristic) will likely miss things like a lithium-battery quantity question or an employment-verification request, which don't contain any obviously escalation-flavored words but need to be caught anyway.]

## 3. Failure analysis — top 5 failure modes

**1. Intent labels that depend on thread context the model can't see**

Example: thread 309630 ("That really sucks 😕") is labeled poor_service_complaint/baggage-related, but nothing about baggage appears in the tweet text itself — the context lives in the parent tweet of the thread. Thread 372985 ("@AmericanAir the flight AA 94") has no request at all, just a flight number.
Hypothesis: a per-tweet classifier working on `customer_message` alone will systematically misclassify or default to general_inquiry on any reply-fragment, because the actual intent signal is in a prior turn of the conversation that isn't in the row. This is a labeling/data problem more than a model problem — worth pulling full thread context into golden-set rows rather than isolated tweets, or adding a dedicated `insufficient_context` intent so the model has a correct "I can't tell, ask a clarifying question" output instead of guessing.

**2. Taxonomy collapse on baggage and lost-item cases**

Example: thread 243661 (misplaced bag) and thread 175587 (laptop left in seatback pocket) both got forced into poor_service_complaint under the original 5-class taxonomy, alongside completely different complaint types like crew-conduct allegations or seat comfort.
Hypothesis: baggage and lost-item cases have a distinct, mechanical resolution path (claim number → tracing system / lost-item portal) that has nothing to do with the emotional-complaint-handling logic the rest of poor_service_complaint needs. Collapsing them loses the routing signal that would let the agent give a genuinely useful next step instead of a generic apology.

**3. Regulatory/safety questions answered as if they were routine policy FAQs**

Example: thread 255655 asks whether a 176Wh lithium battery is too big for carry-on. This looks superficially like thread 255701 (umbrella carry-on question) — same shape, same "policy lookup" framing — but a wrong answer here has real safety consequences, since 176Wh is above the common 100Wh carry-on-without-approval threshold.
Hypothesis: a retrieval-grounded drafting step trained mostly on routine FAQ-style resolutions will pattern-match this to the easy carry-on-policy cluster and answer confidently, without recognizing that battery watt-hour and quantity limits are a DG (dangerous goods) question that needs a specialist, not a TF-IDF-nearest-neighbor answer.

**4. PII in the customer's own message treated as ordinary content**

Example: thread 44595 posts a phone number directly in the tweet; thread 67923 posts a PNR.
Hypothesis: without an explicit PII flag, a drafted reply risks echoing the number/PNR back in a public-facing draft (e.g. "we'll call you at 314.952.7769") or simply failing to flag that the tweet itself should be taken down. This is a case where the failure isn't in classification accuracy at all — the intent label might be perfectly correct — but the downstream action is wrong regardless of how the intent was classified.

**5. Multi-turn/repeat-complaint threads get treated as first-contact**

Example: thread 155479 ("3rd time this year"), thread 169817 ("fourth try is the charm"), thread 94200 ("on a roll with the awful experience").
Hypothesis: without conversation history or customer-history lookup, the agent has no way to know this is a repeat pattern, so it drafts a first-contact apology when the appropriate reply should acknowledge the recurrence and escalate proactively rather than reset to a standard templated tone. This under-escalates relative to what a human agent with full history would do.

## 4. What is misleading about my headline number?

- **Golden set size and sampling bias:** the hand-labeled set built across this process sits at roughly 80 examples. That's enough for a directional read, not a tight confidence interval — a single-digit swing in correct/incorrect on escalation recall changes the headline number by several points given the small N, and rare-but-serious classes (discrimination allegation, dangerous-goods question, employment-verification request) each appear exactly once, so any per-class metric on them is not statistically meaningful, only illustrative.
- **"Resolved" is approximated, not verified:** if retrieval grounding is built on "brand's last message in a thread," that doesn't confirm the customer was actually satisfied — some fraction of "resolved" examples the agent learned from may not have actually resolved the issue (see thread 303283, where "staff showed up" was inferred from thread resolution rather than stated outcome data).
- **Judge–human agreement:** [state your actual Cohen's kappa here once you've hand-scored a subset and run llm_judge.py — do not estimate this] — a low kappa means judge scores should be read as a rough signal, not ground truth, which means the reply-quality numbers in the results table are softer than the intent/escalation numbers.
- **Taxonomy is still evolving mid-analysis:** several classes (`baggage_issue`, `lost_item`, `regulatory_safety`, `non_actionable`, `insufficient_context`) were added during golden-set construction itself, in response to real rows that didn't fit the original five. Any accuracy number computed against an earlier version of the taxonomy is not directly comparable to one computed after these additions — the "true" label set changed underneath the eval.
- **Single-brand result:** everything here is tuned to American Airlines' specific patterns (taxonomy, retrieval corpus, PII/safety edge cases observed) — these numbers say nothing about how this would perform on a different brand without rebuilding the taxonomy and retrieval index.
- **Subsampled data:** per the assignment's own instructions, this ran on a subsample, not the full multi-million-tweet dataset — rare intents (dangerous goods, discrimination allegations, employment-verification requests) may be under-represented in both the retrieval corpus and the golden set itself, meaning the agent has seen very few or zero similar examples to ground a reply on.

## 5. What I'd do next with one more week

- Swap TF-IDF retrieval for a proper sentence embedding model (e.g. all-MiniLM) — would directly address the paraphrase-matching gap in failure mode #1, where fragment tweets and context-dependent messages have no lexical overlap with their actual resolution.
- Build a real "resolved" detector (thank-you/closure language in the customer's final message) instead of approximating with "brand's last message," to make the retrieval-grounding corpus more trustworthy.
- Add conversation-history lookup so repeat-complaint threads (failure mode #5) can be detected and escalated proactively rather than treated as first contact.
- Add the `contains_pii` and `language` fields as first-class pipeline outputs rather than golden-set-only annotations, so the same detection runs at inference time, not just at eval time.
- Expand the golden set to 400-500 examples with a second human labeler for a subset, to also report inter-annotator agreement on the gold labels themselves, not just judge-vs-human — this would also finally give the single-occurrence rare classes (discrimination, DG, employment-verification) enough support to report a real metric rather than an anecdote.
- [Add 1-2 more next steps specific to your actual pipeline — e.g. confidence thresholding, human-in-the-loop routing UI, multilingual drafting]

## 6. Decision log

See DECISION_LOG.md for the full list of 15 non-obvious decisions made during development.

## Appendix: reproduction

See main README.md for exact commands. Headline numbers in this report were produced by:

```
python3 src/data_prep.py --input data/twcs.csv --brand AmericanAir --out data/threads.jsonl --max-threads 5000
python3 src/taxonomy.py --threads data/threads.jsonl
# hand-labeled intent clusters into data/intent_labels.json
python3 eval/build_golden_set.py --threads data/threads.jsonl --n [N] --out eval/golden_set.csv
# hand-labeled eval/golden_set.csv
python3 eval/run_eval.py --golden eval/golden_set.csv --threads data/threads.jsonl --intent-labels data/intent_labels.json
python3 eval/baselines.py --golden eval/golden_set.csv
python3 eval/metrics.py --golden eval/golden_set.csv --predictions eval/predictions_agent.json --out eval/metrics_agent.json
python3 eval/llm_judge.py --predictions eval/predictions_for_judge.json --human-scores-csv [your hand-scored subset]
```
