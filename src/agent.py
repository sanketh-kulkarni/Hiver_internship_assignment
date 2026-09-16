"""
agent.py — The actual support agent pipeline:

    classify_intent()        -> one of your derived intent labels
    retrieve_grounding()     -> similar historically-resolved cases (retrieval.py)
    draft_reply()            -> LLM reply, grounded in retrieved cases
    decide_escalation()      -> auto-handle vs escalate, WITH a stated reason

Each stage is a separate function (not one giant prompt) on purpose: it
lets us evaluate each stage independently (see eval/metrics.py), and lets
the failure analysis in the report point to a specific stage rather than
"the agent was wrong" in general.
"""

import json
from dataclasses import dataclass, field

from llm_client import get_llm_client
from retrieval import RetrievalIndex


CLASSIFY_SYSTEM_PROMPT = """You are an intent classifier for customer support \
tweets directed at a brand. Classify the customer's message into EXACTLY ONE \
of the following intents:

{intent_list}

Respond in JSON: {{"intent": "<one of the labels above>", "confidence": <0-1 float>}}
If nothing fits well, use "general_inquiry"."""


ESCALATION_SYSTEM_PROMPT = """You are deciding whether a customer support \
message should be AUTO-HANDLED by an AI agent or ESCALATED to a human agent.

Escalate if ANY of these are true:
- The customer expresses strong frustration, threatens to churn, or has an \
unresolved issue mentioned multiple times.
- The message involves money/fraud/legal/safety concerns.
- The intent is ambiguous or not confidently classified.
- A similar past case in the provided context was ALSO escalated or took \
multiple back-and-forth turns to resolve.

Respond in JSON: {{"escalate": true/false, "reason": "<one sentence, specific to this message>"}}"""


DRAFT_SYSTEM_PROMPT = """You are drafting a customer support reply on behalf \
of a brand, on Twitter. You are given the customer's message, the detected \
intent, and 1-3 similar past cases showing how this brand has resolved \
similar issues before.

Rules:
- Match the brand's tone and typical resolution pattern from the examples.
- Keep it under 280 characters (Twitter constraint).
- Be specific to THIS customer's message, don't just copy a past reply.
- If the past examples ask the customer to DM account details, do the same \
where appropriate — that's this brand's established pattern.

Respond with ONLY the reply text, no preamble."""


@dataclass
class AgentResult:
    customer_message: str
    intent: str
    intent_confidence: float
    retrieved_cases: list = field(default_factory=list)
    draft_reply: str = ""
    escalate: bool = False
    escalation_reason: str = ""


class SupportAgent:
    def __init__(self, threads_path: str, intent_labels: list[str], llm=None):
        self.retrieval_index = RetrievalIndex(threads_path)
        self.intent_labels = intent_labels
        self.llm = llm or get_llm_client()

    def classify_intent(self, message: str) -> tuple[str, float]:
        prompt = CLASSIFY_SYSTEM_PROMPT.format(
            intent_list="\n".join(f"- {lbl}" for lbl in self.intent_labels)
        )
        raw = self.llm.chat(prompt, message, json_mode=True)
        try:
            parsed = json.loads(raw)
            intent = parsed.get("intent", "general_inquiry")
            confidence = float(parsed.get("confidence", 0.5))
        except (json.JSONDecodeError, TypeError, ValueError):
            # LLM didn't return valid JSON — fall back safely rather than crash.
            intent, confidence = "general_inquiry", 0.0
        if intent not in self.intent_labels:
            intent = "general_inquiry"
        return intent, confidence

    def retrieve_grounding(self, message: str, top_k: int = 3):
        return self.retrieval_index.retrieve_similar(message, top_k=top_k)

    def draft_reply(self, message: str, intent: str, retrieved_cases: list) -> str:
        context_block = "\n\n".join(
            f"Past case (similarity {c['similarity']:.2f}):\n"
            f"  Customer: {c['customer_text']}\n"
            f"  Brand resolved with: {c['brand_resolution_text']}"
            for c in retrieved_cases
        ) or "No similar past cases found."

        user_prompt = (
            f"Customer message: {message}\n"
            f"Detected intent: {intent}\n\n"
            f"Similar past cases:\n{context_block}"
        )
        return self.llm.chat(DRAFT_SYSTEM_PROMPT, user_prompt).strip()

    def decide_escalation(self, message: str, intent: str,
                           retrieved_cases: list, confidence: float) -> tuple[bool, str]:
        context_block = "\n".join(
            f"- similarity {c['similarity']:.2f}: {c['customer_text'][:80]}"
            for c in retrieved_cases
        ) or "No similar past cases found."

        user_prompt = (
            f"Customer message: {message}\n"
            f"Detected intent: {intent} (confidence {confidence:.2f})\n"
            f"Similar past cases:\n{context_block}"
        )
        raw = self.llm.chat(ESCALATION_SYSTEM_PROMPT, user_prompt, json_mode=True)
        try:
            parsed = json.loads(raw)
            escalate = bool(parsed.get("escalate", False))
            reason = parsed.get("reason", "")
        except (json.JSONDecodeError, TypeError):
            # Fail safe: if we can't parse the decision, escalate to a human
            # rather than silently auto-handling — see decision log.
            escalate, reason = True, "Could not parse escalation decision — failing safe to human review."
        return escalate, reason

    def handle(self, message: str) -> AgentResult:
        intent, confidence = self.classify_intent(message)
        retrieved = self.retrieve_grounding(message)
        reply = self.draft_reply(message, intent, retrieved)
        escalate, reason = self.decide_escalation(message, intent, retrieved, confidence)
        return AgentResult(
            customer_message=message,
            intent=intent,
            intent_confidence=confidence,
            retrieved_cases=retrieved,
            draft_reply=reply,
            escalate=escalate,
            escalation_reason=reason,
        )


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", required=True)
    ap.add_argument("--intent-labels", required=True,
                     help="Path to JSON list of intent label strings, e.g. "
                          '["billing_dispute","technical_issue","general_inquiry"]')
    ap.add_argument("--message", required=True)
    ap.add_argument("--mock", action="store_true",
                     help="Force MockLLM even if GROQ_API_KEY is set (for offline testing)")
    args = ap.parse_args()

    with open(args.intent_labels, encoding="utf-8") as f:
        labels = json.load(f)

    llm = get_llm_client(prefer_mock=args.mock)
    agent = SupportAgent(args.threads, labels, llm=llm)
    result = agent.handle(args.message)

    print(json.dumps({
        "customer_message": result.customer_message,
        "intent": result.intent,
        "intent_confidence": result.intent_confidence,
        "num_retrieved_cases": len(result.retrieved_cases),
        "draft_reply": result.draft_reply,
        "escalate": result.escalate,
        "escalation_reason": result.escalation_reason,
    }, indent=2))
