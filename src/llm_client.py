"""
llm_client.py — thin wrapper around the Groq API (OpenAI-compatible chat
completion format), with a MockLLM fallback so the rest of the pipeline can
be developed/tested without network access or an API key.

Get a free key at https://console.groq.com (no credit card required).
Set it as an environment variable before running anything for real:

    export GROQ_API_KEY="your-key-here"

Model suggestion: "llama-3.3-70b-versatile" — strong enough for
classification, grounded drafting, and judging; fast and free-tier friendly.
"""

import os
import json
import time
import requests


GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
# NOTE: Groq periodically deprecates free-tier models. As of writing,
# llama-3.3-70b-versatile and llama-3.1-8b-instant were deprecated on the
# free/developer tier (June 2026) in favor of openai/gpt-oss-120b. If you
# get a 404 from the API call, check https://console.groq.com/docs/models
# for the current list and update DEFAULT_MODEL below.
DEFAULT_MODEL = "openai/gpt-oss-120b"


class LLMError(Exception):
    pass


class GroqClient:
    def __init__(self, api_key: str = None, model: str = DEFAULT_MODEL,
                 temperature: float = 0.2, max_retries: int = 3):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise LLMError(
                "No GROQ_API_KEY found. Set it via `export GROQ_API_KEY=...` "
                "or pass api_key= explicitly. Get a free key at "
                "https://console.groq.com"
            )
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries

    def chat(self, system: str, user: str, json_mode: bool = False) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_err = None
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(GROQ_API_URL, headers=headers,
                                      json=payload, timeout=30)
                if resp.status_code == 404:
                    raise LLMError(
                        f"Groq returned 404 for model '{self.model}'. This "
                        f"usually means the model name is outdated/deprecated. "
                        f"Check https://console.groq.com/docs/models for the "
                        f"current list and update DEFAULT_MODEL in llm_client.py."
                    )
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            except LLMError:
                raise  # don't retry on a clear "bad model name" error
            except Exception as e:  # noqa: BLE001 - want to retry on anything transient
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise LLMError(f"Groq API call failed after {self.max_retries} attempts: {last_err}")


class MockLLM:
    """
    Deterministic, rule-based stand-in for offline development ONLY.
    Lets every downstream script (agent.py, eval harness) be written and
    unit-tested without a real API key or network access. Swap for
    GroqClient() when running for real — see README.
    """

    def __init__(self, **kwargs):
        pass

    def chat(self, system: str, user: str, json_mode: bool = False) -> str:
        # Extremely naive heuristics, only good enough to exercise code paths.
        text = user.lower()
        if "classify" in system.lower():
            if any(w in text for w in ["down", "outage", "disconnect", "crash"]):
                intent = "technical_issue"
            elif any(w in text for w in ["charge", "bill", "refund", "fraud"]):
                intent = "billing_dispute"
            elif any(w in text for w in ["cancel", "upgrade", "discount", "plan"]):
                intent = "plan_change_request"
            else:
                intent = "general_inquiry"
            if json_mode:
                return json.dumps({"intent": intent, "confidence": 0.55})
            return intent

        if "judge" in system.lower() or "evaluating a draft" in system.lower():
            # crude heuristic: longer, non-mock-looking replies score higher
            is_mock_reply = "[mock reply]" in text
            base = 2 if is_mock_reply else 4
            if json_mode:
                return json.dumps({
                    "grounded": base, "relevant": base, "tone": base,
                    "actionable": base,
                    "rationale": "Mock judge heuristic based on reply specificity.",
                })
            return str(base)

        if "escalat" in system.lower():
            escalate = any(w in text for w in ["fraud", "10 years", "manager", "45 minutes"])
            if json_mode:
                return json.dumps({
                    "escalate": escalate,
                    "reason": "High-frustration or fraud keywords detected (mock heuristic)."
                    if escalate else "Routine request, no escalation signals (mock heuristic).",
                })
            return "ESCALATE" if escalate else "AUTO_HANDLE"

        # default: pretend to draft a reply
        return ("[MOCK REPLY] Thanks for reaching out — we're looking into "
                "this for you and will follow up shortly.")


def get_llm_client(prefer_mock: bool = False):
    """Convenience factory: use MockLLM if no API key is set (or if
    explicitly requested), otherwise use the real Groq client."""
    if prefer_mock or not os.environ.get("GROQ_API_KEY"):
        print("[llm_client] No GROQ_API_KEY set — using MockLLM "
              "(offline dev mode). Set GROQ_API_KEY for real runs.")
        return MockLLM()
    return GroqClient()
