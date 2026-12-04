"""Optional: let an LLM write the explanation instead of the template.

Works with anything that speaks the OpenAI chat-completions format: OpenAI,
a local Ollama or vLLM server, or the Hugging Face router. The LLM is given the
structured findings only, not the text itself, and is told not to add claims of
its own. If the call fails, the meta-agent keeps the template.

    export TEXTSLEUTH_NARRATOR_URL=http://localhost:11434/v1   # e.g. Ollama
    export TEXTSLEUTH_NARRATOR_MODEL=llama3.1:8b
    export TEXTSLEUTH_NARRATOR_API_KEY=...                       # if the server needs one
"""

from __future__ import annotations

import json
import os

from textsleuth.types import Report

SYSTEM_PROMPT = (
    "You explain the output of an AI-text detector to a non-specialist. "
    "Use only the findings you are given. Do not invent evidence, do not claim "
    "certainty, and mention that a detector score is not proof. Four sentences at most."
)


class OpenAICompatibleNarrator:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 30):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> OpenAICompatibleNarrator | None:
        url, model = os.getenv("TEXTSLEUTH_NARRATOR_URL"), os.getenv("TEXTSLEUTH_NARRATOR_MODEL")
        if not url or not model:
            return None
        return cls(url, model, os.getenv("TEXTSLEUTH_NARRATOR_API_KEY"))

    def payload(self, report: Report) -> dict:
        facts = {
            "verdict": report.verdict,
            "probability_ai": report.probability,
            "thresholds": report.thresholds,
            "weights": report.weights,
            "disagreement": report.disagreement,
            "findings": [
                {
                    "agent": f.agent,
                    "p_ai": f.probability,
                    "reliability": f.reliability,
                    "evidence": f.evidence,
                    "skipped": f.skipped,
                }
                for f in report.findings
            ],
            "segments": [{"p_ai": s.probability, "preview": s.text[:120]} for s in report.segments],
        }
        return {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(facts)},
            ],
        }

    def narrate(self, report: Report) -> str:
        import httpx

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = httpx.post(
            f"{self.base_url}/chat/completions",
            json=self.payload(report),
            headers=headers,
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
