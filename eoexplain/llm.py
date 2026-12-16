
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .classify import Prediction
from .ontology import TYPE_KEYS, EOIntrospector


class LLMError(RuntimeError):
    pass


@dataclass
class LLMConfig:
    base_url: str
    model: str
    api_key: str | None = None
    timeout: float = 60.0

    @classmethod
    def from_env(cls) -> "LLMConfig | None":
        base, model = os.environ.get("EO_LLM_BASE_URL"), os.environ.get("EO_LLM_MODEL")
        if not base or not model:
            return None
        return cls(base.rstrip("/"), model, os.environ.get("EO_LLM_API_KEY") or None,
                   float(os.environ.get("EO_LLM_TIMEOUT", "60")))


class LLMClient:
    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def chat(self, system: str, user: str, max_tokens: int = 700) -> str:
        payload = {
            "model": self.config.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        request = urllib.request.Request(self.config.base_url + "/chat/completions",
                                         data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"] or ""
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc


def classification_prompt(eo: EOIntrospector) -> str:
    lines = [
        "You classify questions that users ask a clinical decision-support system about its recommendation.",
        "Assign each question to exactly one explanation type of the Explanation Ontology (EO).",
        "", "Explanation types:",
    ]
    for t in eo.types():
        description = t.short_description or t.definition or ""
        example = f' Example: "{t.examples[0]}"' if t.examples else ""
        lines.append(f"- {t.key}: {t.label}. {description}{example}")
    lines += ["", 'Answer with JSON only, in the form {"type": "<one of the keys above>"}.']
    return "\n".join(lines)


def parse_type(text: str) -> str | None:
    """Pull a valid type key out of a model reply; tolerate code fences and prose around the JSON."""
    for candidate in re.findall(r"\{[^{}]*\}", text, flags=re.S):
        try:
            value = json.loads(candidate).get("type")
        except (ValueError, AttributeError):
            continue
        if isinstance(value, str) and value.strip().lower() in TYPE_KEYS:
            return value.strip().lower()
    bare = text.strip().strip('"`. ').lower()
    return bare if bare in TYPE_KEYS else None


class LLMClassifier:
    name = "llm"

    def __init__(self, client: LLMClient, eo: EOIntrospector) -> None:
        self.client = client
        self.system = classification_prompt(eo)

    def predict(self, question: str) -> Prediction:
        try:
            reply = self.client.chat(self.system, f"Question: {question}", max_tokens=40)
        except LLMError as exc:
            return Prediction(None, 0.0, self.name, evidence=str(exc))
        key = parse_type(reply)
        if key is None:
            return Prediction(None, 0.0, self.name, evidence=f"unusable reply: {reply[:80]!r}")
        return Prediction(key, 1.0, self.name, {key: 1.0}, evidence="chosen by the language model")


_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def _normalise_number(token: str) -> str:
    """'7,020' -> '7020'; '3.0' -> '3'; '0.86' stays '0.86'."""
    token = token.replace(",", "")
    if "." in token:
        token = token.rstrip("0").rstrip(".")
    return token


def _numbers(text: str) -> set[str]:
    return {_normalise_number(n) for n in _NUM.findall(text)}


def ungrounded_numbers(candidate: str, source: str) -> list[str]:
    """Numbers that appear in the rewrite but nowhere in the retrieved facts."""
    return sorted(_numbers(candidate) - _numbers(source))


VERBALISE_SYSTEM = (
    "You rewrite explanations produced by a clinical decision-support prototype so that they read fluently. "
    "Use ONLY the facts given. Do not add medical facts, numbers, drug names or advice. Keep every number and "
    "every source reference exactly as given. Keep it under 220 words. Plain text, no markdown."
)


def verbalise(client: LLMClient, question: str, facts_text: str) -> tuple[str | None, str]:
    """Return (rewritten text or None, status). None means: keep the template text."""
    try:
        reply = client.chat(VERBALISE_SYSTEM, f"User question: {question}\n\nFacts to convey:\n{facts_text}").strip()
    except LLMError as exc:
        return None, f"template (LLM unavailable: {exc})"
    if len(reply) < 40:
        return None, "template (LLM reply too short)"
    bad = ungrounded_numbers(reply, facts_text + " " + question)
    if bad:
        return None, f"template (LLM rewrite rejected: it introduced numbers not in the retrieved facts: {', '.join(bad[:5])})"
    return reply, "llm (grounding check passed)"


def describe_config(config: LLMConfig | None) -> dict[str, Any]:
    if config is None:
        return {"configured": False}
    return {"configured": True, "model": config.model, "base_url": config.base_url}
