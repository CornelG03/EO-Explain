"""Extracting the parameters of a user question.

Besides its explanation type, a question may carry parameters that the
generator needs - EO models them as question parameters (eo1:Parameter):

* the drug classes named in a contrastive question ("why not a sulfonylurea?"),
* the altered inputs of a counterfactual question ("what if the eGFR were 25?"),
* the focus of a scientific question (trial evidence or biological mechanism).

The vocabulary (drug names, synonyms, feature names) is read from the knowledge
graph; only the linguistic patterns for negation and comparison live here.
"""
from __future__ import annotations

import re
from typing import Any

from .recommender import Recommender

_NEG_BEFORE = re.compile(
    r"\b(no|not|never|without|absent|absence of|free of|n't|didn't|doesn't|wasn't|weren't|isn't|hadn't)\b[^,.;?]{0,28}$")
_NEG_AFTER = re.compile(
    r"^[^,.;?]{0,6}\b(?:(?:is|was|were|are|had been)\s+)?(absent|not present|not there|not a (?:concern|problem|factor|issue)"
    r"|not an issue|no longer|ruled out|resolved|gone)\b")
_NUMBER = r"(\d+(?:\.\d+)?)"
_BELOW = r"(below|under|less than|lower than|beneath|<)"
_ABOVE = r"(above|over|more than|greater than|higher than|exceeding|>)"
_AFTER_VALUE = re.compile(
    r"^[^,.;?]{0,22}?\b(?:(?P<below>" + _BELOW[1:-1] + r")|(?P<above>" + _ABOVE[1:-1] + r"))?\s*(?P<num>\d+(?:\.\d+)?)")
_MECHANISM = re.compile(r"\b(mechanism|biolog\w+|physiolog\w+|pharmacolog\w+|pathway|mode of action|how does\b.*\bwork)")

_STEP = {"egfr": 1.0, "age": 1.0, "bmi": 1.0, "a1c": 0.1}
_RANGE = {"egfr": (5, 130), "age": (18, 100), "bmi": (15, 60), "a1c": (4.5, 16.0)}


def _terms_pattern(terms: list[str]) -> re.Pattern[str]:
    ordered = sorted({t.lower() for t in terms if t}, key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(t) for t in ordered) + r")(?![a-z0-9])")


class QuestionParser:
    def __init__(self, recommender: Recommender) -> None:
        self.recommender = recommender
        self._drug_terms: list[tuple[str, str]] = []
        for code, drug in recommender.drugs.items():
            for term in {drug.label, *drug.alt_labels, *drug.member_drugs}:
                self._drug_terms.append((term.lower(), code))
        self._drug_terms.sort(key=lambda tc: -len(tc[0]))
        self._feature_patterns = {
            key: _terms_pattern([f.label, *f.alt_labels]) for key, f in recommender.features.items()
        }

    # ------------------------------------------------------------------ drugs
    def drugs(self, text: str) -> list[str]:
        """Drug-class codes in order of first mention (longest term wins on overlap)."""
        low = text.lower()
        taken: list[tuple[int, int, str]] = []
        for term, code in self._drug_terms:
            for m in re.finditer(r"(?<![a-z0-9])" + re.escape(term) + r"s?(?![a-z0-9])", low):
                if not any(m.start() < e and s < m.end() for s, e, _ in taken):
                    taken.append((m.start(), m.end(), code))
        ordered: list[str] = []
        for _, _, code in sorted(taken):
            if code not in ordered:
                ordered.append(code)
        return ordered

    # ---------------------------------------------------------------- focus
    def focus(self, text: str) -> str | None:
        return "mechanism" if _MECHANISM.search(text.lower()) else None

    # -------------------------------------------------------------- changes
    @staticmethod
    def _negated(low: str, start: int, end: int) -> bool:
        return bool(_NEG_BEFORE.search(low[:start]) or _NEG_AFTER.search(low[end:]))

    @staticmethod
    def _clamp(key: str, value: float) -> float:
        lo, hi = _RANGE[key]
        value = min(hi, max(lo, value))
        return round(value, 1) if key in ("a1c", "bmi") else float(int(round(value)))

    def _numeric(self, key: str, low: str, current: float) -> float | None:
        if key == "age":
            m = re.search(_NUMBER + r"\s*(?:-| )?(?:years?|yrs?)(?:-| )?old\b", low) or re.search(
                r"\b(?:aged?|age (?:of|were|was|is))\s*" + _NUMBER, low)
            if m:
                return self._clamp(key, float(m.group(1)))
            if re.search(r"\b(older|elderly)\b", low):
                return self._clamp(key, max(current + 10, 80))
            if re.search(r"\byounger\b", low):
                return self._clamp(key, current - 15)
            return None
        mention = self._feature_patterns[key].search(low)
        if not mention:
            if key == "bmi":
                m = re.search(r"\b(obese|obesity)\b", low)
                if m:
                    return 24.0 if self._negated(low, m.start(), m.end()) else self._clamp(key, max(current, 35))
                if re.search(r"\b(normal weight|not overweight|lost weight|lean)\b", low):
                    return 24.0
            return None
        tail = low[mention.end():]
        m = _AFTER_VALUE.search(tail)
        if m:
            value = float(m.group("num"))
            if m.group("below"):
                value -= _STEP[key]
            elif m.group("above"):
                value += _STEP[key]
            return self._clamp(key, value)
        window = low[max(0, mention.start() - 30): mention.end() + 40]
        if re.search(r"\b(normal|healthy|preserved|fine|at goal|at target|on target|well controlled)\b", window):
            return {"egfr": 90.0, "a1c": 6.8, "bmi": 24.0}[key]
        if re.search(r"\b(higher|rose|rises|increased|went up|worse(?:ned)?|poorer)\b", window):
            if key == "egfr":           # "worse kidney function" means a LOWER eGFR
                worse = re.search(r"\b(worse(?:ned)?|poorer)\b", window)
                return self._clamp(key, current - 25 if worse else current + 25)
            return self._clamp(key, current + (2.5 if key == "a1c" else 6))
        if re.search(r"\b(lower|dropped|fell|declined|decreased|reduced|impaired|went down|better|improved)\b", window):
            if key == "egfr":
                better = re.search(r"\b(better|improved)\b", window)
                return self._clamp(key, current + 25 if better else current - 25)
            return self._clamp(key, current - (1.5 if key == "a1c" else 6))
        return None

    def changes(self, text: str, features: dict[str, Any]) -> dict[str, Any]:
        """Altered inputs named in a what-if question, as {feature key: new value}."""
        low = text.lower().replace("’", "'")
        found: dict[str, Any] = {}
        for key in ("age", "a1c", "egfr", "bmi"):
            value = self._numeric(key, low, float(features[key]))
            if value is not None:
                found[key] = value
        for key, feature in self.recommender.features.items():
            if feature.value_type != "boolean" or key == "ckd":
                continue
            m = self._feature_patterns[key].search(low)
            if m:
                found[key] = not self._negated(low, m.start(), m.end())
        # polarity-reversing phrasings for the person-centred factors
        if re.search(r"\b(can(?:no|')t|cannot|could not|couldn't|unable to) afford\b", low):
            found["costSensitive"] = True
        elif re.search(r"\b(can|could) afford\b", low):
            found["costSensitive"] = False
        if re.search(r"\b(did(?: not|n't) mind|accept(?:s|ed)?|open to|fine with|happy with|prefer(?:s|red)?) (?:the )?injections?\b", low):
            found["prefersOral"] = False
        if re.search(r"\b(did(?: not|n't)|does(?: not|n't)) live alone\b|\blived? with (?:family|a partner|someone)\b", low):
            found["hypoglycemiaConcern"] = False
        # chronic kidney disease is derived, so translate it into its inputs
        m = self._feature_patterns["ckd"].search(low)
        if m and "egfr" not in found:
            if self._negated(low, m.start(), m.end()):
                found["egfr"] = max(float(features["egfr"]), 90.0)
                found["albuminuria"] = False
            else:
                found["egfr"] = min(float(features["egfr"]), 45.0)
        return found
