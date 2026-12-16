
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .kg import KnowledgeBase
from .ontology import TYPE_KEYS, EOIntrospector


@dataclass
class Prediction:
    type_key: str | None
    confidence: float
    strategy: str
    scores: dict[str, float] = field(default_factory=dict)
    evidence: str | None = None          # matched cue / nearest prototype

    def top(self, n: int = 3) -> list[tuple[str, float]]:
        return sorted(self.scores.items(), key=lambda kv: -kv[1])[:n]

    def as_dict(self) -> dict[str, Any]:
        return {"type": self.type_key, "confidence": round(self.confidence, 3), "strategy": self.strategy,
                "evidence": self.evidence, "top": [{"type": k, "score": round(v, 3)} for k, v in self.top()]}


# --------------------------------------------------------------------------- rules
# (type, weight, pattern).  A pattern contributes weight x min(2, number of distinct matches).
_RULES: list[tuple[str, float, str]] = [
    ("responsibility", 5, r"^\s*(who|whom|whose)\b"),
    ("responsibility", 5, r"\b(responsib\w+|accountab\w+|liab\w+|in charge|human review|developed by|maintain\w*)\b"),
    ("fairness", 5, r"\b(bias(ed)?|fair(ly|ness)?|unfair\w*|discriminat\w+|equal(ly)?|equit\w+|gender)\b"),
    ("fairness", 2, r"\b(patient )?groups\b"),
    ("counterfactual", 5, r"\bwhat if\b"),
    ("counterfactual", 5, r"\b(suppose|supposing|imagine|assuming|hypothetically)\b"),
    ("counterfactual", 4, r"\bif\b[^?.;]*\b(were|was|had|did not|didn't|weren't|wasn't|preferred)\b"),
    ("counterfactual", 3, r"\bwould\b[^?.;]*\b(still|change|differ|be different)\b"),
    ("contrastive", 5, r"\b(rather than|instead of|as opposed to|versus|vs\.?|compared (to|with))\b"),
    ("contrastive", 5, r"\bwhy (not|wasn't|isn't|didn't|weren't|was not|is not|did not)\b"),
    ("contrastive", 4, r"\bwhy\b[^?.;]*\b(and|but) not\b"),
    ("contrastive", 4, r"\bwhy\b[^?.;]*\b(over|above|better than|worse than)\b"),
    ("contrastive", 3, r"\b(better|worse) than\b"),
    ("simulation_based", 5, r"\b(simulat\w+|forecast\w*|predict\w*|projected?|projection)\b"),
    ("simulation_based", 5, r"\b(can|could) you model\b|\bmodel the patient\b"),
    ("simulation_based", 4, r"\b(if|when|once)\b[^?.;]*\b(is|are|gets?) followed\b|\b(if|when|once) (we|i|the patient|he|she|they) follows?\b"),
    ("simulation_based", 2, r"\b(over|in|within) the next\b|\bcourse look like\b|\bfuture\b"),
    ("statistical", 5, r"\b(percent(age)?|proportion|how many|how often|likelihood|probabilit\w+|odds|statistic\w*|how likely|chances?)\b"),
    ("statistical", 4, r"\b(the )?numbers\b|\brate\b"),
    ("case_based", 5, r"\b(similar|comparable|other|previous|prior|past) (patients?|cases?|people|instances)\b"),
    ("case_based", 5, r"\b(patients?|cases?|people) (like|similar to) (this|him|her|them)\b"),
    ("case_based", 3, r"\b(case[- ]based|been (applied|used) (before|for|to)|instances from)\b"),
    ("trace_based", 5, r"\b(steps?|step by step|trace|sequence|walk me through|derived|order of|which rules|rules (were )?(applied|used))\b"),
    ("trace_based", 4, r"\bhow (did|does|was)\b[^?.;]*\b(arrive|reach|derive[ds]?|generated?|come (up|to))\b"),
    ("scientific", 5, r"\b(stud(y|ies)|trials?|evidence|research|scientific|mechanism|biolog\w+)\b"),
    ("everyday", 5, r"\b(plain|simple|simply|lay(man)?( |')s? terms|everyday|rule of thumb|tips?|practical|keep in mind)\b"),
    ("everyday", 4, r"\bexplain\b[^?.;]*\bto (a|the|my) patient\b"),
    ("safety_performance", 5, r"\b(reliab\w+|accura\w+|validat\w+|robust\w*|tested|testing|perform(s|ed|ance)?|safe(ty)?)\b"),
    ("contextual", 5, r"\b(context\w*|circumstances?|situation|preferences?|living|personal|cost|environment)\b"),
    ("impact", 5, r"\b(impact|side[- ]effects?|consequences?|affect|risks?|benefits?|daily life|mean for)\b"),
    ("data", 5, r"\b(data|inputs?|information|values?|record|know(s)? about)\b"),
    ("rationale", 3, r"^\s*why\b"),
    ("rationale", 3, r"\b(reasons?|rationale|justif\w+|what (drove|made))\b"),
]
# order used to break exact ties: structural cues before topical ones
_PRIORITY = [
    "responsibility", "fairness", "counterfactual", "contrastive", "simulation_based", "statistical",
    "case_based", "trace_based", "scientific", "everyday", "safety_performance", "contextual", "impact",
    "data", "rationale",
]


class RuleClassifier:
    name = "rules"

    def __init__(self) -> None:
        self.patterns = [(t, w, re.compile(p)) for t, w, p in _RULES]

    def predict(self, question: str) -> Prediction:
        text = question.lower().replace("’", "'")
        scores: Counter[str] = Counter()
        cues: dict[str, list[str]] = {}
        for type_key, weight, pattern in self.patterns:
            matches = {m.group(0).strip() for m in pattern.finditer(text)}
            if matches:
                scores[type_key] += weight * min(2, len(matches))
                cues.setdefault(type_key, []).extend(sorted(matches))
        if not scores:
            return Prediction(None, 0.0, self.name)
        best = max(scores, key=lambda k: (scores[k], -_PRIORITY.index(k)))
        total = sum(scores.values())
        return Prediction(best, scores[best] / total, self.name, dict(scores),
                          evidence="cue: " + ", ".join(f"'{c}'" for c in cues[best][:3]))


# ---------------------------------------------------------------------- similarity
_STOP = {
    "the", "a", "an", "of", "to", "is", "are", "was", "were", "be", "been", "this", "that", "these", "those",
    "it", "its", "for", "on", "in", "at", "by", "with", "and", "or", "as", "do", "does", "did", "me", "my",
    "i", "you", "your", "can", "could", "there", "any", "some", "from", "about", "form", "addresses",
    "question", "questions", "e", "g", "such", "has", "have", "had", "which", "their", "them", "they",
}
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    if len(word) > 4:
        for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[: len(word) - len(suffix)] + repl
    return word


def tokenize(text: str) -> list[str]:
    words = [_stem(w) for w in _TOKEN.findall(text.lower()) if w not in _STOP]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


class SimilarityClassifier:
    """Nearest-prototype classifier over TF-IDF vectors (pure Python, no training)."""

    def __init__(self, prototypes: list[tuple[str, str]], name: str) -> None:
        self.name = name
        self.prototypes = prototypes
        docs = [Counter(tokenize(text)) for _, text in prototypes]
        df: Counter[str] = Counter()
        for doc in docs:
            df.update(doc.keys())
        n = len(docs)
        self.idf = {term: math.log((1 + n) / (1 + count)) + 1.0 for term, count in df.items()}
        self.vectors = [self._vector(doc) for doc in docs]

    def _vector(self, counts: Counter[str]) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self.idf[t] for t, c in counts.items() if t in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def predict(self, question: str) -> Prediction:
        query = self._vector(Counter(tokenize(question)))
        scores: dict[str, float] = {}
        nearest: dict[str, str] = {}
        for (type_key, text), vec in zip(self.prototypes, self.vectors):
            small, large = (query, vec) if len(query) < len(vec) else (vec, query)
            sim = sum(v * large.get(t, 0.0) for t, v in small.items())
            if sim > scores.get(type_key, -1.0):
                scores[type_key] = sim
                nearest[type_key] = text
        best = max(scores, key=lambda k: (scores[k], -_PRIORITY.index(k)))
        if scores[best] <= 0.0:
            return Prediction(None, 0.0, self.name, scores)
        ranked = sorted(scores.values(), reverse=True)
        margin = ranked[0] - (ranked[1] if len(ranked) > 1 else 0.0)
        return Prediction(best, min(1.0, ranked[0] * 0.5 + margin), self.name, scores,
                          evidence=f"nearest: \"{nearest[best][:90]}\"")


def eo_prototypes(eo: EOIntrospector) -> list[tuple[str, str]]:
    """Prototype texts found in the Explanation Ontology itself."""
    protos: list[tuple[str, str]] = []
    for t in eo.types():
        if t.definition:
            protos.append((t.key, t.definition))
        protos.extend((t.key, q) for q in t.examples)
    protos.extend(eo.example_questions_from_individuals())
    return protos


def question_bank(kb: KnowledgeBase, eo: EOIntrospector) -> list[tuple[str, str]]:
    """(type, question) pairs stored in the knowledge graph's question bank."""
    rows = kb.query(
        """SELECT ?cls ?label WHERE { ?t a t2d:QuestionBankTemplate , ?cls ; eo:addresses ?q . ?q rdfs:label ?label .
                                     FILTER(?cls != t2d:QuestionBankTemplate) } ORDER BY ?q""")
    pairs = []
    for row in rows:
        key = eo.key_for(row["cls"])
        if key in TYPE_KEYS:
            pairs.append((key, str(row["label"])))
    return pairs


class HybridClassifier:
    name = "hybrid"

    def __init__(self, rules: RuleClassifier, fallback: SimilarityClassifier) -> None:
        self.rules = rules
        self.fallback = fallback

    def predict(self, question: str) -> Prediction:
        by_rule = self.rules.predict(question)
        if by_rule.type_key is not None:
            return Prediction(by_rule.type_key, by_rule.confidence, self.name, by_rule.scores, by_rule.evidence)
        by_sim = self.fallback.predict(question)
        return Prediction(by_sim.type_key, by_sim.confidence, self.name, by_sim.scores,
                          (by_sim.evidence or "") + " (no cue matched; lexical similarity)")


def build_classifiers(kb: KnowledgeBase, eo: EOIntrospector) -> dict[str, Any]:
    rules = RuleClassifier()
    eo_sim = SimilarityClassifier(eo_prototypes(eo), "eo-sim")
    kb_sim = SimilarityClassifier(eo_prototypes(eo) + question_bank(kb, eo), "kb-sim")
    return {"rules": rules, "eo-sim": eo_sim, "kb-sim": kb_sim, "hybrid": HybridClassifier(rules, kb_sim)}
