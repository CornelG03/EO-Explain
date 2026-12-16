"""Introspection of the Explanation Ontology.

Everything the application knows about explanation types - labels, definitions,
example questions and sufficiency conditions - is read from the ontology file
at run time with SPARQL/graph traversa.Nothing about the 15 types is
hard-coded except the short keys used in URLs and CSV files.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from rdflib import BNode, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS, SKOS

from .kg import EO, EP, T2D, KnowledgeBase

# Short keys for the fifteen explanation types of Chari et al. (2024), Tables 2-3.
TYPE_IRIS: dict[str, URIRef] = {
    "case_based": EO.CaseBasedExplanation,
    "contextual": EO.ContextualExplanation,
    "contrastive": EO.ContrastiveExplanation,
    "counterfactual": EO.CounterfactualExplanation,
    "everyday": EO.EverydayExplanation,
    "scientific": EO.scientificExplanation,
    "simulation_based": EO.SimulationBasedExplanation,
    "statistical": EO.StatisticalExplanation,
    "trace_based": EO.TraceBasedExplanation,
    "data": EO.DataExplanation,
    "rationale": EO.RationaleExplanation,
    "safety_performance": EO.SafetyAndPerformanceExplanation,
    "impact": EO.ImpactExplanation,
    "fairness": EO.FairnessExplanation,
    "responsibility": EO.ResponsibilityExplanation,
}
# The nine types of the original (2020) ontology; the other six were added in EO 2.0.
ORIGINAL_NINE = {
    "case_based", "contextual", "contrastive", "counterfactual", "everyday",
    "scientific", "simulation_based", "statistical", "trace_based",
}
# Sub-types defined in EO that our generators target directly.
SUBTYPE_IRIS: dict[str, URIRef] = {
    "clinical_pearl": EO.ClinicalPearl,
    "evidence_based": EO.Evidence_Based_Explanation,
    "mechanistic": EO.Mechanistic_Explanation,
}
TYPE_KEYS = list(TYPE_IRIS)

_QUOTED = re.compile(r'["“]([^"”]+)["”]')


@dataclass
class ExplanationType:
    key: str
    iri: URIRef
    label: str
    definition: str | None
    short_description: str | None
    examples: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)
    original: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key, "iri": str(self.iri), "label": self.label,
            "definition": self.definition, "short_description": self.short_description,
            "examples": self.examples, "conditions": self.conditions,
            "parents": self.parents, "original": self.original,
        }


def split_example_questions(text: str) -> list[str]:
    """EO stores examples as 'Addresses a question of the form, "...", "..."'."""
    quoted = [q.strip() for q in _QUOTED.findall(text) if len(q.strip()) > 3]
    if quoted:
        return quoted
    return [text.strip()]


class EOIntrospector:
    """Reads explanation types and class expressions out of the loaded ontology."""

    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb
        self.g = kb.ontology
        self._types: dict[str, ExplanationType] = {}
        self._iri_to_key = {iri: key for key, iri in {**TYPE_IRIS, **SUBTYPE_IRIS}.items()}
        missing = [key for key, iri in TYPE_IRIS.items() if (iri, RDF.type, OWL.Class) not in self.g]
        if missing:
            raise RuntimeError(f"Explanation Ontology is missing expected classes: {missing}")
        for key, iri in TYPE_IRIS.items():
            self._types[key] = self._read_type(key, iri)

    # ------------------------------------------------------------------ types
    def _read_type(self, key: str, iri: URIRef) -> ExplanationType:
        g = self.g
        definition = next((str(d) for d in g.objects(iri, SKOS.definition)), None)
        short = next((str(d) for d in g.objects(iri, T2D.shortDescription)), None)
        examples: list[str] = []
        for example in sorted(str(e) for e in g.objects(iri, SKOS.example)):
            for question in split_example_questions(example):
                if question not in examples:
                    examples.append(question)
        conditions = sorted(
            self.render(expr) for expr in g.objects(iri, OWL.equivalentClass) if isinstance(expr, BNode)
        )
        parents = sorted(
            self.kb.label(p) for p in g.objects(iri, RDFS.subClassOf) if isinstance(p, URIRef)
        )
        return ExplanationType(
            key=key, iri=iri, label=self.kb.label(iri), definition=definition,
            short_description=short, examples=examples, conditions=conditions,
            parents=parents, original=key in ORIGINAL_NINE,
        )

    def types(self) -> list[ExplanationType]:
        return list(self._types.values())

    def get(self, key: str) -> ExplanationType:
        return self._types[key]

    def key_for(self, iri: URIRef) -> str | None:
        return self._iri_to_key.get(iri)

    def explanation_classes(self) -> set[URIRef]:
        """All named classes that are (transitively) subclasses of ep:Explanation."""
        found: set[URIRef] = set()
        frontier = [EP.Explanation]
        while frontier:
            cls = frontier.pop()
            for sub in self.g.subjects(RDFS.subClassOf, cls):
                if isinstance(sub, URIRef) and sub not in found:
                    found.add(sub)
                    frontier.append(sub)
        return found

    def example_questions_from_individuals(self) -> list[tuple[str, str]]:
        """(type key, question) pairs that EO itself ships as individuals (user-study questions)."""
        rows = self.kb.query(
            """
            SELECT ?cls ?label WHERE {
              GRAPH <http://example.org/eo-explain/graph/ontology> {
                ?e a ?cls ; eo:addresses ?q . ?q rdfs:label ?label .
              }
            }"""
        )
        pairs = []
        for row in rows:
            key = self.key_for(row["cls"])
            if key in TYPE_IRIS:
                pairs.append((key, str(row["label"])))
        return sorted(set(pairs))

    # -------------------------------------------------------------- rendering
    def render(self, node: Any) -> str:
        """Render an OWL class expression in a Manchester-like syntax with labels."""
        g = self.g
        if isinstance(node, URIRef):
            return self.kb.label(node)
        inter = g.value(node, OWL.intersectionOf)
        if inter is not None:
            return "(" + " and ".join(self.render(x) for x in Collection(g, inter)) + ")"
        union = g.value(node, OWL.unionOf)
        if union is not None:
            return "(" + " or ".join(self.render(x) for x in Collection(g, union)) + ")"
        complement = g.value(node, OWL.complementOf)
        if complement is not None:
            return "not " + self.render(complement)
        prop = g.value(node, OWL.onProperty)
        if prop is not None:
            name = f"'{self.kb.label(prop)}'"
            for pred, word in ((OWL.someValuesFrom, "some"), (OWL.allValuesFrom, "only"), (OWL.hasValue, "value")):
                filler = g.value(node, pred)
                if filler is not None:
                    return f"{name} {word} {self.render(filler)}"
            return f"{name} (cardinality restriction)"
        return "(unsupported expression)"
