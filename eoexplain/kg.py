"""
* ``ontology`` - the Explanation Ontology (unmodified), the SIO/PROV term module
  and the application ontology (``ontology/*.ttl|owl``);
* ``kb``       - guideline rules, drug knowledge, evidence, patients, question
  bank and the synthetic cohort (``data/*``);
* ``session``  - everything created at run time: recommendations, questions and
  explanation individuals;
* ``inferred`` - rdf:type triples added by the reasoner for explanation
  individuals.
"""
from __future__ import annotations

import csv
import threading
from pathlib import Path
from typing import Any, Iterable

from rdflib import BNode, Dataset, Graph, Literal, Namespace, URIRef
from rdflib.graph import ReadOnlyGraphAggregate
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, SKOS, XSD

ROOT = Path(__file__).resolve().parents[1]
ONTOLOGY_DIR = ROOT / "ontology"
DATA_DIR = ROOT / "data"

# --- namespaces -------------------------------------------------------------
EO = Namespace("https://purl.org/heals/eo#")        # main EO namespace
EO1 = Namespace("http://purl.org/heals/eo#")        # http variant used by a few EO 3.0.0 terms
EP = Namespace("http://linkedu.eu/dedalo/explanationPattern.owl#")
SIO = Namespace("http://semanticscience.org/resource/")
PROV = Namespace("http://www.w3.org/ns/prov#")
T2D = Namespace("http://example.org/eo-explain/t2d#")
KB = Namespace("http://example.org/eo-explain/kb#")
RUN = Namespace("http://example.org/eo-explain/run#")
GRAPHS = Namespace("http://example.org/eo-explain/graph/")

G_ONTOLOGY = GRAPHS.ontology
G_KB = GRAPHS.kb
G_SESSION = GRAPHS.session
G_INFERRED = GRAPHS.inferred

# SIO terms used in code, by readable name
SIO_QUESTION = SIO.SIO_000085
SIO_HAS_ATTRIBUTE = SIO.SIO_000008
SIO_HAS_OUTPUT = SIO.SIO_000229
SIO_HAS_INPUT = SIO.SIO_000230
SIO_IS_OUTPUT_OF = SIO.SIO_000232
SIO_HAS_VALUE = SIO.SIO_000300
SIO_HAS_CREATOR = SIO.SIO_000364
SIO_IN_RELATION_TO = SIO.SIO_000668
SIO_IS_PART_OF = SIO.SIO_000068
SIO_HAS_DATA_ITEM = SIO.SIO_001277

PREFIXES = {
    "eo": EO, "eo1": EO1, "ep": EP, "sio": SIO, "prov": PROV, "t2d": T2D, "kb": KB, "run": RUN,
    "rdf": RDF, "rdfs": RDFS, "owl": OWL, "skos": SKOS, "xsd": XSD, "dcterms": DCTERMS,
}

SPARQL_PREFIXES = "".join(f"PREFIX {p}: <{ns}>\n" for p, ns in PREFIXES.items())


def bind_prefixes(graph: Graph) -> Graph:
    for prefix, ns in PREFIXES.items():
        graph.bind(prefix, ns, override=True, replace=True)
    return graph


def to_python(node: Any) -> Any:
    """Convert an rdflib term to a plain Python value (IRIs become strings)."""
    if node is None:
        return None
    if isinstance(node, Literal):
        value = node.toPython()
        # rdflib maps xsd:decimal to Decimal; plain floats are easier downstream
        try:
            from decimal import Decimal
            if isinstance(value, Decimal):
                return float(value)
        except Exception:  # pragma: no cover - defensive
            pass
        return value
    return str(node)


class KnowledgeBase:
    """Loads the ontologies and data and offers small query helpers."""

    def __init__(self, load_cohort: bool = True) -> None:
        self.lock = threading.RLock()
        self.ds = Dataset(default_union=True)
        bind_prefixes(self.ds)
        self.ontology = self.ds.graph(G_ONTOLOGY)
        self.kb = self.ds.graph(G_KB)
        self.session = self.ds.graph(G_SESSION)
        self.inferred = self.ds.graph(G_INFERRED)
        # What the reasoners may look at: everything EXCEPT their own earlier conclusions.
        self.asserted = ReadOnlyGraphAggregate([self.ontology, self.kb, self.session])

        self.ontology.parse(ONTOLOGY_DIR / "explanation-ontology.owl", format="xml")
        self.ontology.parse(ONTOLOGY_DIR / "sio-module.ttl", format="turtle")
        self.ontology.parse(ONTOLOGY_DIR / "t2d.ttl", format="turtle")

        self.kb.parse(DATA_DIR / "guideline.ttl", format="turtle")
        self.kb.parse(DATA_DIR / "patients.ttl", format="turtle")
        self.kb.parse(DATA_DIR / "question_bank.ttl", format="turtle")
        if load_cohort:
            self._load_cohort(DATA_DIR / "cohort.csv")
        self._label_cache: dict[URIRef, str] = {}

    # ------------------------------------------------------------------ loading
    def _load_cohort(self, path: Path) -> None:
        """Turn the synthetic cohort CSV into t2d:PriorCase records."""
        from .recommender import BOOLEAN_KEYS, NUMERIC_KEYS  # local import: avoids a cycle

        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                case = KB[row["id"]]
                self.kb.add((case, RDF.type, T2D.PriorCase))
                self.kb.add((case, RDFS.label, Literal(f"prior case {row['id']}")))
                for key in NUMERIC_KEYS:
                    self.kb.add((case, T2D[key], Literal(float(row[key]), datatype=XSD.decimal)))
                for key in BOOLEAN_KEYS + ["ckd", "obese", "veryHighA1c", "reachedGoal"]:
                    self.kb.add((case, T2D[key], Literal(row[key] == "1")))
                self.kb.add((case, T2D.received, KB[row["received"]]))

    # ------------------------------------------------------------------ queries
    def query(self, sparql: str, **bindings: Any) -> list[dict[str, Any]]:
        """Run a SELECT query over the union graph; return rows as dicts of rdflib terms."""
        init = {k: v for k, v in bindings.items() if v is not None}
        result = self.ds.query(SPARQL_PREFIXES + sparql, initBindings=init)
        rows = []
        for row in result:
            rows.append({str(var): row[var] for var in result.vars})
        return rows

    def ask(self, sparql: str, **bindings: Any) -> bool:
        result = self.ds.query(SPARQL_PREFIXES + sparql, initBindings=bindings)
        return bool(result.askAnswer)

    def value(self, subject: URIRef, predicate: URIRef) -> Any:
        return self.ds.value(subject, predicate)

    def objects(self, subject: URIRef, predicate: URIRef) -> list[Any]:
        return list(self.ds.objects(subject, predicate))

    def label(self, node: Any) -> str:
        """Human-readable label: rdfs:label if present, otherwise the local name."""
        if isinstance(node, Literal):
            return str(node)
        if isinstance(node, BNode):
            return "(anonymous)"
        if node in self._label_cache:
            return self._label_cache[node]
        labels = sorted(str(l) for l in self.ds.objects(node, RDFS.label))
        if labels:
            text = labels[0]
        else:
            iri = str(node)
            text = iri.rsplit("#", 1)[-1] if "#" in iri else iri.rsplit("/", 1)[-1]
        # session labels can change; only cache static graphs
        if (node, None, None) not in self.session:
            self._label_cache[node] = text
        return text

    def curie(self, node: Any) -> str:
        if isinstance(node, URIRef):
            iri = str(node)
            best = None
            for prefix, ns in PREFIXES.items():
                base = str(ns)
                if iri.startswith(base) and (best is None or len(base) > len(best[1])):
                    best = (prefix, base)
            if best:
                return f"{best[0]}:{iri[len(best[1]):]}"
            return f"<{iri}>"
        return str(node)

    # ------------------------------------------------------------------ session
    def add_session(self, triples: Iterable[tuple[Any, Any, Any]]) -> None:
        for triple in triples:
            self.session.add(triple)

    def session_turtle(self) -> str:
        export = bind_prefixes(Graph())
        for triple in self.session:
            export.add(triple)
        for triple in self.inferred:
            export.add(triple)
        return export.serialize(format="turtle")

    def stats(self) -> dict[str, int]:
        return {
            "ontology": len(self.ontology),
            "kb": len(self.kb),
            "session": len(self.session),
            "inferred": len(self.inferred),
        }
