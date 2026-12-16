
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rdflib import BNode, Literal, URIRef

from .kg import SPARQL_PREFIXES, KnowledgeBase, to_python
from .ontology import EOIntrospector

_WALK = "(owl:someValuesFrom|owl:intersectionOf|owl:unionOf|rdf:rest|rdf:first)*"


@dataclass(frozen=True)
class CompetencyQuestion:
    id: str
    question: str
    source: str
    scope: str              # "ontology" (design time) or "session" (run time)
    sparql: str
    note: str = ""


QUESTIONS: list[CompetencyQuestion] = [
    CompetencyQuestion(
        "CQ1", "Which AI methods are capable of generating a trace-based explanation?",
        "Chari et al. 2024, Table 6, Q1", "ontology",
        f"""SELECT DISTINCT ?method ?methodLabel WHERE {{
  eo:TraceBasedExplanation owl:equivalentClass ?definition .
  ?definition {_WALK} ?restriction .
  ?restriction owl:onProperty prov:used ; owl:someValuesFrom ?filler .
  ?filler {_WALK} ?method .
  ?method rdfs:subClassOf+ eo:ArtificialIntelligenceMethod ; rdfs:label ?methodLabel .
}} ORDER BY ?methodLabel""",
        "Walks the sufficiency condition of eo:TraceBasedExplanation down to the AI-method classes it names."),
    CompetencyQuestion(
        "CQ2", "What example questions have been identified for counterfactual explanations?",
        "Chari et al. 2024, Table 6, Q2 (authors' query, unchanged)", "ontology",
        """SELECT ?questionLabel WHERE {
  ?explanation a eo:CounterfactualExplanation .
  ?explanation eo:addresses ?question .
  ?question a sio:SIO_000085 .
  ?question rdfs:label ?questionLabel .
} ORDER BY ?questionLabel""",
        "Returns EO's two user-study questions, our question bank, and any counterfactual question asked in this session."),
    CompetencyQuestion(
        "CQ3", "What are the components of a scientific explanation?",
        "Chari et al. 2024, Table 6, Q3 (authors' query, unchanged)", "ontology",
        """SELECT ?class ?restriction WHERE {
  ?class (rdfs:subClassOf|owl:equivalentClass) ?restriction .
  ?class rdfs:label "Scientific Explanation" .
}""",
        "Blank-node restrictions are rendered in Manchester-like syntax."),
    CompetencyQuestion(
        "CQ4", "Given that the system compared medications (a fact for one, a foil for the other), which explanation type can it provide?",
        "Chari et al. 2024, Table 6, Q4", "session",
        """SELECT DISTINCT ?typeLabel (COUNT(DISTINCT ?explanation) AS ?explanations) WHERE {
  ?explanation ep:isBasedOn ?recommendationA , ?recommendationB .
  ?recommendationA prov:used ?fact . ?fact a eo:Fact .
  ?recommendationB prov:used ?foil . ?foil a eo:Foil .
  GRAPH <http://example.org/eo-explain/graph/inferred> { ?explanation a ?type }
  ?type rdfs:label ?typeLabel .
} GROUP BY ?typeLabel ORDER BY ?typeLabel""",
        "Uses the types the reasoner inferred. EO's own example instance is classified at start-up, so there is always at least one row."),
    CompetencyQuestion(
        "CQ5", "Which explanation type suits a question about numerical evidence, and how would the system generate the answer?",
        "Chari et al. 2024, Table 6, Q5", "ontology",
        f"""SELECT DISTINCT ?typeLabel ?taskLabel WHERE {{
  ?type owl:equivalentClass ?definition ; rdfs:label ?typeLabel .
  ?definition {_WALK} ?output .
  ?output owl:onProperty sio:SIO_000229 ; owl:someValuesFrom ?evidence .
  ?evidence (owl:intersectionOf|rdf:rest|rdf:first)* eo:Numerical_Evidence .
  ?definition {_WALK} ?generation .
  ?generation owl:onProperty prov:wasGeneratedBy ; owl:someValuesFrom ?taskExpr .
  ?taskExpr (owl:intersectionOf|rdf:rest|rdf:first)* ?task .
  ?task rdfs:subClassOf+ eo:AITask ; rdfs:label ?taskLabel .
}}""",
        "Finds the type whose condition requires an output (sio:has output) that is eo:Numerical_Evidence, and the task that produces it."),
    CompetencyQuestion(
        "A1", "Which explanation types has the system produced in this session, as classified by the reasoner?",
        "This project (cf. Chari et al. 2024, Table 7, Q1)", "session",
        """SELECT ?typeLabel (COUNT(DISTINCT ?explanation) AS ?explanations) WHERE {
  GRAPH <http://example.org/eo-explain/graph/inferred> { ?explanation a ?type }
  ?explanation eo:addresses ?question . ?question t2d:status ?status .
  ?type rdfs:label ?typeLabel .
} GROUP BY ?typeLabel ORDER BY DESC(?explanations) ?typeLabel"""),
    CompetencyQuestion(
        "A2", "Which user questions could the system NOT answer - which user needs are not covered?",
        "This project (research question of RR1)", "session",
        """SELECT ?question ?neededType ?status WHERE {
  ?q a sio:SIO_000085 ; rdfs:label ?question ; t2d:status ?status .
  OPTIONAL { ?q t2d:intendedType ?type . ?type rdfs:label ?neededType }
  FILTER NOT EXISTS { ?explanation eo:addresses ?q }
} ORDER BY ?neededType ?question"""),
    CompetencyQuestion(
        "A3", "What does the system recommend for each patient it has seen, and which rules fired?",
        "This project", "session",
        """SELECT ?patient ?recommended (GROUP_CONCAT(DISTINCT ?ruleId; separator=", ") AS ?firedRules) WHERE {
  ?p t2d:hasRecord ?record ; rdfs:label ?patient .
  ?rec t2d:forRecord ?record ; t2d:recommendsClass ?cls ; prov:wasGeneratedBy ?task .
  ?task prov:used ?engine . ?engine sio:SIO_000229 ?trace . ?trace t2d:hasStep ?step .
  ?step t2d:fired true ; t2d:appliesRule ?rule . ?rule t2d:ruleId ?ruleId .
  ?cls rdfs:label ?recommended .
} GROUP BY ?patient ?recommended ORDER BY ?patient"""),
    CompetencyQuestion(
        "A4", "Which published trials back the recommendation given to each patient?",
        "This project", "session",
        """SELECT DISTINCT ?patient ?trial ?result WHERE {
  ?p t2d:hasRecord ?record ; rdfs:label ?patient .
  ?rec t2d:forRecord ?record ; t2d:recommendsClass ?cls ; prov:wasGeneratedBy ?task .
  ?task prov:used ?engine . ?engine sio:SIO_000229 ?trace . ?trace t2d:hasStep ?step .
  ?step t2d:fired true ; t2d:appliesRule ?rule .
  ?rule t2d:supportedBy ?finding .
  ?finding t2d:aboutDrugClass ?cls ; t2d:result ?result ; prov:wasGeneratedBy ?study .
  ?study rdfs:label ?trial .
} ORDER BY ?patient ?trial"""),
    CompetencyQuestion(
        "A5", "Which altered inputs did counterfactual explanations use, and what would the system have recommended?",
        "This project", "session",
        """SELECT ?question ?alteredInput ?wouldRecommend WHERE {
  GRAPH <http://example.org/eo-explain/graph/inferred> { ?explanation a eo:CounterfactualExplanation }
  ?explanation eo:addresses ?q ; ep:isBasedOn ?statement .
  ?q rdfs:label ?question .
  ?statement prov:used ?input ; t2d:recommendsClass ?cls .
  ?input a t2d:HypotheticalCharacteristic ; rdfs:label ?alteredInput .
  ?cls rdfs:label ?wouldRecommend .
} ORDER BY ?question"""),
]


def _query_form(sparql: str) -> str:
    """First keyword of the query after comments and PREFIX/BASE declarations."""
    import re
    text = re.sub(r"#[^\n]*", " ", sparql)
    text = re.sub(r"(?i)\b(prefix\s+[\w-]*:\s*<[^>]*>|base\s*<[^>]*>)", " ", text)
    words = text.split()
    return words[0].upper() if words else ""


def run_select(kb: KnowledgeBase, eo: EOIntrospector, sparql: str, limit: int = 300) -> dict[str, Any]:
    """Run a read-only query and return JSON-friendly columns/rows."""
    first = _query_form(sparql)
    if first not in ("SELECT", "ASK"):
        raise ValueError("only SELECT and ASK queries are allowed")
    result = kb.ds.query(SPARQL_PREFIXES + sparql)
    if first == "ASK":
        return {"columns": ["answer"], "rows": [[{"text": str(bool(result.askAnswer)).lower()}]], "truncated": False}
    columns = [str(v) for v in result.vars]
    rows = []
    truncated = False
    for i, row in enumerate(result):
        if i >= limit:
            truncated = True
            break
        rows.append([_cell(kb, eo, row[v]) for v in result.vars])
    return {"columns": columns, "rows": rows, "truncated": truncated}


def _cell(kb: KnowledgeBase, eo: EOIntrospector, node: Any) -> dict[str, Any]:
    if node is None:
        return {"text": ""}
    if isinstance(node, BNode):
        if (node, None, None) in kb.ontology:
            return {"text": eo.render(node), "kind": "expression"}
        return {"text": "(blank node)"}
    if isinstance(node, URIRef):
        return {"text": kb.label(node), "iri": kb.curie(node), "kind": "iri"}
    if isinstance(node, Literal):
        value = to_python(node)
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return {"text": str(value)}
    return {"text": str(node)}


def run_question(kb: KnowledgeBase, eo: EOIntrospector, cq_id: str) -> dict[str, Any]:
    cq = next((q for q in QUESTIONS if q.id == cq_id), None)
    if cq is None:
        raise KeyError(cq_id)
    out = run_select(kb, eo, cq.sparql)
    out.update({"id": cq.id, "question": cq.question, "source": cq.source, "scope": cq.scope,
                "sparql": cq.sparql, "note": cq.note})
    return out
