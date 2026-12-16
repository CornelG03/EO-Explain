"""Classifying explanation individuals with EO's sufficiency conditions.

EO defines each explanation type by OWL ``owl:equivalentClass`` axioms - the
"sufficiency conditions" of Chari et al.  An explanation individual that is only
asserted to be an ``ep:Explanation`` is therefore *classified* into a type by an
OWL reasoner, from the knowledge it is based on.  The authors used Pellet inside
Protege; this module offers two independent, pure-Python implementations:

``OwlRLReasoner``
    forward-chaining OWL 2 RL materialisation with the ``owlrl`` library.  It is
    a standard reasoner, used as the reference in tests and experiments.

``StructuralChecker``
    a small backward-chaining instance checker for the class constructors EO's
    conditions use (named classes, someValuesFrom, intersectionOf, unionOf,
    hasValue), including existentials entailed by a class's necessary
    conditions and types that follow from rdfs:domain / rdfs:range.  It is fast enough for interactive use and - unlike a
    materialiser - returns a *witness*: which axiom matched and through which
    triples.  The UI shows that witness as the justification.

Both treat the data under the open-world reading that matters here: they only
derive memberships that follow from asserted triples (no negation, no universal
or cardinality reasoning).  Both read ``kb.asserted`` - the ontology, knowledge
base and session graphs - and never the graph of previously inferred types, so
a conclusion can never be used as its own evidence.  Tests assert that the two
agree on the explanations the application generates.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import owlrl
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS

from .kg import EO, KnowledgeBase
from .ontology import EOIntrospector


@dataclass
class Witness:
    """Why an individual belongs to a class expression."""
    kind: str                       # asserted | definition | some | entailed | and | or | value
    individual: Any
    cls: Any = None                 # named class (asserted / definition)
    expression: Any = None          # class expression node (definition)
    prop: Any = None                # property (some / value)
    target: Any = None              # filler individual (some / value)
    children: list["Witness"] = field(default_factory=list)


@dataclass
class Classification:
    individual: URIRef
    inferred: set[URIRef]                         # every explanation class the individual belongs to
    direct: dict[URIRef, list[Witness]]           # classes whose own sufficiency condition matched
    most_specific: set[URIRef]
    millis: float
    engine: str


class _TBox:
    """Hierarchies and definitions extracted once from the ontology graph."""

    def __init__(self, graph: Graph) -> None:
        self.g = graph
        self.supers: dict[URIRef, set[URIRef]] = {}
        self.subs: dict[URIRef, set[URIRef]] = {}
        self.definitions: dict[URIRef, list[BNode]] = {}
        self.sub_props: dict[URIRef, set[URIRef]] = {}
        self.inverses: dict[URIRef, set[URIRef]] = {}
        self.symmetric: set[URIRef] = set(graph.subjects(RDF.type, OWL.SymmetricProperty))

        direct_super: dict[URIRef, set[URIRef]] = {}
        for s, o in graph.subject_objects(RDFS.subClassOf):
            if isinstance(s, URIRef) and isinstance(o, URIRef):
                direct_super.setdefault(s, set()).add(o)
        for s, o in graph.subject_objects(OWL.equivalentClass):
            if isinstance(s, URIRef) and isinstance(o, URIRef):
                direct_super.setdefault(s, set()).add(o)
                direct_super.setdefault(o, set()).add(s)
            elif isinstance(s, URIRef) and isinstance(o, BNode):
                self.definitions.setdefault(s, []).append(o)
            elif isinstance(s, BNode) and isinstance(o, URIRef):
                self.definitions.setdefault(o, []).append(s)
        self.supers = self._closure(direct_super)
        for cls, ups in self.supers.items():
            for up in ups:
                self.subs.setdefault(up, set()).add(cls)
        # necessary conditions "C subClassOf (p some D)": every C has SOME p-successor in D
        self.necessary: dict[URIRef, list[tuple[URIRef, Any]]] = {}
        for s, o in graph.subject_objects(RDFS.subClassOf):
            if isinstance(s, URIRef) and isinstance(o, BNode):
                prop, filler = graph.value(o, OWL.onProperty), graph.value(o, OWL.someValuesFrom)
                if isinstance(prop, URIRef) and filler is not None:
                    self.necessary.setdefault(s, []).append((prop, filler))
        self.domains: dict[URIRef, set[URIRef]] = {}
        self.ranges: dict[URIRef, set[URIRef]] = {}
        for store, predicate in ((self.domains, RDFS.domain), (self.ranges, RDFS.range)):
            for s, o in graph.subject_objects(predicate):
                if isinstance(s, URIRef) and isinstance(o, URIRef):
                    store.setdefault(s, set()).add(o)

        direct_super_prop: dict[URIRef, set[URIRef]] = {}
        for s, o in graph.subject_objects(RDFS.subPropertyOf):
            if isinstance(s, URIRef) and isinstance(o, URIRef):
                direct_super_prop.setdefault(s, set()).add(o)
        for prop, ups in self._closure(direct_super_prop).items():
            for up in ups:
                self.sub_props.setdefault(up, set()).add(prop)
        for s, o in graph.subject_objects(OWL.inverseOf):
            if isinstance(s, URIRef) and isinstance(o, URIRef):
                self.inverses.setdefault(s, set()).add(o)
                self.inverses.setdefault(o, set()).add(s)

    @staticmethod
    def _closure(direct: dict[URIRef, set[URIRef]]) -> dict[URIRef, set[URIRef]]:
        closed: dict[URIRef, set[URIRef]] = {}
        for start in direct:
            seen: set[URIRef] = set()
            frontier = list(direct[start])
            while frontier:
                node = frontier.pop()
                if node in seen or node == start:
                    continue
                seen.add(node)
                frontier.extend(direct.get(node, ()))
            closed[start] = seen
        return closed

    def subclasses_or_self(self, cls: URIRef) -> set[URIRef]:
        return {cls} | self.subs.get(cls, set())

    def supers_or_self(self, cls: URIRef) -> set[URIRef]:
        return {cls} | self.supers.get(cls, set())

    def subsumed_by(self, sub: Any, sup: Any) -> bool:
        """Structural test for 'sub is a subclass of sup' (named classes, unions and intersections)."""
        if sub == sup:
            return True
        if isinstance(sub, URIRef) and isinstance(sup, URIRef):
            return sup in self.supers.get(sub, set())
        union = self.g.value(sup, OWL.unionOf) if isinstance(sup, BNode) else None
        if union is not None:
            return any(self.subsumed_by(sub, part) for part in Collection(self.g, union))
        inter = self.g.value(sup, OWL.intersectionOf) if isinstance(sup, BNode) else None
        if inter is not None:
            return all(self.subsumed_by(sub, part) for part in Collection(self.g, inter))
        return False

    def subproperties_or_self(self, prop: URIRef) -> set[URIRef]:
        return {prop} | self.sub_props.get(prop, set())


class StructuralChecker:
    """Backward-chaining instance checker that returns witnesses."""

    engine = "structural"

    def __init__(self, kb: KnowledgeBase, eo: EOIntrospector) -> None:
        self.kb = kb
        self.eo = eo
        self.tbox = _TBox(kb.ontology)
        self.explanation_classes = eo.explanation_classes()

    # ------------------------------------------------------------ public API
    def classify(self, individual: URIRef, data: Graph | None = None) -> Classification:
        data = data if data is not None else self.kb.asserted
        start = time.perf_counter()
        memo: dict[tuple[Any, Any], Witness | None] = {}
        direct: dict[URIRef, list[Witness]] = {}
        for cls in sorted(self.explanation_classes):
            witnesses = []
            for expr in self.tbox.definitions.get(cls, []):
                w = self._check(individual, expr, data, memo, frozenset())
                if w is not None:
                    witnesses.append(Witness("definition", individual, cls=cls, expression=expr, children=[w]))
            if witnesses:
                direct[cls] = witnesses
        inferred: set[URIRef] = set()
        for cls in direct:
            inferred.add(cls)
            inferred |= self.tbox.supers.get(cls, set()) & self.explanation_classes
        # asserted explanation types (e.g. the question-bank templates) count as well
        for t in data.objects(individual, RDF.type):
            if t in self.explanation_classes:
                inferred.add(t)
                inferred |= self.tbox.supers.get(t, set()) & self.explanation_classes
        return Classification(individual, inferred, direct, self._most_specific(inferred),
                              (time.perf_counter() - start) * 1000, self.engine)

    def _most_specific(self, classes: set[URIRef]) -> set[URIRef]:
        return {c for c in classes if not (self.tbox.subs.get(c, set()) & classes)}

    # ---------------------------------------------------------- the checker
    def _check(self, x: Any, expr: Any, data: Graph, memo: dict, visiting: frozenset) -> Witness | None:
        key = (x, expr)
        if key in memo:
            return memo[key]
        if key in visiting:                  # cyclic definition: do not loop
            return None
        visiting = visiting | {key}
        result = self._check_uncached(x, expr, data, memo, visiting)
        memo[key] = result
        return result

    def _check_uncached(self, x: Any, expr: Any, data: Graph, memo: dict, visiting: frozenset) -> Witness | None:
        g = self.tbox.g
        if isinstance(x, Literal):
            return None
        if isinstance(expr, URIRef):
            candidates = self.tbox.subclasses_or_self(expr)
            for t in self._named_types(x, data):
                if t in candidates:
                    return Witness("asserted", x, cls=t)
            for cls in sorted(candidates):
                for definition in self.tbox.definitions.get(cls, []):
                    w = self._check(x, definition, data, memo, visiting)
                    if w is not None:
                        return Witness("definition", x, cls=cls, expression=definition, children=[w])
            return None
        inter = g.value(expr, OWL.intersectionOf)
        if inter is not None:
            children = []
            for part in Collection(g, inter):
                w = self._check(x, part, data, memo, visiting)
                if w is None:
                    return None
                children.append(w)
            return Witness("and", x, children=children)
        union = g.value(expr, OWL.unionOf)
        if union is not None:
            for part in Collection(g, union):
                w = self._check(x, part, data, memo, visiting)
                if w is not None:
                    return Witness("or", x, children=[w])
            return None
        prop = g.value(expr, OWL.onProperty)
        if prop is not None and isinstance(prop, URIRef):
            filler = g.value(expr, OWL.someValuesFrom)
            if filler is not None:
                for y in self._successors(x, prop, data):
                    w = self._check(y, filler, data, memo, visiting)
                    if w is not None:
                        return Witness("some", x, prop=prop, target=y, children=[w])
                # No asserted successor: the restriction may still be ENTAILED by a necessary
                # condition of one of x's classes, e.g. every eo:ObjectCharacteristic is
                # 'in relation to' some object record (OWL 2 RL rule scm-svf1 derives the same).
                wanted = self.tbox.subproperties_or_self(prop)
                for t in self._named_types(x, data):
                    for cls in sorted(self.tbox.supers_or_self(t)):
                        for q, necessary_filler in self.tbox.necessary.get(cls, []):
                            if q in wanted and self.tbox.subsumed_by(necessary_filler, filler):
                                return Witness("entailed", x, cls=cls, prop=prop, target=necessary_filler)
                return None
            value = g.value(expr, OWL.hasValue)
            if value is not None:
                if value in self._successors(x, prop, data):
                    return Witness("value", x, prop=prop, target=value)
                return None
        # allValuesFrom, complementOf, cardinalities: not derivable from asserted triples
        return None

    def _named_types(self, x: Any, data: Graph) -> list[URIRef]:
        """Asserted types plus those that follow from rdfs:domain / rdfs:range of the triples x takes part in."""
        types = [t for t in data.objects(x, RDF.type) if isinstance(t, URIRef)]
        if self.tbox.domains or self.tbox.ranges:
            for p in set(data.predicates(x, None)):
                types.extend(self.tbox.domains.get(p, ()))
            for p in set(data.predicates(None, x)):
                types.extend(self.tbox.ranges.get(p, ()))
        return sorted(set(types))

    def _successors(self, x: Any, prop: URIRef, data: Graph) -> list[Any]:
        found: list[Any] = []
        for p in sorted(self.tbox.subproperties_or_self(prop)):
            found.extend(data.objects(x, p))
            if p in self.tbox.symmetric:
                found.extend(data.subjects(p, x))
            for inverse in sorted(self.tbox.inverses.get(p, ())):
                found.extend(data.subjects(inverse, x))
        unique = []
        for node in found:
            if node not in unique:
                unique.append(node)
        return sorted(unique, key=str)

    # ------------------------------------------------------------- rendering
    def edges(self, witness: Witness) -> list[dict[str, str]]:
        """Flatten a witness into the triples that made the condition true."""
        rows: list[dict[str, str]] = []

        def walk(w: Witness) -> None:
            if w.kind in ("some", "value"):
                rows.append({
                    "subject": self.kb.label(w.individual),
                    "property": self.kb.label(w.prop),
                    "object": self.kb.label(w.target),
                    "object_is": self._class_of(w),
                })
            elif w.kind == "entailed":
                rows.append({
                    "subject": self.kb.label(w.individual),
                    "property": self.kb.label(w.prop),
                    "object": f"some {self.eo.render(w.target)}",
                    "object_is": f"entailed: every {self.kb.label(w.cls)} has one",
                })
            for child in w.children:
                walk(child)

        walk(witness)
        return rows

    def _class_of(self, w: Witness) -> str:
        """Name of the class the filler was shown to belong to (first named class found)."""
        stack = list(w.children)
        names: list[str] = []
        while stack:
            child = stack.pop(0)
            if child.kind in ("asserted", "definition") and child.cls is not None:
                names.append(self.kb.label(child.cls))
            elif child.kind in ("and", "or"):
                stack = list(child.children) + stack
        return " and ".join(dict.fromkeys(names))

    def describe(self, classification: Classification) -> list[dict[str, Any]]:
        """JSON-friendly justification: one entry per matched sufficiency condition."""
        out = []
        for cls in sorted(classification.direct, key=self.kb.label):
            for witness in classification.direct[cls]:
                out.append({
                    "class": self.kb.label(cls),
                    "class_iri": str(cls),
                    "condition": self.eo.render(witness.expression),
                    "edges": self.edges(witness),
                })
        return out


class OwlRLReasoner:
    """Reference reasoner: OWL 2 RL materialisation (owlrl) over TBox + the individual's neighbourhood."""

    engine = "owlrl"
    # Triples with these predicates are copied but not followed: classes are already
    # in the TBox, and the user node links to every question and explanation of the
    # session, which would pull unrelated explanations into the neighbourhood.
    NO_EXPAND = {RDF.type, EO.asks, EO.consumes}

    def __init__(self, kb: KnowledgeBase, eo: EOIntrospector, max_depth: int = 6) -> None:
        self.kb = kb
        self.eo = eo
        self.max_depth = max_depth
        self.explanation_classes = eo.explanation_classes()
        self.tbox_supers = _TBox(kb.ontology)
        # Logical axioms only: annotation literals do not affect class membership
        # and would only slow the materialisation down.
        self.tbox = Graph()
        for s, p, o in kb.ontology:
            if not isinstance(o, Literal):
                self.tbox.add((s, p, o))

    def neighbourhood(self, individual: URIRef, data: Graph | None = None) -> Graph:
        """Outgoing closure of the individual (resource-valued triples), up to max_depth hops."""
        data = data if data is not None else self.kb.asserted
        sub = Graph()
        seen = {individual}
        frontier = [(individual, 0)]
        while frontier:
            node, depth = frontier.pop()
            for p, o in data.predicate_objects(node):
                if isinstance(o, Literal):
                    continue
                sub.add((node, p, o))
                if p in self.NO_EXPAND or depth >= self.max_depth or o in seen:
                    continue
                if isinstance(o, (URIRef, BNode)) and (o, None, None) not in self.kb.ontology:
                    seen.add(o)
                    frontier.append((o, depth + 1))
        return sub

    def classify(self, individual: URIRef, data: Graph | None = None, whole_graph: bool = False) -> Classification:
        start = time.perf_counter()
        work = Graph()
        for triple in self.tbox:
            work.add(triple)
        if whole_graph:
            source = data if data is not None else self.kb.asserted
            for s, p, o in source.triples((None, None, None)):
                if not isinstance(o, Literal):
                    work.add((s, p, o))
        else:
            for triple in self.neighbourhood(individual, data):
                work.add(triple)
        owlrl.DeductiveClosure(owlrl.OWLRL_Semantics, axiomatic_triples=False, datatype_axioms=False).expand(work)
        inferred = {t for t in work.objects(individual, RDF.type) if t in self.explanation_classes}
        most_specific = {c for c in inferred if not (self.tbox_supers.subs.get(c, set()) & inferred)}
        return Classification(individual, inferred, {}, most_specific,
                              (time.perf_counter() - start) * 1000, self.engine)


    def classify_many(self, individuals: list[URIRef], data: Graph | None = None) -> dict[URIRef, set[URIRef]]:
        """Classify several individuals with ONE materialisation over the union of their neighbourhoods.

        owlrl spends a few seconds per run regardless of how small the data is, so
        batch classification is what makes checking a whole session practical.
        """
        work = Graph()
        for triple in self.tbox:
            work.add(triple)
        for individual in individuals:
            for triple in self.neighbourhood(individual, data):
                work.add(triple)
        owlrl.DeductiveClosure(owlrl.OWLRL_Semantics, axiomatic_triples=False, datatype_axioms=False).expand(work)
        return {i: {t for t in work.objects(i, RDF.type) if t in self.explanation_classes} for i in individuals}


