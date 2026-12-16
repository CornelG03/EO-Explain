
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from rdflib import Literal, URIRef
from rdflib.namespace import RDF, RDFS, XSD

from .kg import (EO, KB, PROV, RUN, SIO_HAS_ATTRIBUTE, SIO_HAS_DATA_ITEM, SIO_HAS_INPUT, SIO_HAS_OUTPUT,
                 SIO_HAS_VALUE, SIO_IN_RELATION_TO, SIO_IS_OUTPUT_OF, SIO_IS_PART_OF, T2D, KnowledgeBase,
                 to_python)
from .ontology import SUBTYPE_IRIS, TYPE_IRIS, EOIntrospector
from .recommender import (BOOLEAN_KEYS, CONTEXT_KEYS, INPUT_KEYS, NUMERIC_KEYS, Option, Recommendation,
                          Recommender, Rule, fmt_number, fmt_score)

SUPPORTED = [
    "rationale", "trace_based", "contrastive", "counterfactual", "scientific", "statistical",
    "case_based", "contextual", "everyday", "data", "impact", "responsibility",
]
UNSUPPORTED_REASONS = {
    "simulation_based": (
        "A simulation-based explanation needs a model that can imitate the course of the disease under "
        "treatment. This prototype only evaluates guideline rules; it has no simulation or outcome-prediction "
        "model, so it cannot project what would happen if the recommendation were followed."
    ),
    "fairness": (
        "A fairness explanation needs a statement about bias for the recommendation, or the dataset it was "
        "derived from. The rule base of this prototype has not been audited for bias, so the system has "
        "nothing truthful to say here beyond that."
    ),
    "safety_performance": (
        "A safety-and-performance explanation needs documented evidence of how the system was validated for "
        "its intended use. This is a course prototype: its software is covered by automated tests, but it "
        "has had no clinical validation, and it must not be relied on for treatment decisions."
    ),
}


@dataclass
class Component:
    role: str          # what it is in the explanation ("Fact", "Foil", "Trial finding" ...)
    eo_class: str      # label of the EO / SIO class it instantiates
    label: str
    iri: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "eo_class": self.eo_class, "label": self.label, "iri": self.iri}


@dataclass
class Draft:
    type_key: str
    intended: URIRef | None
    headline: str
    sections: list[dict[str, Any]] = field(default_factory=list)
    components: list[Component] = field(default_factory=list)
    triples: list[tuple[Any, Any, Any]] = field(default_factory=list)
    based_on: list[URIRef] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    supported: bool = True
    subtype: str | None = None
    note: str | None = None

    # -- small builders ------------------------------------------------------
    def p(self, text: str) -> None:
        self.sections.append({"kind": "p", "text": text})
        self.facts.append(text)

    def ul(self, title: str, items: list[str]) -> None:
        if items:
            self.sections.append({"kind": "ul", "title": title, "items": items})
            self.facts.extend(items)

    def ol(self, title: str, items: list[str]) -> None:
        if items:
            self.sections.append({"kind": "ol", "title": title, "items": items})
            self.facts.extend(items)

    def caveat(self, text: str) -> None:
        self.sections.append({"kind": "caveat", "text": text})

    def plain_text(self) -> str:
        lines = [self.headline]
        for s in self.sections:
            if s["kind"] in ("p", "caveat"):
                lines.append(s["text"])
            else:
                lines.append(s["title"])
                for i, item in enumerate(s["items"], start=1):
                    lines.append(f"  {i}. {item}" if s["kind"] == "ol" else f"  - {item}")
        return "\n".join(lines)


@dataclass
class PatientContext:
    pid: str
    patient: URIRef
    record: URIRef
    label: str
    vignette: str
    features: dict[str, Any]          # input features
    rec: Recommendation
    rec_iri: URIRef
    task_iri: URIRef
    engine_iri: URIRef
    trace_iri: URIRef


def cap(text: str) -> str:
    """Capitalise the first letter, except in terms such as 'eGFR' or 'HbA1c'."""
    if len(text) > 1 and text[0].islower() and text[1].isupper():
        return text
    return text[:1].upper() + text[1:] if text else text


def plural(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def join_and(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def pct(part: int, whole: int) -> str:
    return f"{round(100 * part / whole)}%" if whole else "n/a"


class ExplanationBuilder:
    """Builds drafts; owns the patient contexts and the IRI counter of the session."""

    def __init__(self, kb: KnowledgeBase, recommender: Recommender, eo: EOIntrospector) -> None:
        self.kb = kb
        self.recommender = recommender
        self.eo = eo
        self.contexts: dict[str, PatientContext] = {}
        self._counter = 0
        self._generators: dict[str, Callable[[PatientContext, URIRef, dict[str, Any]], Draft]] = {
            "rationale": self._rationale,
            "trace_based": self._trace,
            "contrastive": self._contrastive,
            "counterfactual": self._counterfactual,
            "scientific": self._scientific,
            "statistical": self._statistical,
            "case_based": self._case_based,
            "contextual": self._contextual,
            "everyday": self._everyday,
            "data": self._data,
            "impact": self._impact,
            "responsibility": self._responsibility,
        }

    # ------------------------------------------------------------ patients
    def patient_ids(self) -> list[str]:
        rows = self.kb.query("SELECT ?p WHERE { ?p a t2d:Patient } ORDER BY ?p")
        return [str(r["p"]).rsplit("#", 1)[-1] for r in rows]

    def load_features(self, pid: str) -> dict[str, Any]:
        rows = self.kb.query(
            """SELECT ?key ?v WHERE { ?o t2d:forRecord ?rec ; t2d:ofFeature ?f ; sio:SIO_000300 ?v .
                                      ?f t2d:featureKey ?key }""",
            rec=KB[f"{pid}_record"],
        )
        features = {str(r["key"]): to_python(r["v"]) for r in rows}
        if not features:
            raise KeyError(f"unknown patient {pid!r}")
        return features

    def context(self, pid: str) -> PatientContext:
        """Run the recommender for a patient (once) and record the result in the session graph."""
        if pid in self.contexts:
            return self.contexts[pid]
        features = self.load_features(pid)
        rec = self.recommender.recommend(features)
        patient, record = KB[pid], KB[f"{pid}_record"]
        ctx = PatientContext(
            pid=pid, patient=patient, record=record,
            label=str(self.kb.value(patient, RDFS.label)), vignette=str(self.kb.value(patient, T2D.vignette)),
            features=features, rec=rec, rec_iri=RUN[f"rec_{pid}"], task_iri=RUN[f"task_{pid}"],
            engine_iri=RUN[f"engine_{pid}"], trace_iri=RUN[f"trace_{pid}"],
        )
        top = rec.top.drug.label if rec.top else "no option"
        t: list[tuple[Any, Any, Any]] = [
            (ctx.rec_iri, RDF.type, EO.SystemRecommendation),
            (ctx.rec_iri, RDFS.label, Literal(f"Recommendation for patient {pid}: {top}")),
            (ctx.rec_iri, T2D.forRecord, record),
            (ctx.rec_iri, SIO_HAS_DATA_ITEM, record),
            (ctx.rec_iri, PROV.wasGeneratedBy, ctx.task_iri),
            (ctx.task_iri, RDF.type, EO.DeductiveTask),
            (ctx.task_iri, RDFS.label, Literal(f"evaluation of the guideline rules for patient {pid}")),
            (ctx.task_iri, SIO_HAS_INPUT, record),
            (ctx.task_iri, PROV.used, ctx.engine_iri),
            (ctx.engine_iri, RDF.type, EO.KnowledgeBasedSystems),
            (ctx.engine_iri, RDFS.label, Literal(f"run of the guideline rule engine for patient {pid}")),
            (ctx.engine_iri, PROV.wasDerivedFrom, KB.RuleEngine),
            (ctx.engine_iri, SIO_HAS_OUTPUT, ctx.trace_iri),
            (ctx.trace_iri, RDF.type, EO.SystemTrace),
            (ctx.trace_iri, RDFS.label, Literal(f"execution trace for patient {pid} ({len(rec.steps)} steps)")),
        ]
        if rec.top:
            t.append((ctx.rec_iri, T2D.recommendsClass, rec.top.drug.iri))
        rules_by_id = {r.rule_id: r for r in self.recommender.rules}
        for s in rec.steps:
            node = RUN[f"trace_{pid}_s{s['n']}"]
            t += [(ctx.trace_iri, T2D.hasStep, node), (node, RDF.type, T2D.TraceStep),
                  (node, T2D.order, Literal(s["n"])), (node, RDFS.label, Literal(s["text"]))]
            if s.get("rule_id"):
                t.append((node, T2D.appliesRule, rules_by_id[s["rule_id"]].iri))
                t.append((node, T2D.fired, Literal(bool(s["fired"]))))
        for option in rec.options.values():
            node = RUN[f"option_{pid}_{option.drug.code}"]
            t += [(node, RDF.type, T2D.RankedOption), (node, T2D.forRecord, record),
                  (node, T2D.aboutDrugClass, option.drug.iri),
                  (node, T2D.score, Literal(option.score, datatype=XSD.decimal)),
                  (node, T2D.excluded, Literal(option.excluded))]
            if option.rank is not None:
                t.append((node, T2D.rank, Literal(option.rank)))
        self.kb.add_session(t)
        self.contexts[pid] = ctx
        return ctx

    # ------------------------------------------------------------- building
    def next_id(self) -> int:
        self._counter += 1
        return self._counter

    def build(self, type_key: str, ctx: PatientContext, expl: URIRef, params: dict[str, Any]) -> Draft:
        if type_key in UNSUPPORTED_REASONS:
            return self._unsupported(type_key)
        if ctx.rec.top is None:
            draft = Draft(type_key, None, "The system makes no recommendation for this patient.", supported=False)
            draft.p("No option has a positive score, so there is nothing to explain.")
            return draft
        return self._generators[type_key](ctx, expl, params)

    def _unsupported(self, type_key: str) -> Draft:
        t = self.eo.get(type_key)
        draft = Draft(type_key, None, f"This system cannot give a {t.label.lower()}.", supported=False)
        draft.p(UNSUPPORTED_REASONS[type_key])
        if t.conditions:
            draft.ul("What the Explanation Ontology requires for this type (sufficiency condition)", t.conditions[:2])
        return draft

    def _statement(self, draft: Draft, ctx: PatientContext, expl: URIRef, suffix: str, label: str,
                   based: bool = True) -> URIRef:
        """Mint the explanation-specific system statement (an eo:SystemRecommendation)."""
        stmt = URIRef(f"{expl}_{suffix}")
        draft.triples += [
            (stmt, RDF.type, EO.SystemRecommendation),
            (stmt, RDFS.label, Literal(label)),
            (stmt, PROV.wasDerivedFrom, ctx.rec_iri),
            (stmt, T2D.forRecord, ctx.record),
        ]
        if based:
            draft.based_on.append(stmt)
        draft.components.append(Component("System statement", "System Recommendation", label, str(stmt)))
        return stmt

    def _rule_sentence(self, rule: Rule, weight: float | None = None) -> str:
        text = f"{cap(rule.reason)} ({rule.reference()}"
        if weight is not None:
            text += f"; contributes {fmt_score(weight)}"
        return text + ")."

    # ============================================================ rationale
    def _rationale(self, ctx: PatientContext, expl: URIRef, params: dict[str, Any]) -> Draft:
        rec, top = ctx.rec, ctx.rec.top
        supporters = sorted(top.supporters(), key=lambda rw: -rw[1])
        main = supporters[0][0]
        draft = Draft("rationale", TYPE_IRIS["rationale"],
                      f"{cap(top.drug.np)} is recommended mainly because {main.reason}.")
        draft.ul(f"Reasons that count for {top.drug.label}", [self._rule_sentence(r, w) for r, w in supporters])
        draft.ul("What counted against it", [self._rule_sentence(r, w) for r, w in top.detractors()])
        excluded = [o for o in rec.options.values() if o.excluded]
        draft.ul("Options ruled out for this patient", [
            f"{cap(o.drug.label)}: {join_and([r.reason for r in o.excluded_by])} ({o.excluded_by[0].reference()})."
            for o in excluded])
        alternatives = rec.alternatives()
        if alternatives:
            draft.p("Next-best option" + ("s" if len(alternatives) > 1 else "") + ": " + join_and(
                [f"{o.drug.label} (score {o.score:.1f})" for o in alternatives[:2]])
                + f". {cap(top.drug.label)} scores {top.score:.1f}.")
        if rec.tie_broken:
            draft.p(f"{cap(top.drug.label)} was tied with another option; the tie was broken by the system's fixed "
                    "order, which puts oral agents first.")
        summary = URIRef(f"{expl}_reasons")
        label = f"Decisive reasons for recommending {top.drug.label} to patient {ctx.pid}"
        draft.triples += [
            (summary, RDF.type, EO.ModelExplanationOutput),
            (summary, RDFS.label, Literal(label)),
            (summary, SIO_IS_OUTPUT_OF, KB.ReasonSummariser),
            (summary, PROV.wasDerivedFrom, ctx.rec_iri),
            (summary, T2D.recommendsClass, top.drug.iri),
        ]
        for rule, _ in supporters + top.detractors():
            draft.triples.append((summary, T2D.refersToRule, rule.iri))
        draft.based_on.append(summary)
        draft.components.append(Component("Reason summary", "Model Explanation Output", label, str(summary)))
        draft.components.append(Component("Produced by", "Providing Rationale Method",
                                          self.kb.label(KB.ReasonSummariser), str(KB.ReasonSummariser)))
        for rule, w in supporters:
            draft.components.append(Component("Decisive rule", "Knowledge", f"{rule.rule_id}: {rule.label}", str(rule.iri)))
        return draft

    # =========================================================== trace based
    def _trace(self, ctx: PatientContext, expl: URIRef, params: dict[str, Any]) -> Draft:
        rec, top = ctx.rec, ctx.rec.top
        fired = rec.fired_rules()
        draft = Draft("trace_based", TYPE_IRIS["trace_based"],
                      f"The rule engine reached {top.drug.label} in {len(rec.steps)} steps: it evaluated "
                      f"{len(rec.outcomes)} rules, of which {len(fired)} fired.")
        draft.ol("Steps executed, in order", [s["text"] for s in rec.steps])
        draft.based_on.append(ctx.rec_iri)
        draft.components += [
            Component("Recommendation", "System Recommendation", self.kb.label(ctx.rec_iri), str(ctx.rec_iri)),
            Component("Generated by", "Deductive Task", self.kb.label(ctx.task_iri), str(ctx.task_iri)),
            Component("Method used", "Knowledge based Systems", self.kb.label(ctx.engine_iri), str(ctx.engine_iri)),
            Component("Trace", "System Trace", self.kb.label(ctx.trace_iri), str(ctx.trace_iri)),
        ]
        return draft

    # =========================================================== contrastive
    def _pick_fact_and_foil(self, ctx: PatientContext, mentioned: list[str]) -> tuple[Option, Option, str | None]:
        rec, top = ctx.rec, ctx.rec.top
        others = [o for o in rec.ranking if o is not top]
        second = others[0] if others else None
        mentioned = [m for i, m in enumerate(mentioned) if m in rec.options and m not in mentioned[:i]]
        if not mentioned:
            return top, second, (f"No alternative was named, so {top.drug.label} is compared with the next-best "
                                 f"option, {second.drug.label}.")
        if mentioned == [top.drug.code]:
            return top, second, (f"{cap(top.drug.label)} is in fact what the system recommends; it is compared "
                                 f"here with the next-best option, {second.drug.label}.")
        if top.drug.code in mentioned:
            foil_code = next(m for m in mentioned if m != top.drug.code)
            return top, rec.option(foil_code), None
        if len(mentioned) == 1:
            return top, rec.option(mentioned[0]), None
        a, b = rec.option(mentioned[0]), rec.option(mentioned[1])

        def key(o: Option) -> tuple[int, float, int]:
            return (1 if o.excluded else 0, -o.score, o.drug.tie_break)

        fact, foil = sorted([a, b], key=key)
        return fact, foil, (f"Neither is the system's first choice for this patient (that is {top.drug.label}); "
                            "the two named options are compared with each other.")

    def _contrastive(self, ctx: PatientContext, expl: URIRef, params: dict[str, Any]) -> Draft:
        rec = ctx.rec
        fact, foil, note = self._pick_fact_and_foil(ctx, list(params.get("drugs", [])))
        A, B = fact.drug.label, foil.drug.label
        if foil.excluded:
            headline = f"{cap(fact.drug.np)} rather than {foil.drug.np}: {B} is ruled out for this patient."
        else:
            headline = (f"{cap(fact.drug.np)} rather than {foil.drug.np}: for this patient {A} scores "
                        f"{fact.score:.1f} and {B} {foil.score:.1f}.")
        draft = Draft("contrastive", TYPE_IRIS["contrastive"], headline, note=note)
        if note:
            draft.p(note)

        fact_items: list[tuple[str, Rule | None]] = [(self._rule_sentence(r, w), r) for r, w in fact.supporters()]
        if not fact_items:
            fact_items = [(f"No rule in the knowledge base speaks for {A} for this patient (score {fact.score:.1f}), "
                           f"but none rules it out either.", None)]
        foil_items: list[tuple[str, Rule | None]] = []
        for rule in foil.excluded_by:
            foil_items.append((f"{cap(B)} is ruled out: {rule.reason} ({rule.reference()}).", rule))
        for rule, weight in foil.detractors():
            foil_items.append((f"Against {B}: {rule.reason} ({rule.reference()}; contributes {fmt_score(weight)}).", rule))
        for outcome in rec.outcomes:
            weight = outcome.rule.weight_for(foil.drug.code)
            if not outcome.fired and weight > 0 and outcome.rule.kind == "indication":
                needs = join_and([c.describe() for c in outcome.failed])
                found = join_and([c.observed(rec.features) for c in outcome.failed])
                foil_items.append((f"{cap(B)} would gain {fmt_score(weight)} from {outcome.rule.rule_id}, but that "
                                   f"rule requires that {needs} (recorded: {found}).", outcome.rule))
        for rule, weight in foil.supporters():
            foil_items.append((f"In favour of {B}, but not enough: {rule.reason} ({rule.reference()}; contributes "
                               f"{fmt_score(weight)}).", rule))
        if not foil_items:
            foil_items.append((f"No rule in the knowledge base gives {B} priority for this patient's profile "
                               f"(score {foil.score:.1f}).", None))
        drawbacks = self.kb.query(
            "SELECT ?c ?label WHERE { ?c a t2d:Risk ; t2d:aboutDrugClass ?cls ; rdfs:label ?label } ORDER BY ?c",
            cls=foil.drug.iri)
        foil_sources: dict[str, Any] = {}
        for row in drawbacks[:2]:
            text = f"Known drawback of {B}: {str(row['label'])[0].lower()}{str(row['label'])[1:]}"
            foil_items.append((text, None))
            foil_sources[text] = row["c"]
        draft.ul(f"Facts that support {A}", [t for t, _ in fact_items])
        draft.ul(f"Why not {B} (the foil)", [t for t, _ in foil_items])
        extras = [o for o in fact.detractors()]
        draft.ul(f"What counted against {A}", [self._rule_sentence(r, w) for r, w in extras])

        stmt_a = self._statement(draft, ctx, expl, "stmtA", f"{cap(A)} is the preferred option for patient {ctx.pid}")
        verdict = "is ruled out" if foil.excluded else "is not the preferred option"
        stmt_b = self._statement(draft, ctx, expl, "stmtB", f"{cap(B)} {verdict} for patient {ctx.pid}")
        draft.triples += [(stmt_a, T2D.recommendsClass, fact.drug.iri), (stmt_b, T2D.aboutDrugClass, foil.drug.iri)]
        for i, (text, rule) in enumerate(fact_items, start=1):
            node = URIRef(f"{expl}_fact{i}")
            draft.triples += [(node, RDF.type, EO.Fact), (node, RDFS.label, Literal(text)), (stmt_a, PROV.used, node)]
            if rule is not None:
                draft.triples.append((node, T2D.refersToRule, rule.iri))
            draft.components.append(Component("Fact", "Fact", text, str(node)))
        for i, (text, rule) in enumerate(foil_items, start=1):
            node = URIRef(f"{expl}_foil{i}")
            draft.triples += [(node, RDF.type, EO.Foil), (node, RDFS.label, Literal(text)), (stmt_b, PROV.used, node)]
            if rule is not None:
                draft.triples.append((node, T2D.refersToRule, rule.iri))
            if text in foil_sources:
                draft.triples.append((node, PROV.wasDerivedFrom, foil_sources[text]))
            draft.components.append(Component("Foil", "Foil", text, str(node)))
        return draft

    # ======================================================== counterfactual
    def _counterfactual(self, ctx: PatientContext, expl: URIRef, params: dict[str, Any]) -> Draft:
        changes: dict[str, Any] = {k: v for k, v in params.get("changes", {}).items() if k in INPUT_KEYS}
        feats = self.recommender.features
        if not changes:
            draft = Draft("counterfactual", None,
                          "I could not tell which patient characteristic to change.", supported=False)
            draft.p("A what-if question needs a characteristic and, for numbers, a value. Examples: "
                    "'What if the eGFR were 25?', 'What if the patient had heart failure?', "
                    "'What if cost were not a concern?'.")
            draft.ul("Characteristics this system can vary", [feats[k].label for k in INPUT_KEYS])
            draft.note = "missing-parameters"
            return draft
        same = [k for k, v in changes.items() if ctx.features[k] == v]
        modified = dict(ctx.features)
        modified.update(changes)
        base, new = ctx.rec, self.recommender.recommend(modified)
        change_text = join_and([
            f"{feats[k].phrase(v)} (recorded: {feats[k].fmt(ctx.features[k])})" for k, v in changes.items()])
        old_top = base.top.drug.np
        new_top = new.top.drug.np if new.top else "no option"
        if new_top != old_top:
            headline = f"With {change_text}, the recommendation would change from {old_top} to {new_top}."
        else:
            headline = f"With {change_text}, the recommendation would stay the same: {old_top}."
        draft = Draft("counterfactual", TYPE_IRIS["counterfactual"], headline)
        if same and len(same) == len(changes):
            draft.p("Note: this is already the patient's recorded value, so nothing changes.")
        base_fired = {o.rule.rule_id for o in base.outcomes if o.fired}
        new_fired = {o.rule.rule_id for o in new.outcomes if o.fired}
        rules = {r.rule_id: r for r in self.recommender.rules}
        draft.ul("Rules that would start to apply", [
            f"{rid}: {rules[rid].label} ({rules[rid].reference()})." for rid in sorted(new_fired - base_fired,
                                                                                     key=lambda r: rules[r].order)])
        draft.ul("Rules that would no longer apply", [
            f"{rid}: {rules[rid].label}." for rid in sorted(base_fired - new_fired, key=lambda r: rules[r].order)])
        codes = []
        for option in (base.top, new.top, *base.ranking[:3], *new.ranking[:3]):
            if option is not None and option.drug.code not in codes:
                codes.append(option.drug.code)

        def show(r: Recommendation, code: str) -> str:
            o = r.option(code)
            return "excluded" if o.excluded else f"{o.score:.1f}"

        draft.ul("Scores now and in the what-if case", [
            f"{cap(self.recommender.drugs[c].label)}: {show(base, c)} now, {show(new, c)} in the what-if case."
            for c in codes])
        if new_fired == base_fired:
            draft.p("No rule changes its outcome under this change, so the scores are identical.")

        stmt = self._statement(draft, ctx, expl, "stmt",
                               f"With {change_text}, the system would recommend {new_top} for patient {ctx.pid}")
        if new.top:
            draft.triples.append((stmt, T2D.recommendsClass, new.top.drug.iri))
        for key, value in changes.items():
            node = URIRef(f"{expl}_hyp_{key}")
            label = (f"{feats[key].label} = {feats[key].fmt(value)} (hypothetical; recorded value "
                     f"{feats[key].fmt(ctx.features[key])})")
            literal = Literal(value) if isinstance(value, bool) else Literal(float(value), datatype=XSD.decimal)
            draft.triples += [
                (node, RDF.type, T2D.HypotheticalCharacteristic), (node, RDFS.label, Literal(label)),
                (node, T2D.ofFeature, feats[key].iri), (node, SIO_HAS_VALUE, literal),
                (node, SIO_IN_RELATION_TO, ctx.record), (stmt, PROV.used, node),
            ]
            draft.components.append(Component("Altered input", "Object Characteristic", label, str(node)))
        draft.components.append(Component("Object record", "Object Record", self.kb.label(ctx.record), str(ctx.record)))
        return draft

    # ============================================================ scientific
    def _findings_for(self, ctx: PatientContext) -> list[dict[str, Any]]:
        top = ctx.rec.top
        found: list[dict[str, Any]] = []
        for rule, _ in top.supporters():
            for finding in rule.findings:
                rows = self.kb.query(
                    """SELECT ?label ?result ?trial ?trialLabel ?citation ?n ?pop WHERE {
                         ?finding t2d:aboutDrugClass ?cls ; rdfs:label ?label ; t2d:result ?result ;
                                  prov:wasGeneratedBy ?trial .
                         ?trial rdfs:label ?trialLabel ; t2d:citation ?citation ; t2d:participants ?n ;
                                t2d:population ?pop . }""",
                    finding=finding, cls=top.drug.iri)
                for row in rows:
                    if not any(f["iri"] == finding for f in found):
                        found.append({"iri": finding, "rule": rule, **{k: to_python(v) for k, v in row.items()}})
        return found

    def _scientific(self, ctx: PatientContext, expl: URIRef, params: dict[str, Any]) -> Draft:
        top = ctx.rec.top
        wants_mechanism = params.get("focus") == "mechanism"
        findings = [] if wants_mechanism else self._findings_for(ctx)
        mechanisms = self.kb.query(
            "SELECT ?m ?label WHERE { ?m a t2d:MechanismOfAction ; t2d:aboutDrugClass ?cls ; rdfs:label ?label }",
            cls=top.drug.iri)
        graded = [r for r, _ in top.supporters() if r.kind == "indication"]
        if findings:
            trials = join_and(list(dict.fromkeys(f["trialLabel"] for f in findings)))
            draft = Draft("scientific", SUBTYPE_IRIS["evidence_based"],
                          f"The recommendation of {top.drug.np} is backed by randomised trial evidence: {trials}.",
                          subtype="evidence_based")
            draft.ul("Trial findings linked to the rules that fired for this patient", [
                f"{f['trialLabel']} ({int(f['n']):,} participants; {f['pop']}): {f['result']}. {f['citation']}"
                for f in findings])
            draft.ul("Guideline statements these trials support", list(dict.fromkeys(
                f"{f['rule'].label} ({f['rule'].reference()})." for f in findings)))
            draft.caveat("Each trial tested one specific drug in a selected population; together they support the "
                         "class recommendation, but they do not predict the result for an individual patient.")
            stmt = self._statement(draft, ctx, expl, "stmt",
                                   f"{cap(top.drug.label)} is recommended for patient {ctx.pid} on the basis of published evidence")
            draft.triples.append((stmt, T2D.recommendsClass, top.drug.iri))
            for f in findings:
                draft.based_on.append(f["iri"])
                draft.components.append(Component("Scientific evidence", "Scientific Knowledge", str(f["label"]), str(f["iri"])))
                draft.components.append(Component("Generated by study", "study", str(f["trialLabel"]), str(f["trial"])))
            return draft
        # mechanistic explanation (asked for, or no trial is linked in the knowledge base)
        lead = (f"The biological basis for recommending {top.drug.np} is its mechanism of action."
                if wants_mechanism else
                f"No trial is linked to this recommendation in the knowledge base; its scientific basis here is "
                f"the mechanism of action of {top.drug.label}.")
        draft = Draft("scientific", SUBTYPE_IRIS["mechanistic"], lead, subtype="mechanistic")
        draft.ul("Mechanism of action", [str(m["label"]) for m in mechanisms])
        if not wants_mechanism and graded:
            draft.ul("Guideline basis", [f"{r.label} ({r.reference()})." for r in graded])
            if any(r.grade == "E" for r in graded):
                draft.caveat("Evidence grade E in the ADA Standards of Care means expert consensus or clinical "
                             "experience rather than trial evidence.")
        stmt = self._statement(draft, ctx, expl, "stmt",
                               f"{cap(top.drug.label)} is recommended for patient {ctx.pid}; its effect is explained by its mechanism of action")
        draft.triples.append((stmt, T2D.recommendsClass, top.drug.iri))
        for m in mechanisms:
            draft.based_on.append(m["m"])
            draft.components.append(Component("Mechanism of action", "Scientific Knowledge", str(m["label"]), str(m["m"])))
        draft.components.append(Component("Generated by", "Scientific Method", self.kb.label(KB.Pharmacology), str(KB.Pharmacology)))
        return draft

    # =========================================================== statistical
    PROFILE_KEYS = ["ascvd", "hf", "ckd", "obese", "veryHighA1c"]
    PROFILE_LABELS = {"ascvd": "ASCVD", "hf": "heart failure", "ckd": "chronic kidney disease",
                      "obese": "obesity (BMI 30 or above)", "veryHighA1c": "HbA1c above 10%"}

    def _profile(self, ctx: PatientContext) -> dict[str, bool]:
        f = ctx.rec.features
        return {"ascvd": f["ascvd"], "hf": f["hf"], "ckd": f["ckd"], "obese": f["bmi"] >= 30,
                "veryHighA1c": f["a1c"] > 10}

    def _cohort_counts(self, profile: dict[str, bool], keys: list[str]) -> list[dict[str, Any]]:
        filters = " ".join(f"?c t2d:{k} {'true' if profile[k] else 'false'} ." for k in keys)
        rows = self.kb.query(
            f"""SELECT ?cls (COUNT(?c) AS ?n) (SUM(IF(?goal, 1, 0)) AS ?reached) WHERE {{
                  ?c a t2d:PriorCase ; t2d:received ?cls ; t2d:reachedGoal ?goal . {filters}
                }} GROUP BY ?cls ORDER BY DESC(?n)""")
        return [{"cls": r["cls"], "n": int(r["n"]), "reached": int(r["reached"])} for r in rows if r.get("cls") is not None]

    def _statistical(self, ctx: PatientContext, expl: URIRef, params: dict[str, Any]) -> Draft:
        top = ctx.rec.top
        profile = self._profile(ctx)
        total_all = int(self.kb.query("SELECT (COUNT(?c) AS ?n) WHERE { ?c a t2d:PriorCase }")[0]["n"])
        ladder = [(self.PROFILE_KEYS, "the same profile"), (["ascvd", "hf", "ckd"], "the same heart and kidney profile"),
                  ([], "any profile")]
        for keys, scope in ladder:
            counts = self._cohort_counts(profile, keys)
            n = sum(c["n"] for c in counts)
            if n >= 10 or not keys:
                break
        on_top = next((c for c in counts if c["cls"] == top.drug.iri), {"n": 0, "reached": 0})
        other_n = n - on_top["n"]
        other_reached = sum(c["reached"] for c in counts) - on_top["reached"]
        profile_text = "; ".join(f"{self.PROFILE_LABELS[k]}: {'yes' if profile[k] else 'no'}" for k in keys) or "all cases"
        headline = (f"In the demonstration cohort, {on_top['n']} of {n} prior cases with {scope} "
                    f"({pct(on_top['n'], n)}) received {top.drug.np}.")
        draft = Draft("statistical", TYPE_IRIS["statistical"], headline)
        stats: list[tuple[str, float]] = [
            (f"{n} of {total_all} prior cases share {scope} ({profile_text}).", float(n)),
            (f"{on_top['n']} of these {n} ({pct(on_top['n'], n)}) received {top.drug.np}.",
             round(100 * on_top["n"] / n, 1) if n else 0.0),
        ]
        if on_top["n"]:
            stats.append((f"{on_top['reached']} of the {on_top['n']} on {top.drug.label} "
                          f"({pct(on_top['reached'], on_top['n'])}) reached their HbA1c goal at 12 months.",
                          round(100 * on_top["reached"] / on_top["n"], 1)))
        if other_n:
            stats.append((f"{other_reached} of the {other_n} who received something else "
                          f"({pct(other_reached, other_n)}) reached their HbA1c goal at 12 months.",
                          round(100 * other_reached / other_n, 1)))
        draft.ul("Numbers", [s for s, _ in stats])
        draft.ul("Treatments received in this group", [
            f"{cap(self.kb.label(c['cls']))}: {c['n']} ({pct(c['n'], n)})." for c in counts])
        draft.caveat("The cohort is SYNTHETIC: treatments and outcomes were simulated to demonstrate how a "
                     "statistical explanation is built. The numbers are not clinical evidence.")
        stmt = self._statement(draft, ctx, expl, "stmt",
                               f"Cohort statistics for {top.drug.label} in prior cases resembling patient {ctx.pid}")
        task = URIRef(f"{expl}_task")
        draft.triples += [
            (stmt, PROV.wasGeneratedBy, task), (task, RDF.type, EO.InductiveTask),
            (task, RDFS.label, Literal(f"cohort analysis for patient {ctx.pid}")),
            (task, PROV.used, KB.CohortAggregation),
        ]
        draft.components.append(Component("Generated by", "Inductive Task", f"cohort analysis for patient {ctx.pid}", str(task)))
        for i, (text, value) in enumerate(stats, start=1):
            node = URIRef(f"{expl}_stat{i}")
            draft.triples += [
                (node, RDF.type, T2D.CohortStatistic), (node, RDFS.label, Literal(text)),
                (node, SIO_HAS_VALUE, Literal(value, datatype=XSD.decimal)),
                (node, SIO_IN_RELATION_TO, ctx.record), (task, SIO_HAS_OUTPUT, node),
            ]
            draft.components.append(Component("Numerical evidence", "Numerical Evidence", text, str(node)))
        return draft

    # ============================================================ case based
    def _similar_cases(self, ctx: PatientContext, k: int = 5) -> list[dict[str, Any]]:
        rows = self.kb.query(
            """SELECT ?c ?age ?a1c ?egfr ?bmi ?ascvd ?hf ?albuminuria ?mtcHistory ?pancreatitisHistory
                      ?costSensitive ?prefersOral ?hypoglycemiaConcern ?received ?goal WHERE {
                 ?c a t2d:PriorCase ; t2d:age ?age ; t2d:a1c ?a1c ; t2d:egfr ?egfr ; t2d:bmi ?bmi ;
                    t2d:ascvd ?ascvd ; t2d:hf ?hf ; t2d:albuminuria ?albuminuria ; t2d:mtcHistory ?mtcHistory ;
                    t2d:pancreatitisHistory ?pancreatitisHistory ; t2d:costSensitive ?costSensitive ;
                    t2d:prefersOral ?prefersOral ; t2d:hypoglycemiaConcern ?hypoglycemiaConcern ;
                    t2d:received ?received ; t2d:reachedGoal ?goal . }""")
        cases = [{k2: (v if k2 in ("c", "received") else to_python(v)) for k2, v in r.items()} for r in rows]
        ranges = {key: (max(c[key] for c in cases) - min(c[key] for c in cases)) or 1.0 for key in NUMERIC_KEYS}
        me = ctx.features
        for case in cases:
            dist = sum(abs(case[key] - me[key]) / ranges[key] for key in NUMERIC_KEYS)
            dist += sum(1.0 for key in BOOLEAN_KEYS if bool(case[key]) != bool(me[key]))
            case["similarity"] = 1.0 - dist / len(INPUT_KEYS)          # Gower similarity
        cases.sort(key=lambda c: (-c["similarity"], str(c["c"])))
        return cases[:k]

    def _case_based(self, ctx: PatientContext, expl: URIRef, params: dict[str, Any]) -> Draft:
        top = ctx.rec.top
        feats = self.recommender.features
        cases = self._similar_cases(ctx)
        same = sum(1 for c in cases if c["received"] == top.drug.iri)
        items = []
        engine_same = 0
        for c in cases:
            flags = [feats[k].label for k in BOOLEAN_KEYS if c[k]]
            own = self.recommender.recommend({k: c[k] for k in INPUT_KEYS}).top
            engine_same += int(own is not None and own.drug.code == top.drug.code)
            items.append(
                f"{self.kb.label(c['c']).replace('prior case ', 'Case ')} (similarity {c['similarity']:.2f}): age "
                f"{fmt_number(c['age'])}, HbA1c {fmt_number(c['a1c'])}%, eGFR {fmt_number(c['egfr'])}, BMI "
                f"{fmt_number(c['bmi'])}" + ("; " + "; ".join(flags) if flags else "")
                + f". Received {self.kb.label(c['received'])}; reached HbA1c goal at 12 months: "
                + ("yes" if c["goal"] else "no")
                + f". The rule engine's own recommendation for this case: {own.drug.label if own else 'none'}.")
        draft = Draft("case_based", TYPE_IRIS["case_based"],
                      f"{same} of the {len(cases)} most similar prior cases received {top.drug.np}; the rule "
                      f"engine would recommend it for {engine_same} of them.")
        draft.ul("Most similar prior cases", items)
        if engine_same < len(cases):
            draft.p("Overall similarity is not the same as agreement on the decisive characteristic: a case can "
                    "resemble this patient on most values and still differ on the one a rule tests (for example "
                    "a BMI just above 30 or an eGFR just below 60).")
        draft.p("Similarity is one minus the Gower distance over the twelve recorded characteristics (numeric "
                "values scaled by their range in the cohort, yes/no values compared for equality).")
        draft.caveat("The cohort is SYNTHETIC: these cases were simulated to demonstrate how a case-based "
                     "explanation is built. They are not real patients.")
        stmt = self._statement(draft, ctx, expl, "stmt",
                               f"Prior cases most similar to patient {ctx.pid} and the treatment they received")
        task, method = URIRef(f"{expl}_task"), URIRef(f"{expl}_retrieval")
        draft.triples += [
            (stmt, PROV.wasGeneratedBy, task), (task, RDF.type, EO.LookupTask),
            (task, RDFS.label, Literal(f"similar-case lookup for patient {ctx.pid}")),
            (task, PROV.used, method), (method, RDF.type, EO.ArtificialIntelligenceMethod),
            (method, RDFS.label, Literal(f"nearest-neighbour retrieval run for patient {ctx.pid}")),
            (method, PROV.wasDerivedFrom, KB.SimilarCaseRetrieval),
        ]
        draft.components.append(Component("Generated by", "Lookup Task", f"similar-case lookup for patient {ctx.pid}", str(task)))
        draft.components.append(Component("Method used", "AI Method", "nearest-neighbour retrieval (Gower distance)", str(method)))
        for c in cases:
            draft.triples += [(stmt, SIO_HAS_DATA_ITEM, c["c"]), (method, SIO_HAS_INPUT, c["c"])]
            draft.components.append(Component("Prior case", "Object Record", self.kb.label(c["c"]), str(c["c"])))
        return draft

    # ============================================================ contextual
    def _contextual(self, ctx: PatientContext, expl: URIRef, params: dict[str, Any]) -> Draft:
        rec, top = ctx.rec, ctx.rec.top
        feats = self.recommender.features
        present = [k for k in CONTEXT_KEYS if ctx.features[k]]
        context_rules = [o.rule for o in rec.outcomes if o.fired and o.rule.kind == "context"]
        neutral = dict(ctx.features)
        for k in CONTEXT_KEYS:
            neutral[k] = False
        without = self.recommender.recommend(neutral)
        without_top = without.top.drug.label if without.top else "no option"
        if present:
            headline = ("Beyond the clinical findings, the system took the patient's recorded circumstances "
                        f"into account: {'; '.join(feats[k].label for k in present)}.")
        else:
            headline = ("No personal circumstance is recorded for this patient, so the recommendation rests on "
                        "the clinical findings alone.")
        draft = Draft("contextual", TYPE_IRIS["contextual"], headline)
        draft.ul("Circumstances recorded for this patient", [
            f"{cap(feats[k].label)}: {'yes' if ctx.features[k] else 'no'}." for k in CONTEXT_KEYS])
        items = []
        for rule in context_rules:
            effects = join_and([f"{self.recommender.drugs[c].label} {fmt_score(w)}" for c, w in rule.adjustments])
            items.append(f"{cap(rule.reason)}: {effects} ({rule.reference()}).")
        draft.ul("How they changed the scores", items)
        if any(r.rule_id == "CX-AGE" for r in context_rules):
            draft.p("Age is a clinical value, but the system also treats advanced age as a circumstance that "
                    "makes hypoglycaemia more dangerous.")
        if present:
            if without_top != top.drug.label:
                draft.p(f"Effect on the result: without these circumstances the system would have recommended "
                        f"{without_top} instead of {top.drug.label}.")
            else:
                draft.p(f"Effect on the result: the recommendation would be {top.drug.label} even without these "
                        f"circumstances; they changed the scores but not the first choice.")
        stmt = self._statement(draft, ctx, expl, "stmt",
                               f"{cap(top.drug.label)} is recommended for patient {ctx.pid}, taking the patient's circumstances into account")
        draft.triples.append((stmt, T2D.recommendsClass, top.drug.iri))
        for k in CONTEXT_KEYS:
            node = KB[f"{ctx.pid}_{k}"]
            draft.based_on.append(node)
            draft.components.append(Component(
                "Contextual knowledge", "Contextual Knowledge",
                f"{feats[k].label}: {'yes' if ctx.features[k] else 'no'}", str(node)))
        draft.components.append(Component("About", "Object Record", self.kb.label(ctx.record), str(ctx.record)))
        return draft

    # ============================================================== everyday
    def _everyday(self, ctx: PatientContext, expl: URIRef, params: dict[str, Any]) -> Draft:
        top = ctx.rec.top
        main = sorted(top.supporters(), key=lambda rw: -rw[1])[0][0]
        pearls = self.kb.query(
            "SELECT ?p ?label WHERE { ?p a t2d:PracticePearl ; t2d:aboutDrugClass ?cls ; rdfs:label ?label } ORDER BY ?p",
            cls=top.drug.iri)
        d = top.drug
        traits = [f"it is taken {'as a tablet' if d.route == 'oral' else 'by injection'}",
                  f"its risk of causing low blood sugar is {d.hypoglycemia_risk}",
                  {"loss": "it tends to lower body weight", "gain": "it tends to increase body weight",
                   "neutral": "it does not change body weight much"}[d.weight_effect],
                  f"its cost is {d.cost}"]
        draft = Draft("everyday", SUBTYPE_IRIS["clinical_pearl"],
                      f"Put simply: {top.drug.np} is suggested because {main.reason}.", subtype="clinical_pearl")
        draft.p(f"In everyday terms, {join_and(traits)}.")
        draft.ul("Practical points from prescribing experience", [str(p["label"]) for p in pearls])
        stmt = self._statement(draft, ctx, expl, "stmt", f"{cap(top.drug.label)} is recommended for patient {ctx.pid}")
        draft.triples.append((stmt, T2D.recommendsClass, top.drug.iri))
        for i, p in enumerate(pearls, start=1):
            node = URIRef(f"{expl}_pearl{i}")
            draft.triples += [
                (node, RDF.type, EO.ExperentialKnowledge), (node, RDFS.label, p["label"]),
                (node, PROV.wasDerivedFrom, p["p"]), (node, SIO_IN_RELATION_TO, KB.CurrentUser),
            ]
            draft.based_on.append(node)
            draft.components.append(Component("Practice pearl", "Experential Knowledge", str(p["label"]), str(node)))
        draft.components.append(Component("Offered to", "User", self.kb.label(KB.CurrentUser), str(KB.CurrentUser)))
        return draft

    # ================================================================== data
    def _data(self, ctx: PatientContext, expl: URIRef, params: dict[str, Any]) -> Draft:
        rec, top = ctx.rec, ctx.rec.top
        feats = self.recommender.features
        users: dict[str, list[tuple[Rule, bool]]] = {}
        for outcome in rec.outcomes:
            for cond in outcome.rule.conditions:
                users.setdefault(cond.feature.key, []).append((outcome.rule, outcome.fired))
        draft = Draft("data", TYPE_IRIS["data"],
                      f"The system read {len(INPUT_KEYS)} items from the patient's record and derived one more "
                      f"(chronic kidney disease) to reach its recommendation, {top.drug.np}.")
        items = []
        for key in INPUT_KEYS + ["ckd"]:
            tested = users.get(key, [])
            fired = [r.rule_id for r, f in tested if f]
            value = rec.features[key]
            line = f"{cap(feats[key].phrase(value))}"
            if key == "ckd":
                line += " (derived from eGFR and albuminuria)"
            if not tested and key in ("albuminuria", "egfr"):
                line += " - not tested directly; used to derive chronic kidney disease."
            elif not tested:
                line += " - read but not tested by any rule."
            elif fired:
                line += f" - tested by {plural(len(tested), 'rule')}; made {join_and(fired)} fire."
            else:
                line += f" - tested by {plural(len(tested), 'rule')}; none fired on this value."
            items.append(line)
        draft.ul("Data items and how they were used", items)
        draft.p("Nothing else about the patient is known to the system: it has no access to other diagnoses, "
                "current medication, laboratory history or free-text notes.")
        stmt = self._statement(draft, ctx, expl, "stmt",
                               f"{cap(top.drug.label)} is recommended for patient {ctx.pid} from the data in the patient record")
        draft.triples += [(stmt, SIO_HAS_DATA_ITEM, ctx.record), (stmt, T2D.recommendsClass, top.drug.iri)]
        draft.based_on.append(ctx.record)
        draft.components.append(Component("Object record", "Object Record", self.kb.label(ctx.record), str(ctx.record)))
        for key in INPUT_KEYS:
            node = KB[f"{ctx.pid}_{key}"]
            cls = "Contextual Knowledge" if key in CONTEXT_KEYS else "Object Characteristic"
            draft.components.append(Component("Data item", cls, feats[key].phrase(ctx.features[key]), str(node)))
        return draft

    # ================================================================ impact
    def _impact(self, ctx: PatientContext, expl: URIRef, params: dict[str, Any]) -> Draft:
        top = ctx.rec.top
        d = top.drug
        rows = self.kb.query(
            """SELECT ?c ?label ?kind WHERE { ?c t2d:aboutDrugClass ?cls ; rdfs:label ?label ; a ?kind .
                                             FILTER(?kind IN (t2d:Benefit, t2d:Risk)) } ORDER BY ?c""", cls=d.iri)
        benefits = [r for r in rows if r["kind"] == T2D.Benefit]
        risks = [r for r in rows if r["kind"] == T2D.Risk]
        draft = Draft("impact", TYPE_IRIS["impact"],
                      f"Following the recommendation means starting {d.np}: these are the consequences to expect.")
        draft.ul("Expected benefits", [str(r["label"]) for r in benefits])
        draft.ul("Risks and burdens", [str(r["label"]) for r in risks])
        personal = []
        f = ctx.features
        if f["hypoglycemiaConcern"] or f["age"] >= 75:
            personal.append(f"Hypoglycaemia matters especially for this patient; the hypoglycaemia risk of {d.label} is {d.hypoglycemia_risk}.")
        if f["costSensitive"]:
            personal.append(f"Cost is a stated concern; the cost of {d.label} is {d.cost}.")
        if f["prefersOral"]:
            personal.append(f"The patient prefers tablets; {d.label} is given {'as a tablet' if d.route == 'oral' else 'by injection'}.")
        if f["bmi"] >= 30:
            personal.append({"loss": f"The patient has obesity; {d.label} tends to lower body weight.",
                             "gain": f"The patient has obesity; {d.label} tends to increase body weight.",
                             "neutral": f"The patient has obesity; {d.label} does not change body weight much."}[d.weight_effect])
        draft.ul("What matters for this patient in particular", personal)
        draft.caveat("These are known effects of the drug class, not a prediction for this individual.")
        stmt = self._statement(draft, ctx, expl, "stmt", f"{cap(d.label)} is recommended for patient {ctx.pid}; consequences of following it")
        draft.triples.append((stmt, T2D.recommendsClass, d.iri))
        for r in rows:
            draft.triples.append((stmt, SIO_HAS_ATTRIBUTE, r["c"]))
            role = "Benefit" if r["kind"] == T2D.Benefit else "Risk or burden"
            draft.components.append(Component(role, "statement of consequence", str(r["label"]), str(r["c"])))
        return draft

    # ======================================================== responsibility
    def _responsibility(self, ctx: PatientContext, expl: URIRef, params: dict[str, Any]) -> Draft:
        top = ctx.rec.top
        system, developer = KB.EOExplainSystem, KB.Developer
        sources = list(dict.fromkeys(r.source_label for r in ctx.rec.fired_rules()))
        draft = Draft("responsibility", TYPE_IRIS["responsibility"],
                      "The treatment decision stays with the treating clinician and the patient; this system only "
                      "suggests and explains.")
        draft.ul("Who stands behind this output", [
            f"System: {self.kb.label(system)}.",
            f"Developed and maintained by: {self.kb.label(developer)}.",
            f"Knowledge sources encoded in the rules that fired: {join_and(sources)}. The encoding was done by the "
            "developer and has not been reviewed by clinicians.",
            "Human review: ask the treating clinician; errors in the rule base should be reported to the developer.",
        ])
        draft.caveat("This is a student prototype without clinical governance. Nobody has taken clinical "
                     "responsibility for its output, which is why it must not be used for real treatment decisions.")
        stmt = self._statement(draft, ctx, expl, "stmt",
                               f"Recommendation of {top.drug.label} for patient {ctx.pid}, as issued by the EO-Explain system")
        run = URIRef(f"{expl}_run")
        draft.triples += [
            (stmt, PROV.wasGeneratedBy, run), (run, RDF.type, EO.AITask),
            (run, RDFS.label, Literal(f"EO-Explain session run for patient {ctx.pid}")),
            (run, SIO_IS_PART_OF, system), (stmt, T2D.recommendsClass, top.drug.iri),
        ]
        draft.components += [
            Component("Generated by", "AI Task", f"EO-Explain session run for patient {ctx.pid}", str(run)),
            Component("Part of", "System", self.kb.label(system), str(system)),
            Component("Created by", "System Developer", self.kb.label(developer), str(developer)),
        ]
        return draft
