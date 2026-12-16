"""The application service: question in, ontology-structured explanation out.

Pipeline for one question (cf. the EO usage protocol of Chari et al. 2020):

1. classify the question into an EO explanation type (``classify``),
2. extract its parameters (``questions``),
3. retrieve the components and instantiate the explanation in RDF (``explainers``),
4. let the reasoner infer the explanation's type from EO's sufficiency
   conditions and compare it with the intended type (``reasoner``),
5. verbalise (templates, or an LLM rewrite guarded by a grounding check).
"""
from __future__ import annotations

import time
from typing import Any

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import DCTERMS, RDF, RDFS

from . import competency
from .classify import Prediction, build_classifiers
from .explainers import SUPPORTED, UNSUPPORTED_REASONS, Draft, ExplanationBuilder, PatientContext
from .kg import (EO, EO1, EP, KB, RUN, SIO_HAS_ATTRIBUTE, SIO_QUESTION, T2D, KnowledgeBase, bind_prefixes)
from .llm import LLMClassifier, LLMClient, LLMConfig, describe_config, verbalise
from .ontology import SUBTYPE_IRIS, TYPE_IRIS, TYPE_KEYS, EOIntrospector
from .questions import QuestionParser
from .reasoner import OwlRLReasoner, StructuralChecker
from .recommender import CONTEXT_KEYS, INPUT_KEYS, Recommender

OFFLINE_STRATEGIES = ["hybrid", "rules", "kb-sim", "eo-sim"]

SUGGESTED_QUESTIONS = [
    ("rationale", "Why was this drug recommended?"),
    ("contrastive", "Why not a sulfonylurea?"),
    ("counterfactual", "What if the eGFR were 25?"),
    ("trace_based", "What steps did the system take to arrive at this recommendation?"),
    ("scientific", "What studies support this recommendation?"),
    ("scientific", "What is the mechanism of action of this drug?"),
    ("statistical", "What percentage of similar patients received this drug?"),
    ("case_based", "Which previous patients were similar to this one?"),
    ("contextual", "What about the patient's situation influenced this recommendation?"),
    ("everyday", "Explain this in simple terms."),
    ("data", "What data did the system use?"),
    ("impact", "What are the side effects of this drug?"),
    ("responsibility", "Who is responsible for this recommendation?"),
    ("fairness", "Is this recommendation biased?"),
    ("simulation_based", "What would happen if this recommendation is followed?"),
    ("safety_performance", "How reliable is this system?"),
]


class ExplanationService:
    def __init__(self, llm_config: LLMConfig | None = None, use_env_llm: bool = True) -> None:
        started = time.perf_counter()
        self.kb = KnowledgeBase()
        self.eo = EOIntrospector(self.kb)
        self.recommender = Recommender(self.kb)
        self.parser = QuestionParser(self.recommender)
        self.builder = ExplanationBuilder(self.kb, self.recommender, self.eo)
        self.checker = StructuralChecker(self.kb, self.eo)
        self._owlrl: OwlRLReasoner | None = None
        self.classifiers: dict[str, Any] = build_classifiers(self.kb, self.eo)
        self.llm_config = llm_config or (LLMConfig.from_env() if use_env_llm else None)
        self.llm = LLMClient(self.llm_config) if self.llm_config else None
        if self.llm:
            self.classifiers["llm"] = LLMClassifier(self.llm, self.eo)
        self.log: list[dict[str, Any]] = []
        self._owlrl_cache: dict[str, dict[str, Any]] = {}
        self._classify_shipped_examples()
        self.startup_seconds = time.perf_counter() - started

    # ------------------------------------------------------------- start-up
    def _classify_shipped_examples(self) -> None:
        """Classify the explanation individuals that EO itself ships (e.g. eo:ContrastiveExpInstance).

        This reproduces the inference shown in the authors' clinical example and
        makes the result queryable with SPARQL from the start.
        """
        for individual in set(self.kb.ontology.subjects(RDF.type, EP.Explanation)):
            if isinstance(individual, URIRef):
                for cls in self.checker.classify(individual).inferred:
                    self.kb.inferred.add((individual, RDF.type, cls))

    @property
    def owlrl(self) -> OwlRLReasoner:
        if self._owlrl is None:
            self._owlrl = OwlRLReasoner(self.kb, self.eo)
        return self._owlrl

    # --------------------------------------------------------------- lookups
    def status(self) -> dict[str, Any]:
        return {
            "triples": self.kb.stats(),
            "explanation_types": len(TYPE_KEYS),
            "supported_types": len(SUPPORTED),
            "strategies": list(self.classifiers),
            "llm": describe_config(self.llm_config),
            "rules": len(self.recommender.rules),
            "startup_seconds": round(self.startup_seconds, 2),
            "ontology_version": str(self.kb.value(URIRef("https://purl.org/heals/eo"),
                                                  URIRef("http://www.w3.org/2002/07/owl#versionIRI")) or ""),
        }

    def types(self) -> list[dict[str, Any]]:
        out = []
        for t in self.eo.types():
            d = t.as_dict()
            d["supported"] = t.key in SUPPORTED
            d["unsupported_reason"] = UNSUPPORTED_REASONS.get(t.key)
            out.append(d)
        return out

    def patients(self) -> list[dict[str, Any]]:
        out = []
        for pid in self.builder.patient_ids():
            patient = KB[pid]
            out.append({"id": pid, "label": str(self.kb.value(patient, RDFS.label)),
                        "vignette": str(self.kb.value(patient, T2D.vignette))})
        return out

    def patient(self, pid: str) -> dict[str, Any]:
        with self.kb.lock:
            ctx = self.builder.context(pid)
        feats = self.recommender.features
        rec = ctx.rec
        features = []
        for key in INPUT_KEYS + ["ckd"]:
            value = rec.features[key]
            features.append({"key": key, "label": feats[key].label, "value": feats[key].fmt(value),
                             "raw": value, "context": key in CONTEXT_KEYS, "derived": key == "ckd"})
        options = []
        for option in sorted(rec.options.values(), key=lambda o: (o.rank is None, o.rank or 0, o.drug.tie_break)):
            options.append({
                "code": option.drug.code, "label": option.drug.label, "score": option.score,
                "rank": option.rank, "excluded": option.excluded,
                "excluded_by": [f"{r.rule_id}: {r.reason}" for r in option.excluded_by],
                "contributions": [{"rule": r.rule_id, "weight": w} for r, w in option.contributions],
                "route": option.drug.route, "cost": option.drug.cost,
            })
        return {
            "id": pid, "label": ctx.label, "vignette": ctx.vignette, "features": features,
            "recommended": rec.top.drug.label if rec.top else None,
            "recommended_code": rec.top.drug.code if rec.top else None,
            "options": options, "steps": rec.steps, "tie_broken": rec.tie_broken,
            "suggested": [{"type": t, "question": q} for t, q in SUGGESTED_QUESTIONS],
        }

    # ------------------------------------------------------------------ ask
    def classify(self, question: str, strategy: str = "hybrid") -> tuple[Prediction, dict[str, Prediction]]:
        """Run the chosen strategy plus the offline ones (for comparison in the UI)."""
        if strategy not in self.classifiers:
            raise ValueError(f"unknown strategy {strategy!r}; available: {list(self.classifiers)}")
        all_predictions = {name: self.classifiers[name].predict(question) for name in OFFLINE_STRATEGIES}
        chosen = all_predictions.get(strategy) or self.classifiers[strategy].predict(question)
        all_predictions[strategy] = chosen
        if chosen.type_key is None and strategy != "hybrid":
            fallback = all_predictions["hybrid"]
            chosen = Prediction(fallback.type_key, fallback.confidence, f"{strategy}->hybrid", fallback.scores,
                                f"{strategy} gave no usable answer ({chosen.evidence or 'no match'}); used hybrid")
        return chosen, all_predictions

    def ask(self, pid: str, question: str, strategy: str = "hybrid", verbaliser: str = "template",
            force_type: str | None = None) -> dict[str, Any]:
        question = " ".join(question.split())
        if not question:
            raise ValueError("empty question")
        started = time.perf_counter()
        with self.kb.lock:
            ctx = self.builder.context(pid)
            chosen, predictions = self.classify(question, strategy)
            if force_type:
                if force_type not in TYPE_KEYS:
                    raise ValueError(f"unknown explanation type {force_type!r}")
                chosen = Prediction(force_type, 1.0, "forced", {force_type: 1.0}, "type chosen by the caller")
            t_classified = time.perf_counter()
            n = self.builder.next_id()
            q_iri, e_iri = RUN[f"q{n}"], RUN[f"e{n}"]
            type_key = chosen.type_key
            params = self._parameters(type_key, question, ctx)
            if type_key is None:
                draft = Draft("unclassified", None,
                              "I could not tell what kind of explanation this question asks for.", supported=False)
                draft.p("Try rephrasing it, or pick one of the suggested questions.")
                draft.note = "unclassified"
            else:
                draft = self.builder.build(type_key, ctx, e_iri, params)
            t_built = time.perf_counter()
            status = "answered" if draft.supported else (draft.note or "unsupported")
            triples = self._question_triples(q_iri, question, ctx, type_key, chosen.strategy, status, params)
            reasoner: dict[str, Any] | None = None
            text, verbalised_by = draft.plain_text(), "template"
            if draft.supported:
                if verbaliser == "llm" and self.llm:
                    rewritten, verbalised_by = verbalise(self.llm, question, draft.plain_text())
                    text = rewritten or text
                triples += self._explanation_triples(e_iri, q_iri, ctx, draft, text, verbalised_by)
            self.kb.add_session(triples)
            if draft.supported:
                reasoner = self._check(e_iri, draft)
            t_done = time.perf_counter()
            result = {
                "id": f"e{n}" if draft.supported else None,
                "question_id": f"q{n}",
                "patient": pid, "question": question,
                "type": type_key,
                "type_label": self.eo.get(type_key).label if type_key else None,
                "subtype": draft.subtype,
                "supported": draft.supported, "status": status,
                "classification": chosen.as_dict(),
                "strategies": {name: p.as_dict() for name, p in predictions.items()},
                "parameters": self._describe_parameters(params),
                "headline": draft.headline, "sections": draft.sections, "note": draft.note,
                "text": text, "verbalised_by": verbalised_by,
                "llm_text": text if verbalised_by.startswith("llm") else None,
                "components": [c.as_dict() for c in draft.components],
                "reasoner": reasoner,
                "turtle": self._turtle(triples),
                "timing_ms": {
                    "classify": round((t_classified - started) * 1000, 2),
                    "build": round((t_built - t_classified) * 1000, 2),
                    "store_and_reason": round((t_done - t_built) * 1000, 2),
                    "total": round((t_done - started) * 1000, 2),
                },
            }
            self.log.append(result)
            return result

    def _parameters(self, type_key: str | None, question: str, ctx: PatientContext) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if type_key == "contrastive":
            params["drugs"] = self.parser.drugs(question)
        elif type_key == "counterfactual":
            params["changes"] = self.parser.changes(question, ctx.features)
        elif type_key == "scientific":
            params["focus"] = self.parser.focus(question)
        return params

    def _describe_parameters(self, params: dict[str, Any]) -> list[str]:
        feats, drugs = self.recommender.features, self.recommender.drugs
        out = [f"drug class: {drugs[c].label}" for c in params.get("drugs", [])]
        out += [f"{feats[k].label} = {feats[k].fmt(v)}" for k, v in params.get("changes", {}).items()]
        if params.get("focus"):
            out.append(f"focus: {params['focus']}")
        return out

    def _question_triples(self, q: URIRef, text: str, ctx: PatientContext, type_key: str | None, strategy: str,
                          status: str, params: dict[str, Any]) -> list[tuple[Any, Any, Any]]:
        t: list[tuple[Any, Any, Any]] = [
            (q, RDF.type, SIO_QUESTION), (q, RDFS.label, Literal(text)), (KB.CurrentUser, EO.asks, q),
            (q, T2D.forRecord, ctx.record), (q, T2D.status, Literal(status)),
            (q, T2D.classifiedBy, Literal(strategy)),
        ]
        if type_key:
            t.append((q, T2D.intendedType, TYPE_IRIS[type_key]))
        for i, label in enumerate(self._describe_parameters(params), start=1):
            node = URIRef(f"{q}_param{i}")
            t += [(q, EO1.hasParameter, node), (node, RDF.type, EO1.Parameter), (node, RDFS.label, Literal(label))]
        return t

    def _explanation_triples(self, e: URIRef, q: URIRef, ctx: PatientContext, draft: Draft, text: str,
                             verbalised_by: str) -> list[tuple[Any, Any, Any]]:
        t: list[tuple[Any, Any, Any]] = [
            (e, RDF.type, EP.Explanation), (e, RDFS.label, Literal(draft.headline)),
            (e, DCTERMS.description, Literal(text)), (e, EO.addresses, q),
            (e, EO.hasPresentation, KB.TextModality), (e, SIO_HAS_ATTRIBUTE, KB.Goal_Understanding),
            (e, T2D.forRecord, ctx.record), (e, T2D.generatedBy, Literal(verbalised_by.split(" ")[0])),
            (KB.CurrentUser, EO.consumes, e),
        ]
        if draft.intended is not None:
            t.append((e, T2D.intendedType, draft.intended))
        t += [(e, EP.isBasedOn, node) for node in draft.based_on]
        return t + draft.triples

    def _check(self, e: URIRef, draft: Draft) -> dict[str, Any]:
        """Infer the explanation's type from EO's sufficiency conditions and record it."""
        c = self.checker.classify(e)
        for cls in c.inferred:
            self.kb.inferred.add((e, RDF.type, cls))
        label = self.kb.label
        return {
            "engine": "structural instance checker",
            "intended": label(draft.intended), "intended_iri": str(draft.intended),
            "conforms": draft.intended in c.inferred,
            "inferred": sorted(label(x) for x in c.inferred),
            "most_specific": sorted(label(x) for x in c.most_specific),
            "justification": self.checker.describe(c),
            "ms": round(c.millis, 2),
        }

    def _turtle(self, triples: list[tuple[Any, Any, Any]]) -> str:
        g = bind_prefixes(Graph())
        for triple in triples:
            g.add(triple)
        return g.serialize(format="turtle")

    # --------------------------------------------------------------- verify
    def verify(self, explanation_id: str) -> dict[str, Any]:
        """Cross-check one explanation with the OWL 2 RL reasoner (slower; cached)."""
        if explanation_id in self._owlrl_cache:
            return self._owlrl_cache[explanation_id]
        entry = next((r for r in self.log if r["id"] == explanation_id), None)
        if entry is None:
            raise KeyError(explanation_id)
        with self.kb.lock:
            c = self.owlrl.classify(RUN[explanation_id])
        inferred = sorted(self.kb.label(x) for x in c.inferred)
        out = {
            "engine": "OWL 2 RL materialisation (owlrl)", "inferred": inferred,
            "agrees_with_structural": inferred == entry["reasoner"]["inferred"],
            "conforms": entry["reasoner"]["intended"] in inferred, "ms": round(c.millis),
        }
        self._owlrl_cache[explanation_id] = out
        return out

    # ------------------------------------------------------------- coverage
    def coverage(self) -> dict[str, Any]:
        """Which user needs (question types) were asked for, and which were met."""
        rows = self.kb.query(
            """SELECT ?type (COUNT(DISTINCT ?q) AS ?asked) (COUNT(DISTINCT ?e) AS ?answered) WHERE {
                 ?q a sio:SIO_000085 ; t2d:intendedType ?type ; t2d:status ?status .
                 OPTIONAL { ?e eo:addresses ?q ; a ep:Explanation }
               } GROUP BY ?type""")
        asked = {self.eo.key_for(r["type"]): (int(r["asked"]), int(r["answered"])) for r in rows}
        table = []
        for t in self.eo.types():
            a, ok = asked.get(t.key, (0, 0))
            table.append({"key": t.key, "label": t.label, "supported": t.key in SUPPORTED, "asked": a,
                          "answered": ok, "unanswered": a - ok})
        unanswered = competency.run_question(self.kb, self.eo, "A2")
        total_q = len(self.log)
        answered = sum(1 for r in self.log if r["supported"])
        return {"types": table, "questions": total_q, "answered": answered, "unanswered": unanswered,
                "conformance": {
                    "checked": answered,
                    "conforming": sum(1 for r in self.log if r["supported"] and r["reasoner"]["conforms"]),
                }}

    # --------------------------------------------------- competency questions
    def competency_questions(self) -> list[dict[str, Any]]:
        return [{"id": q.id, "question": q.question, "source": q.source, "scope": q.scope, "note": q.note}
                for q in competency.QUESTIONS]

    def run_competency_question(self, cq_id: str) -> dict[str, Any]:
        with self.kb.lock:
            return competency.run_question(self.kb, self.eo, cq_id)

    def sparql(self, query: str) -> dict[str, Any]:
        with self.kb.lock:
            return competency.run_select(self.kb, self.eo, query)

    def export_session(self) -> str:
        with self.kb.lock:
            return self.kb.session_turtle()


__all__ = ["ExplanationService", "SUBTYPE_IRIS", "SUGGESTED_QUESTIONS"]
