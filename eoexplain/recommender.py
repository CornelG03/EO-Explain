
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rdflib import URIRef
from rdflib.namespace import SKOS

from .kg import T2D, KnowledgeBase, to_python

NUMERIC_KEYS = ["age", "a1c", "egfr", "bmi"]
BOOLEAN_KEYS = [
    "ascvd", "hf", "albuminuria", "mtcHistory", "pancreatitisHistory",
    "costSensitive", "prefersOral", "hypoglycemiaConcern",
]
CONTEXT_KEYS = ["costSensitive", "prefersOral", "hypoglycemiaConcern"]
CLINICAL_KEYS = [k for k in NUMERIC_KEYS + BOOLEAN_KEYS if k not in CONTEXT_KEYS]
DERIVED_KEYS = ["ckd"]
INPUT_KEYS = NUMERIC_KEYS + BOOLEAN_KEYS

_OPS = {
    "eq": lambda a, b: a == b,
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
}
_OP_WORDS = {"eq": "is", "lt": "below", "le": "at most", "gt": "above", "ge": "at least"}


def fmt_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.1f}"


def fmt_score(value: float) -> str:
    return f"{value:+.1f}"


@dataclass(frozen=True)
class Feature:
    iri: URIRef
    key: str
    label: str
    unit: str | None
    value_type: str
    context: bool
    alt_labels: tuple[str, ...]

    def fmt(self, value: Any) -> str:
        if isinstance(value, bool):
            return "yes" if value else "no"
        text = fmt_number(float(value))
        if self.unit == "%":
            return text + "%"
        if self.unit == "years":
            return text + " years"
        return text

    def phrase(self, value: Any) -> str:
        """'eGFR 48' / 'heart failure: yes'."""
        if isinstance(value, bool):
            return f"{self.label}: {'yes' if value else 'no'}"
        return f"{self.label} {self.fmt(value)}"


@dataclass(frozen=True)
class DrugClass:
    iri: URIRef
    code: str
    label: str
    route: str
    cost: str
    hypoglycemia_risk: str
    weight_effect: str
    efficacy: str
    tie_break: int
    member_drugs: tuple[str, ...]
    alt_labels: tuple[str, ...]
    article: str = ""

    @property
    def np(self) -> str:
        """Noun phrase with its article: 'an SGLT2 inhibitor', 'metformin'."""
        return f"{self.article} {self.label}" if self.article else self.label


@dataclass(frozen=True)
class Condition:
    feature: Feature
    op: str
    value: Any

    def holds(self, features: dict[str, Any]) -> bool:
        return _OPS[self.op](features[self.feature.key], self.value)

    def describe(self) -> str:
        if isinstance(self.value, bool):
            return f"{self.feature.label} is {'present' if self.value else 'absent'}"
        return f"{self.feature.label} {_OP_WORDS[self.op]} {fmt_number(float(self.value))}"

    def observed(self, features: dict[str, Any]) -> str:
        return self.feature.phrase(features[self.feature.key])

    def why_failed(self, features: dict[str, Any]) -> str:
        actual = features[self.feature.key]
        if isinstance(actual, bool):
            return f"{self.feature.label}: {'yes' if actual else 'no'}"
        return f"{self.feature.phrase(actual)} is not {_OP_WORDS[self.op]} {fmt_number(float(self.value))}"


@dataclass(frozen=True)
class Rule:
    iri: URIRef
    rule_id: str
    kind: str                      # "indication" | "context" | "exclusion"
    label: str
    reason: str
    order: int
    conditions: tuple[Condition, ...]
    adjustments: tuple[tuple[str, float], ...]     # (drug code, weight)
    excludes: tuple[str, ...]                      # drug codes
    source_label: str
    citation: str
    rec_number: str | None
    grade: str | None
    findings: tuple[URIRef, ...]

    def fires(self, features: dict[str, Any]) -> bool:
        return all(c.holds(features) for c in self.conditions)

    def weight_for(self, code: str) -> float:
        return sum(w for c, w in self.adjustments if c == code)

    def reference(self) -> str:
        """Short provenance string, e.g. 'ADA Standards of Care 2026, Rec. 9.7 (grade A)'."""
        num = self.rec_number or ""
        if num and num[0].isdigit():
            ref = f"{self.source_label}, Rec. {num}"
        elif num:
            ref = f"{self.source_label} ({num})"
        else:
            ref = self.source_label
        if self.grade:
            ref += f" (evidence grade {self.grade})"
        return ref


@dataclass
class RuleOutcome:
    rule: Rule
    fired: bool
    failed: list[Condition] = field(default_factory=list)


@dataclass
class Option:
    drug: DrugClass
    score: float
    contributions: list[tuple[Rule, float]]
    excluded_by: list[Rule]
    rank: int | None = None

    @property
    def excluded(self) -> bool:
        return bool(self.excluded_by)

    def supporters(self) -> list[tuple[Rule, float]]:
        return [(r, w) for r, w in self.contributions if w > 0]

    def detractors(self) -> list[tuple[Rule, float]]:
        return [(r, w) for r, w in self.contributions if w < 0]


@dataclass
class Recommendation:
    features: dict[str, Any]
    outcomes: list[RuleOutcome]
    options: dict[str, Option]        # by drug code
    ranking: list[Option]             # eligible options, best first
    top: Option | None
    steps: list[dict[str, Any]]
    tie_broken: bool

    def fired_rules(self) -> list[Rule]:
        return [o.rule for o in self.outcomes if o.fired]

    def option(self, code: str) -> Option:
        return self.options[code]

    def alternatives(self) -> list[Option]:
        return [o for o in self.ranking[1:] if o.score > 0]


def derive_features(features: dict[str, Any]) -> dict[str, Any]:
    """Add derived features. CKD: eGFR below 60 or albuminuria present."""
    full = dict(features)
    full["ckd"] = bool(full["egfr"] < 60 or full["albuminuria"])
    return full


class Recommender:
    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb
        self.features = self._load_features()
        self.drugs = self._load_drugs()
        self.rules = self._load_rules()

    # ------------------------------------------------------------- loading
    def _load_features(self) -> dict[str, Feature]:
        rows = self.kb.query(
            """
            SELECT ?f ?key ?label ?unit ?vt ?ctx WHERE {
              ?f t2d:featureKey ?key ; rdfs:label ?label ; t2d:valueType ?vt .
              OPTIONAL { ?f t2d:unit ?unit }
              BIND(EXISTS { ?f a t2d:ContextFeature } AS ?ctx)
            }"""
        )
        features = {}
        for row in rows:
            alts = tuple(sorted(str(a) for a in self.kb.objects(row["f"], SKOS.altLabel)))
            features[str(row["key"])] = Feature(
                iri=row["f"], key=str(row["key"]), label=str(row["label"]),
                unit=str(row["unit"]) if row.get("unit") is not None else None,
                value_type=str(row["vt"]), context=bool(to_python(row["ctx"])), alt_labels=alts,
            )
        return features

    def _load_drugs(self) -> dict[str, DrugClass]:
        rows = self.kb.query(
            """
            SELECT ?d ?code ?label ?route ?cost ?hypo ?weight ?eff ?tie ?article WHERE {
              ?d a t2d:DrugClass ; skos:notation ?code ; rdfs:label ?label ; t2d:route ?route ;
                 t2d:cost ?cost ; t2d:hypoglycemiaRisk ?hypo ; t2d:weightEffect ?weight ;
                 t2d:efficacy ?eff ; t2d:tieBreak ?tie ; t2d:article ?article .
            } ORDER BY ?tie"""
        )
        drugs = {}
        for row in rows:
            drugs[str(row["code"])] = DrugClass(
                iri=row["d"], code=str(row["code"]), label=str(row["label"]), route=str(row["route"]),
                cost=str(row["cost"]), hypoglycemia_risk=str(row["hypo"]), weight_effect=str(row["weight"]),
                efficacy=str(row["eff"]), tie_break=int(row["tie"]),
                member_drugs=tuple(sorted(str(m) for m in self.kb.objects(row["d"], T2D.memberDrug))),
                alt_labels=tuple(sorted(str(a) for a in self.kb.objects(row["d"], SKOS.altLabel))),
                article=str(row["article"]),
            )
        return drugs

    def _load_rules(self) -> list[Rule]:
        code_of = {d.iri: d.code for d in self.drugs.values()}
        feature_of = {f.iri: f for f in self.features.values()}
        kinds = {"IndicationRule": "indication", "ContextRule": "context", "ExclusionRule": "exclusion"}
        rows = self.kb.query(
            """
            SELECT ?rule ?id ?kind ?label ?reason ?order ?srcLabel ?citation ?num ?grade WHERE {
              ?rule a ?kind ; t2d:ruleId ?id ; rdfs:label ?label ; t2d:order ?order ; t2d:reason ?reason ;
                    t2d:source ?src .
              ?src rdfs:label ?srcLabel ; t2d:citation ?citation .
              FILTER(?kind IN (t2d:IndicationRule, t2d:ContextRule, t2d:ExclusionRule))
              OPTIONAL { ?rule t2d:recommendationNumber ?num }
              OPTIONAL { ?rule t2d:evidenceGrade ?grade }
            } ORDER BY ?order"""
        )
        rules = []
        for row in rows:
            rule = row["rule"]
            conditions = []
            for c in self.kb.query(
                "SELECT ?f ?op ?v WHERE { ?rule t2d:when ?c . ?c t2d:onFeature ?f ; t2d:operator ?op ; t2d:value ?v }",
                rule=rule,
            ):
                conditions.append(Condition(feature_of[c["f"]], str(c["op"]), to_python(c["v"])))
            conditions.sort(key=lambda c: (c.feature.key, c.op))
            adjustments = sorted(
                (code_of[a["cls"]], float(to_python(a["w"])))
                for a in self.kb.query(
                    "SELECT ?cls ?w WHERE { ?rule t2d:adjusts ?a . ?a t2d:drugClass ?cls ; t2d:weight ?w }", rule=rule
                )
            )
            excludes = sorted(code_of[x] for x in self.kb.objects(rule, T2D.excludes))
            findings = sorted(self.kb.objects(rule, T2D.supportedBy))
            rules.append(Rule(
                iri=rule, rule_id=str(row["id"]), kind=kinds[str(row["kind"]).rsplit("#", 1)[-1]],
                label=str(row["label"]), reason=str(row["reason"]), order=int(row["order"]),
                conditions=tuple(conditions), adjustments=tuple(adjustments), excludes=tuple(excludes),
                source_label=str(row["srcLabel"]), citation=str(row["citation"]),
                rec_number=str(row["num"]) if row.get("num") is not None else None,
                grade=str(row["grade"]) if row.get("grade") is not None else None,
                findings=tuple(findings),
            ))
        if not rules:
            raise RuntimeError("no guideline rules found in the knowledge graph")
        return rules

    # ----------------------------------------------------------- inference
    def recommend(self, features: dict[str, Any]) -> Recommendation:
        """Evaluate all rules for one patient. ``features`` holds the INPUT_KEYS."""
        missing = [k for k in INPUT_KEYS if k not in features]
        if missing:
            raise ValueError(f"missing features: {missing}")
        full = derive_features(features)
        steps: list[dict[str, Any]] = []

        def step(kind: str, text: str, **extra: Any) -> None:
            steps.append({"n": len(steps) + 1, "kind": kind, "text": text, **extra})

        shown = [self.features[k].phrase(full[k]) for k in NUMERIC_KEYS]
        shown += [self.features[k].label for k in BOOLEAN_KEYS if full[k]]
        step("input", "Read the patient record: " + "; ".join(shown) + ".")
        ckd_why = []
        if full["egfr"] < 60:
            ckd_why.append(f"eGFR {fmt_number(full['egfr'])} is below 60")
        if full["albuminuria"]:
            ckd_why.append("albuminuria is present")
        if full["ckd"]:
            step("derive", "Derived: chronic kidney disease is present because " + " and ".join(ckd_why) + ".")
        else:
            step("derive", "Derived: no chronic kidney disease (eGFR is 60 or above and there is no albuminuria).")

        options = {code: Option(drug, 0.0, [], []) for code, drug in self.drugs.items()}
        outcomes: list[RuleOutcome] = []
        for rule in self.rules:
            failed = [c for c in rule.conditions if not c.holds(full)]
            fired = not failed
            outcomes.append(RuleOutcome(rule, fired, failed))
            if not fired:
                because = "; ".join(c.why_failed(full) for c in failed)
                step("rule", f"{rule.rule_id} did not fire ({because}).", rule_id=rule.rule_id, fired=False)
                continue
            effects = []
            for code, weight in rule.adjustments:
                options[code].score += weight
                options[code].contributions.append((rule, weight))
                effects.append(f"{self.drugs[code].label} {fmt_score(weight)}")
            for code in rule.excludes:
                options[code].excluded_by.append(rule)
                effects.append(f"{self.drugs[code].label} excluded")
            met = "; ".join(c.observed(full) for c in rule.conditions) or "applies to every patient"
            step("rule", f"{rule.rule_id} fired ({met}): {', '.join(effects)}. Source: {rule.reference()}.",
                 rule_id=rule.rule_id, fired=True)

        eligible = sorted((o for o in options.values() if not o.excluded), key=lambda o: (-o.score, o.drug.tie_break))
        for rank, option in enumerate(eligible, start=1):
            option.rank = rank
        excluded = [o for o in options.values() if o.excluded]
        if excluded:
            step("exclude", "Removed from consideration: " + "; ".join(
                f"{o.drug.label} ({', '.join(r.rule_id for r in o.excluded_by)})" for o in excluded) + ".")
        step("score", "Scores of the remaining options: " + ", ".join(
            f"{o.drug.label} {o.score:.1f}" for o in eligible) + ".")

        top = eligible[0] if eligible and eligible[0].score > 0 else None
        tie_broken = bool(top and len(eligible) > 1 and abs(eligible[1].score - top.score) < 1e-9)
        if top is None:
            step("select", "No option has a positive score; the system makes no recommendation.")
        elif tie_broken:
            tied = [o.drug.label for o in eligible if abs(o.score - top.score) < 1e-9]
            step("select", f"{' and '.join(tied)} are tied at {top.score:.1f}; the fixed tie-break order "
                           f"(oral agents first) selects {top.drug.label}.")
        else:
            step("select", f"Selected the highest-scoring option: {top.drug.label} ({top.score:.1f}).")
        return Recommendation(full, outcomes, options, eligible, top, steps, tie_broken)
