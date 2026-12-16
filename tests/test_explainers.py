"""Every generated explanation is classified by the ontology as the type it was meant to be."""
import pytest

from eoexplain.explainers import SUPPORTED
from eoexplain.service import SUGGESTED_QUESTIONS

PATIENTS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
QUESTION = {}
for key, question in SUGGESTED_QUESTIONS:
    QUESTION.setdefault(key, question)

# intended type -> exactly the explanation classes EO entails for it
EXPECTED_INFERRED = {
    "rationale": ["Rationale Explanation"],
    "trace_based": ["Rationale Explanation", "Trace Based Explanation"],
    "contrastive": ["Contrastive Explanation"],
    "counterfactual": ["Counterfactual Explanation"],
    "statistical": ["Statistical Explanation"],
    "case_based": ["Case Based Explanation"],
    "contextual": ["Contextual Explanation"],
    "everyday": ["Clinical Pearls", "Everyday Explanation"],
    "data": ["Data Explanation", "Safety and Performance Explanation"],
    "impact": ["Impact Explanation"],
    "responsibility": ["Responsibility Explanation"],
}


@pytest.mark.parametrize("pid", PATIENTS)
@pytest.mark.parametrize("type_key", SUPPORTED)
def test_explanation_conforms(svc, pid, type_key):
    r = svc.ask(pid, QUESTION[type_key], force_type=type_key)
    assert r["supported"] and r["status"] == "answered"
    assert r["reasoner"]["conforms"], r["reasoner"]
    if type_key in EXPECTED_INFERRED:
        assert r["reasoner"]["inferred"] == EXPECTED_INFERRED[type_key]
    assert r["components"] and r["text"] and "ep:Explanation" in r["turtle"]


def test_scientific_subtypes(svc):
    evidence = svc.ask("P3", "What studies support this recommendation?")
    assert evidence["subtype"] == "evidence_based"
    assert evidence["reasoner"]["inferred"] == ["Evidence Based Explanation", "Scientific Explanation"]
    assert "DAPA-HF" in evidence["text"] and "0.74" in evidence["text"]
    assert "CREDENCE" in evidence["text"] and "0.70" in evidence["text"]
    mechanism = svc.ask("P3", "What is the mechanism of action of this drug?")
    assert mechanism["subtype"] == "mechanistic"
    assert mechanism["reasoner"]["inferred"] == ["Mechanistic Explanation", "Scientific Explanation"]
    assert "proximal renal tubule" in mechanism["text"]


def test_evidence_question_without_linked_trial_falls_back_honestly(svc):
    r = svc.ask("P6", "What studies support this recommendation?")       # insulin: ADA grade E, no trial linked
    assert r["subtype"] == "mechanistic"
    assert "No trial is linked" in r["headline"]
    assert "expert consensus" in r["text"]


@pytest.mark.parametrize("type_key", ["simulation_based", "fairness", "safety_performance"])
def test_unsupported_types_say_so_and_create_no_explanation(fresh, type_key):
    r = fresh.ask("P1", QUESTION[type_key], force_type=type_key)
    assert not r["supported"] and r["status"] == "unsupported" and r["id"] is None
    assert "cannot give" in r["headline"]
    assert not fresh.kb.query("SELECT ?e WHERE { ?e a ep:Explanation ; eo:addresses ?q . ?q t2d:status ?s }")


def test_contrastive_content(svc):
    r = svc.ask("P5", "Why not metformin?")
    assert r["type"] == "contrastive" and "ruled out" in r["headline"]
    assert "contraindicated at an eGFR below 30" in r["text"]
    roles = [c["role"] for c in r["components"]]
    assert "Fact" in roles and "Foil" in roles


def test_contrastive_with_two_named_drugs_neither_recommended(svc):
    r = svc.ask("P8", "Why a sulfonylurea rather than insulin?")
    assert r["parameters"] == ["drug class: sulfonylurea", "drug class: basal insulin"]
    assert "Neither is the system's first choice" in r["text"]


def test_contrastive_without_named_alternative_uses_next_best(svc):
    r = svc.ask("P2", "Why this drug over the alternative?", force_type="contrastive")
    assert "No alternative was named" in r["text"] and "GLP-1 receptor agonist" in r["headline"]


def test_counterfactual_changes_recommendation(svc):
    r = svc.ask("P1", "What if the patient had heart failure?")
    assert r["type"] == "counterfactual"
    assert "change from metformin to an SGLT2 inhibitor" in r["headline"]
    assert "R-HF" in r["text"]


def test_counterfactual_same_recommendation(svc):
    r = svc.ask("P3", "What if the eGFR were 25?")
    assert "stay the same" in r["headline"] and "eGFR 25 (recorded: 48)" in r["headline"]


def test_counterfactual_without_parameters_asks_for_them(fresh):
    r = fresh.ask("P1", "What if things were different?")
    assert r["type"] == "counterfactual" and not r["supported"]
    assert r["status"] == "missing-parameters"


def test_statistical_numbers_are_consistent_with_the_cohort(svc):
    import csv
    from pathlib import Path
    rows = list(csv.DictReader((Path(__file__).resolve().parents[1] / "data" / "cohort.csv").open()))
    profile = dict(ascvd="1", hf="0", ckd="0", obese="0", veryHighA1c="0")         # patient P2
    group = [r for r in rows if all(r[k] == v for k, v in profile.items())]
    on_top = [r for r in group if r["received"] == "SGLT2I"]
    r = svc.ask("P2", "What percentage of similar patients received this drug?")
    assert f"{len(on_top)} of {len(group)} prior cases" in r["headline"]
    assert "SYNTHETIC" in r["text"]


def test_case_based_lists_five_cases(svc):
    r = svc.ask("P4", "Which previous patients were similar to this one?")
    assert sum(1 for c in r["components"] if c["role"] == "Prior case") == 5
    assert "SYNTHETIC" in r["text"]


def test_contextual_reports_effect_of_circumstances(svc):
    r = svc.ask("P8", "What about the patient's situation influenced this recommendation?")
    assert "cost is a major concern" in r["headline"]
    assert "CX-COST" not in r["headline"] and "sulfonylurea" in r["text"]


def test_explanation_type_is_not_asserted_only_inferred(fresh):
    r = fresh.ask("P3", "Why not a sulfonylurea?")
    asserted = fresh.kb.query(
        "SELECT ?t WHERE { GRAPH <http://example.org/eo-explain/graph/session> { ?e a ?t } }",
        e=fresh.kb.ds.namespace_manager.expand_curie(f"run:{r['id']}"))
    assert [fresh.kb.label(row["t"]) for row in asserted] == ["Explanation"]
    inferred = fresh.kb.query(
        "SELECT ?t WHERE { GRAPH <http://example.org/eo-explain/graph/inferred> { ?e a ?t } }",
        e=fresh.kb.ds.namespace_manager.expand_curie(f"run:{r['id']}"))
    assert [fresh.kb.label(row["t"]) for row in inferred] == ["Contrastive Explanation"]


def test_unknown_patient_and_empty_question(svc):
    with pytest.raises(KeyError):
        svc.ask("P99", "Why?")
    with pytest.raises(ValueError):
        svc.ask("P1", "   ")
