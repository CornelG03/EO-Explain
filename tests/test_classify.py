"""Question classification and parameter extraction."""
import hashlib
from pathlib import Path

import pytest

from eoexplain.classify import RuleClassifier, tokenize
from eoexplain.llm import parse_type, ungrounded_numbers

ROOT = Path(__file__).resolve().parents[1]


def test_test_set_is_the_frozen_one():
    """The held-out questions were fixed (and hashed) before any classifier was written."""
    recorded = (ROOT / "data" / "questions_test.sha256").read_text().split()[0]
    actual = hashlib.sha256((ROOT / "data" / "questions_test.csv").read_bytes()).hexdigest()
    assert actual == recorded


def test_test_questions_are_not_in_the_knowledge_graph(svc):
    import csv
    test = {r["question"] for r in csv.DictReader((ROOT / "data" / "questions_test.csv").open(encoding="utf-8"))}
    bank = {str(r["l"]) for r in svc.kb.query("SELECT ?l WHERE { ?q a sio:SIO_000085 ; rdfs:label ?l }")}
    assert len(test) == 150 and not (test & bank)


@pytest.mark.parametrize("question,expected", [
    ("Why this drug and not metformin?", "contrastive"),
    ("What if the patient had heart failure?", "counterfactual"),
    ("How did the system arrive at this recommendation?", "trace_based"),
    ("What evidence supports this recommendation?", "scientific"),
    ("Who is responsible for this system?", "responsibility"),
    ("Is the system biased?", "fairness"),
    ("Why was this drug recommended?", "rationale"),
])
def test_rules_on_development_style_questions(question, expected):
    assert RuleClassifier().predict(question).type_key == expected


def test_rules_abstain_without_a_cue():
    prediction = RuleClassifier().predict("Hello there")
    assert prediction.type_key is None and prediction.confidence == 0.0


def test_hybrid_falls_back_to_similarity(svc):
    prediction = svc.classifiers["hybrid"].predict("Trials?")
    assert prediction.type_key == "scientific"
    prediction = svc.classifiers["hybrid"].predict("xyzzy")
    assert prediction.type_key is None


def test_prototypes_come_from_ontology_and_question_bank(svc):
    eo_sim, kb_sim = svc.classifiers["eo-sim"], svc.classifiers["kb-sim"]
    assert len(kb_sim.prototypes) == len(eo_sim.prototypes) + 90
    assert {k for k, _ in eo_sim.prototypes} == set(t.key for t in svc.eo.types())


def test_tokenize_keeps_question_words_and_makes_bigrams():
    tokens = tokenize("Why not the other drugs?")
    assert "why" in tokens and "not" in tokens and "why_not" in tokens and "the" not in tokens


def test_parse_type_tolerates_wrapping():
    assert parse_type('{"type": "contrastive"}') == "contrastive"
    assert parse_type('Sure! ```json\n{"type": "Trace_Based", "confidence": 0.9}\n```') == "trace_based"
    assert parse_type("statistical") == "statistical"
    assert parse_type('{"type": "funny"}') is None and parse_type("no idea") is None


def test_grounding_guard_numbers():
    facts = "HR 0.86 (95% CI 0.74-0.99) in 7,020 participants; score 3.0"
    assert ungrounded_numbers("Hazard ratio 0.86 among 7020 people, score 3", facts) == []
    assert ungrounded_numbers("Hazard ratio 0.68 among 7020 people", facts) == ["0.68"]


# ---------------------------------------------------------------- parameters
@pytest.mark.parametrize("question,expected", [
    ("Why not a GLP-1 receptor agonist?", ["GLP1RA"]),
    ("Why was an SGLT2 inhibitor chosen instead of a sulfonylurea?", ["SGLT2I", "SU"]),
    ("Why dapagliflozin and not linagliptin?", ["SGLT2I", "DPP4I"]),
    ("Why wasn't pioglitazone recommended?", ["TZD"]),
    ("Why this drug?", []),
    ("Why not sulfonylureas or insulin?", ["SU", "INS"]),
])
def test_drug_mentions(svc, question, expected):
    assert svc.parser.drugs(question) == expected


@pytest.mark.parametrize("question,expected", [
    ("What if the eGFR was below 30?", {"egfr": 29.0}),
    ("What if the patient had heart failure?", {"hf": True}),
    ("Suppose the patient had no cardiovascular disease, what then?", {"ascvd": False}),
    ("What if the HbA1c were 9.5%?", {"a1c": 9.5}),
    ("What would change if the patient preferred tablets?", {"prefersOral": True}),
    ("What if the patient could not afford expensive drugs?", {"costSensitive": True}),
    ("What if the patient were 82 years old and had albuminuria?", {"age": 82.0, "albuminuria": True}),
    ("What if she had chronic kidney disease?", {"egfr": 45.0}),
    ("What if the patient did not live alone?", {"hypoglycemiaConcern": False}),
    ("What if things were different?", {}),
])
def test_what_if_changes(svc, question, expected):
    base = svc.builder.load_features("P1")
    assert svc.parser.changes(question, base) == expected


def test_mechanism_focus(svc):
    assert svc.parser.focus("What is the mechanism of action?") == "mechanism"
    assert svc.parser.focus("Which trials support this?") is None
