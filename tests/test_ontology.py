"""The Explanation Ontology is reused unmodified and read correctly."""
import hashlib
from pathlib import Path

from rdflib import URIRef
from rdflib.namespace import OWL

from eoexplain.kg import EO, EP
from eoexplain.ontology import ORIGINAL_NINE, TYPE_IRIS, split_example_questions

ROOT = Path(__file__).resolve().parents[1]
# sha256 of Ontologies/v3/explanation-ontology.owl in tetherless-world/explanation-ontology @ 1e56ce7
EO_SHA256 = "48470f3c9985b686f7784575f2d03967dce5f5d11712d468c876977f4e215898"


def test_ontology_file_is_the_published_one():
    digest = hashlib.sha256((ROOT / "ontology" / "explanation-ontology.owl").read_bytes()).hexdigest()
    assert digest == EO_SHA256


def test_version_is_3_0_0(svc):
    version = svc.kb.value(URIRef("https://purl.org/heals/eo"), OWL.versionIRI)
    assert str(version) == "https://purl.org/heals/eo/3.0.0"


def test_fifteen_types_found(svc):
    types = svc.eo.types()
    assert len(types) == 15 == len(TYPE_IRIS)
    assert sum(t.original for t in types) == 9 == len(ORIGINAL_NINE)


def test_every_type_has_examples_and_conditions(svc):
    for t in svc.eo.types():
        assert t.examples, t.key
        assert t.conditions, t.key
        assert t.short_description, t.key


def test_definitions_present_where_eo_has_them(svc):
    without = {t.key for t in svc.eo.types() if not t.definition}
    assert without == {"safety_performance", "impact", "fairness", "responsibility"}


def test_explanation_classes_include_subtypes(svc):
    classes = svc.eo.explanation_classes()
    assert EO.ClinicalPearl in classes and EO.Evidence_Based_Explanation in classes
    assert EP.Explanation not in classes
    assert set(TYPE_IRIS.values()) <= classes


def test_trace_based_is_a_rationale_explanation_in_v3(svc):
    assert "Rationale Explanation" in svc.eo.get("trace_based").parents


def test_split_example_questions():
    text = 'Addresses a question of the form, "Why this and not that?" and "Why A?"'
    assert split_example_questions(text) == ["Why this and not that?", "Why A?"]
    assert split_example_questions("What is the impact?") == ["What is the impact?"]


def test_render_condition_uses_labels(svc):
    conditions = svc.eo.get("statistical").conditions
    assert len(conditions) == 1
    assert "Inductive Task" in conditions[0] and "Numerical Evidence" in conditions[0]
    assert "'has output' some" in conditions[0]
