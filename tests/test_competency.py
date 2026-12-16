"""Competency questions return the answers the EO papers give (CQ1-CQ5) and sensible session answers."""
import pytest

from eoexplain.competency import QUESTIONS, run_select


def column(result, name):
    i = result["columns"].index(name)
    return [row[i]["text"] for row in result["rows"]]


@pytest.fixture(scope="module")
def session():
    from eoexplain.service import ExplanationService
    svc = ExplanationService(use_env_llm=False)
    svc.ask("P3", "Why not a sulfonylurea?")
    svc.ask("P1", "What if the patient had heart failure?")
    svc.ask("P2", "What studies support this recommendation?")
    svc.ask("P2", "Is this recommendation biased?")
    svc.ask("P5", "How reliable is this system?")
    return svc


def test_ten_questions_with_sources():
    assert [q.id for q in QUESTIONS] == ["CQ1", "CQ2", "CQ3", "CQ4", "CQ5", "A1", "A2", "A3", "A4", "A5"]
    assert all(q.source and q.sparql for q in QUESTIONS)


def test_cq1_methods_for_trace_based(session):
    r = session.run_competency_question("CQ1")
    assert column(r, "methodLabel") == ["Decision Tree", "Knowledge based Systems"]      # the authors' answer


def test_cq2_counterfactual_example_questions(session):
    labels = column(session.run_competency_question("CQ2"), "questionLabel")
    assert "What if the major problem was a fasting plasma glucose?" in labels          # EO's own user-study question
    assert "What if the eGFR was below 30?" in labels                                   # our question bank
    assert "What if the patient had heart failure?" in labels                           # asked in this session


def test_cq3_components_of_scientific_explanation(session):
    r = session.run_competency_question("CQ3")
    rendered = " ".join(column(r, "restriction"))
    assert "Scientific Knowledge" in rendered and "System Recommendation" in rendered and "study" in rendered


def test_cq4_fact_and_foil_give_contrastive(session):
    r = session.run_competency_question("CQ4")
    assert column(r, "typeLabel") == ["Contrastive Explanation"]
    assert column(r, "explanations") == ["2"]            # EO's shipped example + the one asked here


def test_cq5_numerical_evidence(session):
    r = session.run_competency_question("CQ5")
    assert column(r, "typeLabel") == ["Statistical Explanation"] and column(r, "taskLabel") == ["Inductive Task"]


def test_a2_lists_uncovered_needs(session):
    r = session.run_competency_question("A2")
    assert column(r, "question") == ["Is this recommendation biased?", "How reliable is this system?"]
    assert column(r, "neededType") == ["Fairness Explanation", "Safety and Performance Explanation"]
    assert set(column(r, "status")) == {"unsupported"}


def test_a3_a4_a5(session):
    a3 = session.run_competency_question("A3")
    assert len(a3["rows"]) == 4 and "R-HF" in " ".join(column(a3, "firedRules"))
    a4 = session.run_competency_question("A4")
    assert {"EMPA-REG OUTCOME", "DAPA-HF", "CREDENCE", "DAPA-CKD", "UKPDS 34"} <= set(column(a4, "trial"))
    a5 = session.run_competency_question("A5")
    assert column(a5, "wouldRecommend") == ["SGLT2 inhibitor"]


def test_coverage_summary(session):
    c = session.coverage()
    assert c["questions"] == 5 and c["answered"] == 3
    by_key = {t["key"]: t for t in c["types"]}
    assert by_key["fairness"]["asked"] == 1 and by_key["fairness"]["unanswered"] == 1
    assert by_key["contrastive"]["answered"] == 1
    assert c["conformance"] == {"checked": 3, "conforming": 3}


def test_only_read_queries_allowed(session):
    with pytest.raises(ValueError):
        run_select(session.kb, session.eo, "INSERT DATA { <a:b> <a:c> <a:d> }")
    with pytest.raises(ValueError):
        run_select(session.kb, session.eo, "# SELECT\nDROP ALL")
    ask = run_select(session.kb, session.eo, "ASK { eo:TraceBasedExplanation rdfs:subClassOf eo:RationaleExplanation }")
    assert ask["rows"][0][0]["text"] == "true"
    sel = run_select(session.kb, session.eo, "PREFIX x: <http://x/> SELECT (COUNT(*) AS ?n) WHERE { ?p a t2d:Patient }")
    assert sel["rows"][0][0]["text"] == "8"
