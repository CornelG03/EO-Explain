"""Both reasoners reproduce the authors' inference and agree with each other."""
from rdflib import Graph
from rdflib.namespace import RDF

from eoexplain.kg import EO, PROV, RUN, SIO_IN_RELATION_TO


def labels(svc, classes):
    return sorted(svc.kb.label(c) for c in classes)


def test_authors_contrastive_example_is_inferred(svc):
    """EO ships eo:ContrastiveExpInstance typed only as ep:Explanation (Fig. 3 of the clinical example)."""
    structural = svc.checker.classify(EO.ContrastiveExpInstance)
    assert labels(svc, structural.inferred) == ["Contrastive Explanation"]
    assert (EO.ContrastiveExpInstance, RDF.type, EO.ContrastiveExplanation) in svc.kb.inferred


def test_owlrl_agrees_on_authors_example(svc):
    owl = svc.owlrl.classify(EO.ContrastiveExpInstance)
    assert labels(svc, owl.inferred) == ["Contrastive Explanation"]


def test_owlrl_and_structural_agree_on_generated_explanations(fresh):
    questions = [
        ("P3", "Why not a sulfonylurea?"), ("P1", "What if the patient had heart failure?"),
        ("P2", "What steps did the system take to arrive at this recommendation?"),
        ("P5", "What studies support this recommendation?"), ("P8", "Explain this in simple terms."),
        ("P4", "What data did the system use?"), ("P6", "Which previous patients were similar to this one?"),
        ("P7", "What percentage of similar patients received this drug?"),
    ]
    results = [fresh.ask(pid, q) for pid, q in questions]
    individuals = [RUN[r["id"]] for r in results]
    by_owlrl = fresh.owlrl.classify_many(individuals)
    for r, individual in zip(results, individuals):
        assert labels(fresh, by_owlrl[individual]) == r["reasoner"]["inferred"], r["question"]


def test_justification_names_axiom_and_triples(svc):
    r = svc.ask("P3", "Why not a sulfonylurea?")
    conditions = [j["condition"] for j in r["reasoner"]["justification"]]
    assert any("Fact" in c and "Foil" in c for c in conditions)
    edges = r["reasoner"]["justification"][0]["edges"]
    assert {e["property"] for e in edges} == {"is based on", "used"}
    assert {e["object_is"] for e in edges} == {"System Recommendation", "Fact", "Foil"}


def _neighbourhood(svc, individual) -> Graph:
    return svc.owlrl.neighbourhood(individual)


def test_ablation_counterfactual_needs_the_altered_input(fresh):
    r = fresh.ask("P1", "What if the eGFR were 25?")
    data = _neighbourhood(fresh, RUN[r["id"]])
    assert labels(fresh, fresh.checker.classify(RUN[r["id"]], data).inferred) == ["Counterfactual Explanation"]
    data.remove((None, PROV.used, None))
    assert fresh.checker.classify(RUN[r["id"]], data).inferred == set()


def test_link_to_object_record_is_entailed_by_the_class_of_the_altered_input(fresh):
    """eo:ObjectCharacteristic subClassOf ('in relation to' some Object Record): dropping the asserted
    link changes nothing, and both reasoners know it (OWL 2 RL rule scm-svf1)."""
    r = fresh.ask("P1", "What if the eGFR were 25?")
    data = _neighbourhood(fresh, RUN[r["id"]])
    data.remove((None, SIO_IN_RELATION_TO, None))
    structural = fresh.checker.classify(RUN[r["id"]], data)
    assert labels(fresh, structural.inferred) == ["Counterfactual Explanation"]
    assert labels(fresh, fresh.owlrl.classify(RUN[r["id"]], data).inferred) == ["Counterfactual Explanation"]
    edges = fresh.checker.describe(structural)[0]["edges"]
    assert any(e["object_is"].startswith("entailed") for e in edges)


def test_ablation_eo3_contrastive_does_not_need_a_foil(fresh):
    """Documented finding: EO 3.0.0 also has fact-only and foil-only equivalence axioms."""
    r = fresh.ask("P3", "Why not a sulfonylurea?")
    data = _neighbourhood(fresh, RUN[r["id"]])
    for s, p, o in list(data.triples((None, PROV.used, None))):
        if (o, RDF.type, EO.Foil) in data:
            data.remove((s, p, o))
    assert labels(fresh, fresh.checker.classify(RUN[r["id"]], data).inferred) == ["Contrastive Explanation"]
    data.remove((None, PROV.used, None))
    assert fresh.checker.classify(RUN[r["id"]], data).inferred == set()


def test_verify_endpoint_logic(fresh):
    r = fresh.ask("P2", "Why was this drug recommended?")
    v = fresh.verify(r["id"])
    assert v["agrees_with_structural"] and v["conforms"]
    assert fresh.verify(r["id"]) is v                       # cached
