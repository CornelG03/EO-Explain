"""The rule engine behaves as the encoded guideline statements say."""
import pytest

from eoexplain.recommender import INPUT_KEYS

EXPECTED_TOP = {"P1": "MET", "P2": "SGLT2I", "P3": "SGLT2I", "P4": "GLP1RA",
                "P5": "GLP1RA", "P6": "INS", "P7": "SGLT2I", "P8": "MET"}


def features(svc, pid, **changes):
    f = dict(svc.builder.load_features(pid))
    f.update(changes)
    return f


def test_rules_and_drugs_loaded_from_graph(svc):
    r = svc.recommender
    assert len(r.rules) == 17
    assert [k for k in r.drugs] == ["MET", "SGLT2I", "GLP1RA", "DPP4I", "SU", "TZD", "INS"]
    assert {rule.kind for rule in r.rules} == {"indication", "context", "exclusion"}
    assert all(rule.citation and rule.source_label for rule in r.rules)


@pytest.mark.parametrize("pid,code", sorted(EXPECTED_TOP.items()))
def test_expected_recommendation(svc, pid, code):
    rec = svc.recommender.recommend(features(svc, pid))
    assert rec.top.drug.code == code


def test_metformin_excluded_below_egfr_30_and_not_started_below_45(svc):
    r = svc.recommender
    assert r.recommend(features(svc, "P1", egfr=29)).option("MET").excluded
    assert r.recommend(features(svc, "P1", egfr=40)).option("MET").excluded
    assert not r.recommend(features(svc, "P1", egfr=45)).option("MET").excluded


def test_sglt2_not_started_below_egfr_20(svc):
    rec = svc.recommender.recommend(features(svc, "P3", egfr=18))
    assert rec.option("SGLT2I").excluded
    assert rec.top.drug.code == "GLP1RA"


def test_glp1_excluded_with_mtc_or_pancreatitis_history(svc):
    r = svc.recommender
    assert r.recommend(features(svc, "P7")).option("GLP1RA").excluded
    assert r.recommend(features(svc, "P4", pancreatitisHistory=True)).option("GLP1RA").excluded


def test_pioglitazone_excluded_in_heart_failure(svc):
    assert svc.recommender.recommend(features(svc, "P3")).option("TZD").excluded


def test_ckd_is_derived(svc):
    r = svc.recommender
    assert r.recommend(features(svc, "P1")).features["ckd"] is False
    assert r.recommend(features(svc, "P1", egfr=59)).features["ckd"] is True
    assert r.recommend(features(svc, "P1", albuminuria=True)).features["ckd"] is True


def test_ascvd_counterfactual_from_the_paper(svc):
    """The companion paper's example: 'What if the patient had an ASCVD risk factor?'"""
    rec = svc.recommender.recommend(features(svc, "P1", ascvd=True))
    assert rec.top.drug.code == "SGLT2I" and rec.tie_broken      # tied with GLP-1 RA; oral agent first


def test_trace_records_every_rule(svc):
    rec = svc.recommender.recommend(features(svc, "P8"))
    rule_steps = [s for s in rec.steps if s["kind"] == "rule"]
    assert len(rule_steps) == 17
    assert [s["n"] for s in rec.steps] == list(range(1, len(rec.steps) + 1))
    assert rec.steps[-1]["kind"] == "select"


def test_scores_are_sums_of_contributions(svc):
    for pid in EXPECTED_TOP:
        rec = svc.recommender.recommend(features(svc, pid))
        for option in rec.options.values():
            assert option.score == pytest.approx(sum(w for _, w in option.contributions))


def test_missing_feature_is_rejected(svc):
    f = features(svc, "P1")
    del f["egfr"]
    with pytest.raises(ValueError):
        svc.recommender.recommend(f)
    assert set(INPUT_KEYS) == set(features(svc, "P1"))
