"""
E1  question -> explanation type, on 150 held-out questions (four offline strategies; plus the
    LLM strategy if EO_LLM_BASE_URL / EO_LLM_MODEL are set)
E1b extraction of question parameters (drug classes, what-if changes) on the 20 test questions that have them
E2  ontology conformance: does a reasoner infer the intended EO type for every generated explanation,
    and do the two reasoners agree?
E3  ablation: remove one component of an explanation and re-classify
E4  competency questions
E5  run time

Everything is deterministic (no randomness, no network) except the optional LLM strategy and timings.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rdflib import Graph  # noqa: E402
from rdflib.namespace import RDF  # noqa: E402

from eoexplain import competency  # noqa: E402
from eoexplain.classify import SimilarityClassifier, eo_prototypes, question_bank  # noqa: E402
from eoexplain.kg import (EO, EP, KB, PROV, RUN, SIO_HAS_ATTRIBUTE, SIO_HAS_CREATOR, SIO_HAS_INPUT,  # noqa: E402
                          SIO_HAS_OUTPUT, SIO_IN_RELATION_TO, SIO_IS_OUTPUT_OF)
from eoexplain.ontology import TYPE_KEYS  # noqa: E402
from eoexplain.service import SUGGESTED_QUESTIONS, ExplanationService  # noqa: E402

RESULTS = ROOT / "results"
STRATEGY_LABELS = {
    "rules": "Cue rules", "eo-sim": "Similarity to EO text only", "kb-sim": "Similarity to EO text + question bank",
    "hybrid": "Hybrid: rules, then similarity", "llm": "LLM (zero-shot, EO definitions in the prompt)",
}


def read_questions(name: str) -> list[dict[str, str]]:
    with (ROOT / "data" / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def score(gold: list[str], predicted: list[str | None]) -> dict[str, Any]:
    n = len(gold)
    correct = sum(g == p for g, p in zip(gold, predicted))
    per_type = {}
    for key in TYPE_KEYS:
        tp = sum(g == key and p == key for g, p in zip(gold, predicted))
        fp = sum(g != key and p == key for g, p in zip(gold, predicted))
        fn = sum(g == key and p != key for g, p in zip(gold, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_type[key] = {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3), "support": tp + fn}
    confusion = [[sum(g == a and p == b for g, p in zip(gold, predicted)) for b in TYPE_KEYS] for a in TYPE_KEYS]
    return {
        "accuracy": correct / n, "correct": correct, "n": n, "ci": list(wilson(correct, n)),
        "macro_f1": sum(v["f1"] for v in per_type.values()) / len(TYPE_KEYS),
        "answered": sum(p is not None for p in predicted), "per_type": per_type, "confusion": confusion,
    }


# ------------------------------------------------------------------------- E1
def e1_classification(svc: ExplanationService) -> dict[str, Any]:
    test, dev = read_questions("questions_test.csv"), read_questions("questions_dev.csv")
    gold_test, gold_dev = [r["type"] for r in test], [r["type"] for r in dev]
    strategies, errors = [], {}
    names = ["rules", "eo-sim", "kb-sim", "hybrid"] + (["llm"] if "llm" in svc.classifiers else [])
    for name in names:
        clf = svc.classifiers[name]
        started = time.perf_counter()
        predicted = [clf.predict(r["question"]).type_key for r in test]
        millis = (time.perf_counter() - started) * 1000 / len(test)
        s = score(gold_test, predicted)
        entry = {"name": name, "label": STRATEGY_LABELS[name], "ms_per_question": round(millis, 3), **s}
        # development set, for the generalisation gap
        if name == "kb-sim":
            # the dev questions ARE this classifier's prototypes, so use leave-one-out
            base, bank = eo_prototypes(svc.eo), question_bank(svc.kb, svc.eo)
            loo = []
            for r in dev:
                rest = [(k, q) for k, q in bank if q != r["question"]]
                loo.append(SimilarityClassifier(base + rest, "kb-sim").predict(r["question"]).type_key)
            entry["dev_accuracy"], entry["dev_note"] = score(gold_dev, loo)["accuracy"], "leave-one-out"
        elif name == "hybrid":
            entry["dev_accuracy"], entry["dev_note"] = None, "not meaningful (dev questions are the fallback's prototypes)"
        else:
            dev_pred = [clf.predict(r["question"]).type_key for r in dev]
            entry["dev_accuracy"], entry["dev_note"] = score(gold_dev, dev_pred)["accuracy"], "resubstitution"
        strategies.append(entry)
        errors[name] = [{"id": r["id"], "question": r["question"], "gold": r["type"], "predicted": p}
                        for r, p in zip(test, predicted) if p != r["type"]]
    return {"test_size": len(test), "dev_size": len(dev), "per_type": len(test) // len(TYPE_KEYS),
            "strategies": strategies, "errors": errors, "types": TYPE_KEYS,
            "llm_evaluated": "llm" in names}


def e1b_parameters(svc: ExplanationService) -> dict[str, Any]:
    gold = json.loads((ROOT / "data" / "params_gold.json").read_text(encoding="utf-8"))
    questions = {r["id"]: r["question"] for r in read_questions("questions_test.csv")}
    base = svc.builder.load_features("P3")
    ops: dict[str, Callable[[Any, Any], bool]] = {
        "eq": lambda a, b: a == b, "lt": lambda a, b: a < b, "ge": lambda a, b: a >= b}
    rows = []
    for qid, expected in gold.items():
        if qid.startswith("_"):
            continue
        q = questions[qid]
        if "drugs" in expected:
            found = svc.parser.drugs(q)
            ok = set(found) == set(expected["drugs"])
            rows.append({"id": qid, "kind": "drug classes", "question": q, "found": found, "ok": ok})
        else:
            found = svc.parser.changes(q, base)
            ok = set(found) == set(expected["changes"]) and all(
                ops[op](found[k], v) for k, cond in expected["changes"].items() for op, v in cond.items())
            rows.append({"id": qid, "kind": "what-if change", "question": q, "found": found, "ok": ok})
    by_kind = {}
    for kind in ("drug classes", "what-if change"):
        subset = [r for r in rows if r["kind"] == kind]
        by_kind[kind] = {"correct": sum(r["ok"] for r in subset), "n": len(subset)}
    return {"rows": rows, "by_kind": by_kind}


# ------------------------------------------------------------------------- E2
EXTRA_QUESTIONS = [
    ("contrastive", "Why not metformin?"), ("contrastive", "Why not insulin?"),
    ("contrastive", "Why not a GLP-1 receptor agonist?"), ("contrastive", "Why this and not a DPP-4 inhibitor?"),
    ("counterfactual", "What if the patient had heart failure?"),
    ("counterfactual", "What if the patient had no cardiovascular disease?"),
    ("counterfactual", "What if cost were a major concern?"), ("counterfactual", "What if the HbA1c were 11%?"),
]


def e2_conformance(svc: ExplanationService, quick: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    results = []
    for patient in svc.patients():
        for type_key, question in SUGGESTED_QUESTIONS + EXTRA_QUESTIONS:
            r = svc.ask(patient["id"], question, force_type=type_key)
            if r["supported"]:
                results.append(r)
    individuals = [RUN[r["id"]] for r in results]
    owl: dict[Any, set] = {}
    owl_seconds = None
    if not quick:
        started = time.perf_counter()
        owl = svc.owlrl.classify_many(individuals)
        owl_seconds = time.perf_counter() - started
    by_type: dict[str, dict[str, Any]] = {}
    for r, individual in zip(results, individuals):
        key = r["subtype"] or r["type"]
        row = by_type.setdefault(key, {"label": r["reasoner"]["intended"], "n": 0, "conforming": 0,
                                       "agree": 0 if owl else "not run", "inferred": Counter()})
        row["n"] += 1
        row["conforming"] += int(r["reasoner"]["conforms"])
        row["inferred"][tuple(r["reasoner"]["inferred"])] += 1
        if owl:
            row["agree"] += int(sorted(svc.kb.label(c) for c in owl[individual]) == r["reasoner"]["inferred"])
    table = []
    for key, row in by_type.items():
        sets = row.pop("inferred")
        assert len(sets) == 1, f"{key}: explanations of one type were classified differently: {sets}"
        table.append({"key": key, **row, "inferred": list(next(iter(sets)))})
    n = len(results)
    conforming = sum(t["conforming"] for t in table)
    agree = sum(t["agree"] for t in table) if owl else None
    summary = (f"{n} explanations were generated ({len(svc.patients())} patients, {len(table)} intended types and "
               f"sub-types, several question variants). Each is stored only as an ep:Explanation. The structural "
               f"checker inferred the intended type for {conforming} of {n}")
    summary += (f"; the OWL 2 RL reasoner (owlrl), run once over all of them, inferred exactly the same set of types "
                f"for {agree} of {n}." if owl else ". The OWL 2 RL cross-check was skipped (--quick).")
    return ({"n": n, "conforming": conforming, "agree": agree, "owlrl_batch_seconds": owl_seconds,
             "by_type": table, "summary": summary}, results)


# ------------------------------------------------------------------------- E3
def _remove_used(of_class):
    def remove(g: Graph, kb) -> int:
        doomed = [(s, p, o) for s, p, o in g.triples((None, PROV.used, None)) if (o, RDF.type, of_class) in kb.asserted]
        for t in doomed:
            g.remove(t)
        return len(doomed)
    return remove


def _remove_pattern(pattern):
    def remove(g: Graph, kb) -> int:
        doomed = list(g.triples(pattern))
        for t in doomed:
            g.remove(t)
        return len(doomed)
    return remove


def _remove_both(g: Graph, kb) -> int:
    return _remove_pattern((None, PROV.used, None))(g, kb)


ABLATIONS = [
    ("contrastive", "P3", "Why not a sulfonylurea?", "every foil (keep the facts)", _remove_used(EO.Foil)),
    ("contrastive", "P3", "Why not a sulfonylurea?", "every fact (keep the foils)", _remove_used(EO.Fact)),
    ("contrastive", "P3", "Why not a sulfonylurea?", "facts and foils", _remove_both),
    ("counterfactual", "P1", "What if the patient had heart failure?", "the altered input used by the what-if statement",
     _remove_both),
    ("counterfactual", "P1", "What if the patient had heart failure?", "only the link from the altered input to the patient record",
     _remove_pattern((None, SIO_IN_RELATION_TO, None))),
    ("scientific", "P3", "What studies support this recommendation?", "the studies the findings come from",
     _remove_pattern((None, PROV.wasGeneratedBy, None))),
    ("scientific", "P3", "What is the mechanism of action of this drug?", "the scientific method the mechanism comes from",
     _remove_pattern((None, PROV.wasGeneratedBy, KB.Pharmacology))),
    ("statistical", "P2", "What percentage of similar patients received this drug?", "the numerical evidence produced by the task",
     _remove_pattern((None, SIO_HAS_OUTPUT, None))),
    ("case_based", "P4", "Which previous patients were similar to this one?", "the prior cases given to the retrieval method",
     _remove_pattern((None, SIO_HAS_INPUT, None))),
    ("contextual", "P8", "What about the patient's situation influenced this recommendation?",
     "link from the contextual knowledge to the patient record", _remove_pattern((None, SIO_IN_RELATION_TO, None))),
    ("everyday", "P2", "Explain this in simple terms.", "link from the experiential knowledge to the user",
     _remove_pattern((None, SIO_IN_RELATION_TO, KB.CurrentUser))),
    ("data", "P5", "What data did the system use?", "the patient record as a direct basis", None),
    ("impact", "P6", "What are the side effects of this drug?", "the statements of consequence",
     _remove_pattern((None, SIO_HAS_ATTRIBUTE, None))),
    ("responsibility", "P7", "Who is responsible for this recommendation?", "the system's developer",
     _remove_pattern((None, SIO_HAS_CREATOR, None))),
    ("rationale", "P2", "Why was this drug recommended?", "the rationale method that produced the reason summary",
     _remove_pattern((None, SIO_IS_OUTPUT_OF, None))),
    ("trace_based", "P3", "What steps did the system take to arrive at this recommendation?", "the trace output of the rule engine",
     _remove_pattern((None, SIO_HAS_OUTPUT, None))),
]


def e3_ablation(svc: ExplanationService, quick: bool) -> dict[str, Any]:
    rows = []
    for type_key, pid, question, removed, remover in ABLATIONS:
        r = svc.ask(pid, question, force_type=type_key)
        individual = RUN[r["id"]]
        graph = svc.owlrl.neighbourhood(individual)
        before = sorted(svc.kb.label(c) for c in svc.checker.classify(individual, graph).inferred)
        assert before == r["reasoner"]["inferred"]
        if remover is None:           # data explanation: drop the direct ep:isBasedOn link to the record
            record = KB[f"{pid}_record"]
            n_removed = int((individual, EP.isBasedOn, record) in graph)
            graph.remove((individual, EP.isBasedOn, record))
        else:
            n_removed = remover(graph, svc.kb)
        assert n_removed > 0, f"ablation removed nothing: {type_key} / {removed}"
        after = sorted(svc.kb.label(c) for c in svc.checker.classify(individual, graph).inferred)
        confirmed = None
        if not quick:
            by_owl = sorted(svc.kb.label(c) for c in svc.owlrl.classify(individual, graph).inferred)
            confirmed = by_owl == after
        rows.append({"type": r["reasoner"]["intended"], "removed": removed, "triples_removed": n_removed,
                     "still": r["reasoner"]["intended"] in after, "inferred": after, "owlrl_confirms": confirmed})
    lost = sum(not r["still"] for r in rows)
    kept = [r for r in rows if r["still"]]
    summary = (f"One component was removed from a generated explanation and the explanation re-classified. In {lost} of "
               f"{len(rows)} ablations the intended type was no longer inferred, so the sufficiency conditions do the "
               f"work. The {len(kept)} exceptions are instructive. Two are contrastive: EO 3.0.0 gives "
               f"eo:ContrastiveExplanation separate owl:equivalentClass axioms for 'based on a recommendation that used "
               f"a fact' and '... that used a foil', so an explanation with facts but no foil (or the reverse) is still "
               f"classified as contrastive, although the class definition speaks of a contrast between the two. The "
               f"third is counterfactual: the link from the altered input to the patient record can be dropped without "
               f"effect, because EO states that every Object Characteristic is in relation to some Object Record, so "
               f"the link is entailed by the input's class alone.")
    if not quick:
        summary += f" The OWL 2 RL reasoner gave the same result in {sum(bool(r['owlrl_confirms']) for r in rows)} of {len(rows)} ablations."
    return {"rows": rows, "summary": summary, "lost": lost, "n": len(rows)}


# ------------------------------------------------------------------------- E4
def e4_competency(svc: ExplanationService) -> dict[str, Any]:
    def col(result: dict[str, Any], name: str) -> list[str]:
        i = result["columns"].index(name)
        return [row[i]["text"] for row in result["rows"]]

    checks: dict[str, Callable[[dict[str, Any]], bool]] = {
        "CQ1": lambda r: col(r, "methodLabel") == ["Decision Tree", "Knowledge based Systems"],
        "CQ2": lambda r: {"What if the major problem was a fasting plasma glucose?",
                          "What other factors about the patient does the system know of?"} <= set(col(r, "questionLabel")),
        "CQ3": lambda r: "Scientific Knowledge" in " ".join(col(r, "restriction")),
        "CQ4": lambda r: col(r, "typeLabel") == ["Contrastive Explanation"],
        "CQ5": lambda r: col(r, "typeLabel") == ["Statistical Explanation"] and col(r, "taskLabel") == ["Inductive Task"],
        "A1": lambda r: len(r["rows"]) >= 12,
        "A2": lambda r: {"Fairness Explanation", "Simulation Based Explanation", "Safety and Performance Explanation"}
                        == set(col(r, "neededType")),
        "A3": lambda r: len(r["rows"]) == 8,
        "A4": lambda r: {"EMPA-REG OUTCOME", "DAPA-HF", "CREDENCE", "DAPA-CKD", "UKPDS 34", "STEP 2", "FLOW", "LEADER",
                         "SUSTAIN-6"} == set(col(r, "trial")),
        "A5": lambda r: len(r["rows"]) >= 8,
    }
    expectations = {
        "CQ1": "the authors' answer: decision trees and knowledge-based systems",
        "CQ2": "includes EO's two user-study questions", "CQ3": "names scientific knowledge",
        "CQ4": "the authors' answer: contrastive explanation",
        "CQ5": "the authors' answer: statistical explanation, generated by an inductive task",
        "A1": "at least twelve inferred types", "A2": "exactly the three unsupported types",
        "A3": "one row per patient", "A4": "all nine trials in the knowledge base are reachable",
        "A5": "at least eight what-if inputs",
    }
    rows = []
    for cq in competency.QUESTIONS:
        started = time.perf_counter()
        result = competency.run_question(svc.kb, svc.eo, cq.id)
        millis = (time.perf_counter() - started) * 1000
        rows.append({"id": cq.id, "question": cq.question, "source": cq.source, "rows": len(result["rows"]),
                     "passed": bool(checks[cq.id](result)), "expected": expectations[cq.id], "ms": round(millis, 1)})
    return {"rows": rows, "passed": sum(r["passed"] for r in rows), "n": len(rows)}


# ------------------------------------------------------------------------- E5
def e5_runtime(svc: ExplanationService, asked: list[dict[str, Any]], e2: dict[str, Any], quick: bool) -> dict[str, Any]:
    startups = []
    for _ in range(5):
        started = time.perf_counter()
        ExplanationService(use_env_llm=False)
        startups.append(time.perf_counter() - started)
    totals = sorted(r["timing_ms"]["total"] for r in asked)
    reasoner = sorted(r["reasoner"]["ms"] for r in asked)
    p95 = totals[min(len(totals) - 1, int(round(0.95 * (len(totals) - 1))))]
    stats = svc.kb.stats()
    rows = [
        {"measure": "Knowledge graph at start-up (ontology + knowledge base)", "value": f"{stats['ontology'] + stats['kb']} triples"},
        {"measure": "Session graph after the E2 run", "value": f"{stats['session']} triples"},
        {"measure": "Start-up (load graph, build classifiers), median of 5", "value": f"{statistics.median(startups):.2f} s"},
        {"measure": f"Question to stored explanation, median of {len(totals)}", "value": f"{statistics.median(totals):.1f} ms"},
        {"measure": "Question to stored explanation, 95th percentile", "value": f"{p95:.1f} ms"},
        {"measure": "Structural type check per explanation, median", "value": f"{statistics.median(reasoner):.1f} ms"},
    ]
    single = None
    if not quick:
        times = []
        for r in asked[:3]:
            started = time.perf_counter()
            svc.owlrl.classify(RUN[r["id"]])
            times.append(time.perf_counter() - started)
        single = statistics.median(times)
        rows.append({"measure": "OWL 2 RL materialisation for one explanation, median of 3", "value": f"{single:.1f} s"})
        rows.append({"measure": f"OWL 2 RL materialisation for all {e2['n']} explanations in one run",
                     "value": f"{e2['owlrl_batch_seconds']:.1f} s"})
    return {"rows": rows, "startup_s": statistics.median(startups), "median_ms": statistics.median(totals),
            "p95_ms": p95, "structural_ms": statistics.median(reasoner), "owlrl_single_s": single}


# -------------------------------------------------------------------- figures
def figures(e1: dict[str, Any]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grid, blue, orange = "#16202a", "#4a5866", "#dfe5ea", "#2a78d6", "#eb6834"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": grid, "text.color": ink,
                         "axes.labelcolor": soft, "xtick.color": soft, "ytick.color": ink, "figure.dpi": 160})
    names: list[str] = []

    # 1. accuracy by strategy (one series: one hue; values labelled directly)
    strategies = e1["strategies"]
    fig, ax = plt.subplots(figsize=(7.2, 0.62 * len(strategies) + 1.5))
    labels = [s["label"] for s in strategies][::-1]
    values = [100 * s["accuracy"] for s in strategies][::-1]
    lows = [100 * (s["accuracy"] - s["ci"][0]) for s in strategies][::-1]
    highs = [100 * (s["ci"][1] - s["accuracy"]) for s in strategies][::-1]
    ax.barh(labels, values, height=0.5, color=blue, xerr=[lows, highs], error_kw={"ecolor": ink, "elinewidth": 1, "capsize": 3})
    for y, (v, hi) in enumerate(zip(values, highs)):
        ax.text(v + hi + 1.5, y, f"{v:.1f}%", va="center", ha="left", color=ink, fontweight="bold")
    ax.axvline(100 / 15, color=soft, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(100 / 15 + 1, -0.72, "chance (1 in 15)", color=soft, fontsize=8.5, va="center")
    ax.set_xlim(0, 112)
    ax.set_ylim(-1.0, len(strategies) - 0.4)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(f"Accuracy on {e1['test_size']} held-out questions (%), 95% Wilson interval")
    ax.xaxis.grid(True, color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Mapping questions to explanation types", loc="left", fontweight="bold", color=ink)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_accuracy.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    names.append("fig_accuracy.png")

    # 2. confusion matrix of the default strategy (magnitude on a grid: one hue, light to dark)
    hybrid = next(s for s in strategies if s["name"] == "hybrid")
    short = [k.replace("_", " ") for k in e1["types"]]
    matrix = hybrid["confusion"]
    fig, ax = plt.subplots(figsize=(7.6, 6.9))
    from matplotlib.colors import LinearSegmentedColormap
    ramp = LinearSegmentedColormap.from_list("one_hue", ["#ffffff", "#cfe0f6", "#2a78d6", "#12407f"])
    ax.imshow(matrix, cmap=ramp, vmin=0, vmax=e1["per_type"])
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=9, color="white" if v > 0.55 * e1["per_type"] else ink)
    ax.set_xticks(range(len(short)), short, rotation=45, ha="right")
    ax.set_yticks(range(len(short)), short)
    ax.set_xlabel("Predicted explanation type")
    ax.set_ylabel("Type the question was written for")
    ax.set_xticks([x - 0.5 for x in range(1, len(short))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(short))], minor=True)
    ax.grid(which="minor", color="#e6ebf0", linewidth=1)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f"Hybrid strategy: {hybrid['correct']} of {hybrid['n']} test questions on the diagonal",
                 loc="left", fontweight="bold", color=ink)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_confusion.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    names.append("fig_confusion.png")

    # 3. per-type F1: default strategy against the ontology-only baseline (two series, legend, shared axis)
    eo_sim = next(s for s in strategies if s["name"] == "eo-sim")
    order = sorted(e1["types"], key=lambda k: hybrid["per_type"][k]["f1"])
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ys = range(len(order))
    for y, key in zip(ys, order):
        a, b = eo_sim["per_type"][key]["f1"], hybrid["per_type"][key]["f1"]
        ax.plot([a, b], [y, y], color=grid, linewidth=2, zorder=1)
    ax.scatter([eo_sim["per_type"][k]["f1"] for k in order], ys, s=52, color=orange, zorder=2, label=STRATEGY_LABELS["eo-sim"],
               edgecolors="white", linewidths=1.2)
    ax.scatter([hybrid["per_type"][k]["f1"] for k in order], ys, s=52, color=blue, zorder=3, label=STRATEGY_LABELS["hybrid"],
               edgecolors="white", linewidths=1.2)
    ax.set_yticks(list(ys), [k.replace("_", " ") for k in order])
    ax.set_xlim(-0.03, 1.05)
    ax.set_xlabel("F1 per explanation type (10 test questions each)")
    ax.xaxis.grid(True, color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.4)
    ax.set_title("Where the question bank and cue rules help", loc="left", fontweight="bold", color=ink, pad=30)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_f1_by_type.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    names.append("fig_f1_by_type.png")
    return names


# --------------------------------------------------------------------- report
def write_markdown(x: dict[str, Any]) -> None:
    pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    e1, e1b, e2, e3, e4, e5 = x["e1"], x["e1b"], x["e2"], x["e3"], x["e4"], x["e5"]
    out = [
        "# EO-Explain: experiment results", "",
        f"Generated on {x['meta']['generated']} by `python experiments/run_experiments.py` "
        f"(Python {x['meta']['python']}, rdflib {x['meta']['rdflib']}, owlrl {x['meta']['owlrl']}; "
        f"{x['meta']['triples']} triples at start-up).", "",
        "## E1. Mapping questions to explanation types", "",
        f"{e1['test_size']} held-out test questions, {e1['per_type']} per explanation type, written and hashed before "
        "any classifier existed and never used for tuning. Chance level is 1/15 = 6.7%. A strategy that abstains is "
        "counted as wrong.", "",
        "| Strategy | Test accuracy | 95% CI (Wilson) | Macro F1 | Answered | Dev accuracy | ms / question |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in e1["strategies"]:
        dev = "n/a" if s["dev_accuracy"] is None else f"{pct(s['dev_accuracy'])} ({s['dev_note']})"
        out.append(f"| {s['label']} | {pct(s['accuracy'])} ({s['correct']}/{s['n']}) | {pct(s['ci'][0])} to {pct(s['ci'][1])} | "
                   f"{s['macro_f1']:.3f} | {s['answered']}/{s['n']} | {dev} | {s['ms_per_question']} |")
    if not e1["llm_evaluated"]:
        out += ["", "The LLM strategy was **not evaluated** in this run (no model configured). Set `EO_LLM_BASE_URL` and "
                    "`EO_LLM_MODEL` and re-run to add its row."]
    hybrid = next(s for s in e1["strategies"] if s["name"] == "hybrid")
    out += ["", "Per-type results of the default (hybrid) strategy:", "", "| Type | Precision | Recall | F1 |", "|---|---|---|---|"]
    for key in e1["types"]:
        m = hybrid["per_type"][key]
        out.append(f"| {key.replace('_', ' ')} | {m['precision']:.2f} | {m['recall']:.2f} | {m['f1']:.2f} |")
    out += ["", f"Test questions the hybrid strategy got wrong ({len(e1['errors']['hybrid'])}):", "",
            "| Id | Question | Written for | Predicted |", "|---|---|---|---|"]
    for err in e1["errors"]["hybrid"]:
        out.append(f"| {err['id']} | {err['question']} | {err['gold'].replace('_', ' ')} | {(err['predicted'] or 'no answer').replace('_', ' ')} |")
    out += ["", "![accuracy](fig_accuracy.png)", "", "![confusion matrix](fig_confusion.png)", "", "![F1 by type](fig_f1_by_type.png)", "",
            "### E1b. Question parameters", "",
            "Parameters parsed from the test questions that carry them, against `data/params_gold.json`. This is a "
            "regression check rather than a held-out estimate: the parser's patterns were designed with these twenty "
            "questions in view.", ""]
    for kind, v in e1b["by_kind"].items():
        out.append(f"- {kind}: {v['correct']} of {v['n']} questions parsed exactly as expected")
    wrong = [r for r in e1b["rows"] if not r["ok"]]
    if wrong:
        out += ["", "Not parsed as expected:", ""] + [f"- {r['id']} \"{r['question']}\" -> {r['found']}" for r in wrong]
    out += ["", "## E2. Ontology conformance of generated explanations", "", e2["summary"], "",
            "| Intended type | Explanations | Intended type inferred | OWL 2 RL agrees | Types inferred |", "|---|---|---|---|---|"]
    for t in e2["by_type"]:
        out.append(f"| {t['label']} | {t['n']} | {t['conforming']} | {t['agree']} | {', '.join(t['inferred'])} |")
    out += ["", "Additional types are entailed by EO itself: Trace Based is a subclass of Rationale; Clinical Pearls of "
                "Everyday; Evidence Based and Mechanistic of Scientific; and the sufficiency condition of Safety and "
                "Performance coincides with one disjunct of the Data condition.", "",
            "## E3. Ablation of explanation components", "", e3["summary"], "",
            "| Explanation type | Component removed | Still classified as the type? | Types inferred afterwards | OWL 2 RL confirms |",
            "|---|---|---|---|---|"]
    for r in e3["rows"]:
        confirms = {True: "yes", False: "NO", None: "not run"}[r["owlrl_confirms"]]
        out.append(f"| {r['type']} | {r['removed']} | {'yes' if r['still'] else 'no'} | {', '.join(r['inferred']) or 'none'} | {confirms} |")
    out += ["", "## E4. Competency questions", "", f"{e4['passed']} of {e4['n']} checks passed.", "",
            "| Id | Question | Source | Rows | Expected | Check | ms |", "|---|---|---|---|---|---|---|"]
    for r in e4["rows"]:
        out.append(f"| {r['id']} | {r['question']} | {r['source']} | {r['rows']} | {r['expected']} | {'passed' if r['passed'] else 'FAILED'} | {r['ms']} |")
    out += ["", "## E5. Run time", "", "| Measure | Value |", "|---|---|"]
    out += [f"| {r['measure']} | {r['value']} |" for r in e5["rows"]]
    out += ["", f"Timings are from one machine ({x['meta']['machine']}) and will differ elsewhere.", ""]
    (RESULTS / "RESULTS.md").write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="skip the slow OWL 2 RL cross-checks")
    parser.add_argument("--figures-only", action="store_true", help="redraw the figures and RESULTS.md from results/results.json")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.figures_only:
        stored = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))
        print("redrew", figures(stored["e1"]))
        write_markdown(stored)
        return
    import owlrl
    import rdflib

    svc = ExplanationService()
    stats = svc.kb.stats()
    print("E1  question classification ...", flush=True)
    e1 = e1_classification(svc)
    for s in e1["strategies"]:
        print(f"    {s['label']:<42} {100 * s['accuracy']:5.1f}%  macro-F1 {s['macro_f1']:.3f}")
    e1b = e1b_parameters(svc)
    print("E2  ontology conformance ...", flush=True)
    e2, asked = e2_conformance(svc, args.quick)
    print(f"    {e2['conforming']}/{e2['n']} conform; OWL 2 RL agrees on {e2['agree']}")
    print("E4  competency questions ...", flush=True)
    e4 = e4_competency(svc)
    print(f"    {e4['passed']}/{e4['n']} passed")
    print("E3  ablation ...", flush=True)
    e3 = e3_ablation(svc, args.quick)
    print(f"    type lost in {e3['lost']}/{e3['n']} ablations")
    print("E5  run time ...", flush=True)
    e5 = e5_runtime(svc, asked, e2, args.quick)
    results = {
        "meta": {"generated": date.today().isoformat(), "python": platform.python_version(),
                 "rdflib": rdflib.__version__, "owlrl": getattr(owlrl, "__version__", "unknown"),
                 "machine": f"{platform.system()} {platform.machine()}", "quick": args.quick,
                 "triples": stats["ontology"] + stats["kb"],
                 "llm": svc.status()["llm"]},
        "e1": e1, "e1b": e1b, "e2": e2, "e3": e3, "e4": e4, "e5": e5,
    }
    results["figures"] = figures(e1)
    (RESULTS / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    write_markdown(results)
    print(f"wrote {RESULTS / 'results.json'}, RESULTS.md and {len(results['figures'])} figures")
    failed = e2["conforming"] != e2["n"] or e4["passed"] != e4["n"] or (e2["agree"] is not None and e2["agree"] != e2["n"])
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
