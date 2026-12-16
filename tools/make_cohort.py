"""Generate data/cohort.csv - a SYNTHETIC cohort of 240 prior cases.

Nothing in this file is real patient data.  Features are drawn from simple
distributions with a fixed seed; "received" is the treatment the rule engine
would recommend in 80% of cases and another eligible option otherwise; and
"reachedGoal" is a simulated coin flip.  The cohort exists only to demonstrate
how case-based and statistical explanations are built and represented.
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eoexplain.kg import KnowledgeBase  # noqa: E402
from eoexplain.recommender import BOOLEAN_KEYS, NUMERIC_KEYS, Recommender  # noqa: E402

N = 240
SEED = 42
PREVALENCE = {
    "ascvd": 0.30, "hf": 0.15, "albuminuria": 0.25, "mtcHistory": 0.02, "pancreatitisHistory": 0.03,
    "costSensitive": 0.25, "prefersOral": 0.30, "hypoglycemiaConcern": 0.20,
}


def clipped(rng: random.Random, mean: float, sd: float, low: float, high: float) -> float:
    return min(high, max(low, rng.gauss(mean, sd)))


def main() -> None:
    rng = random.Random(SEED)
    recommender = Recommender(KnowledgeBase(load_cohort=False))
    rows = []
    for i in range(1, N + 1):
        f = {
            "age": int(rng.uniform(40, 86)),
            "a1c": round(clipped(rng, 8.3, 1.3, 6.5, 13.0), 1),
            "egfr": int(clipped(rng, 70, 22, 15, 110)),
            "bmi": round(clipped(rng, 30, 5, 19, 45), 1),
        }
        for key, p in PREVALENCE.items():
            f[key] = rng.random() < p
        rec = recommender.recommend(f)
        recommended = rec.top.drug.code if rec.top else ""
        others = [o.drug.code for o in rec.ranking if o.drug.code != recommended]
        received = recommended if (recommended and rng.random() < 0.8) or not others else rng.choice(others[:3])
        p_goal = 0.50 + (0.12 if received == recommended else 0.0) - 0.04 * (f["a1c"] - 8.0)
        reached = rng.random() < min(0.9, max(0.1, p_goal))
        row = {"id": f"C{i:03d}"}
        row.update({k: f[k] for k in NUMERIC_KEYS})
        row.update({k: int(f[k]) for k in BOOLEAN_KEYS})
        row.update({
            "ckd": int(rec.features["ckd"]), "obese": int(f["bmi"] >= 30), "veryHighA1c": int(f["a1c"] > 10),
            "recommended": recommended, "received": received, "reachedGoal": int(reached),
        })
        rows.append(row)
    path = ROOT / "data" / "cohort.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} synthetic cases)")


if __name__ == "__main__":
    main()
