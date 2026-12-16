# EO-Explain

Research Report 2 (software project and experiments) - Gunescu Corneliu

A small clinical decision-support prototype for type 2 diabetes that **explains
its own recommendations using the Explanation Ontology (EO)**. A user asks a
question about a recommendation ("Why not a sulfonylurea?", "What if the eGFR
were 25?"). The system

1. maps the question to one of EO's fifteen explanation types,
2. builds the explanation as RDF from the components EO says that type needs,
3. stores it as a plain `ep:Explanation` and lets a reasoner **infer its type
   from EO's sufficiency conditions**,
4. answers competency questions about itself with SPARQL, including *which user
   needs it could not cover*.

Papers the project is based on:

* Chari et al., "Explanation Ontology in Action: A Clinical Use-Case", ISWC 2020 (demo).
* Chari et al., "Explanation Ontology: A general-purpose, semantic representation
  for supporting user-centered explanations", Semantic Web 15(4), 2024.

> **Not for clinical use.** The patients are invented, the cohort is synthetic
> and the rule base is a simplified, unreviewed encoding of a few guideline
> recommendations. It exists to study the ontology.

## Run it

```bash
pip install -r requirements.txt

python run.py                           # web application at http://127.0.0.1:5000
python -m pytest -q                     # 202 tests, about 40 seconds
python experiments/run_experiments.py   # all experiments, about 2 minutes
```

Everything works offline; no account or API key is needed.

### The five views of the web application

| View | What it shows |
|---|---|
| **Explain** | Pick one of 8 patients, see the record and the recommendation, ask a question. Each answer can be unfolded: how the question was classified, the components the explanation was built from (each an instance of an ontology class), the ontology check (which sufficiency condition matched, through which triples) and the RDF that was stored. |
| **Explanation types** | The fifteen types as read from the ontology file: definition, example questions, sufficiency conditions, and whether this system can produce them. |
| **Competency questions** | Ten SPARQL queries (five from Table 6 of the 2024 paper, five about this system), runnable and editable. |
| **Coverage** | Questions asked in the session, per explanation type, answered or not - computed with SPARQL. The session can be downloaded as Turtle. |
| **Experiments** | The results of `experiments/run_experiments.py`. |

### Optional: a language model

The system does not need a language model. If one is configured it is used for
two bounded jobs: choosing the explanation type of a question, and rewording an
explanation that was already assembled from the knowledge graph (a rewrite that
introduces a number not present in the retrieved facts is rejected). Any server
that speaks the OpenAI chat-completions protocol works, for example a local
[Ollama](https://ollama.com):

```bash
export EO_LLM_BASE_URL=http://localhost:11434/v1
export EO_LLM_MODEL=llama3.2
python run.py                           # "language model" appears as a strategy
python experiments/run_experiments.py   # adds an LLM row to experiment E1
```

The results shipped in `results/` were produced **without** a language model, so
they contain no LLM row.

## How the ontology is used

* `ontology/explanation-ontology.owl` is EO 3.0.0, unmodified.
  `ontology/sio-module.ttl` holds the SIO and PROV terms EO refers to (extracted
  by `tools/extract_sio_module.py`). `ontology/t2d.ttl` is a small application
  ontology whose classes are aligned to EO classes.
* Nothing about the fifteen types is hard-coded: labels, definitions, example
  questions and sufficiency conditions are read from the ontology at start-up
  (`eoexplain/ontology.py`).
* An explanation is asserted only as `ep:Explanation`, linked with
  `ep:isBasedOn` to its components (recommendation, facts, foils, trace, trial
  findings, prior cases, ...). Its type is then *inferred*
  (`eoexplain/reasoner.py`) by two independent reasoners:
  * a structural instance checker written for this project - fast (about 10 ms per explanation)
    and able to say *why* (which axiom matched, through which triples);
  * `owlrl`, a standard OWL 2 RL reasoner, as the reference (about 4 s).
* The knowledge graph is an rdflib `Dataset` with four named graphs: `ontology`,
  `kb` (rules, drugs, trial evidence, patients, cohort, question bank),
  `session` (questions and explanations created at run time) and `inferred`
  (types added by the reasoner).

Twelve of the fifteen types are supported. Fairness, simulation-based and
safety-and-performance explanations are **refused with a reason**: the prototype
has no bias audit, no simulation model and no clinical validation, so it has
nothing truthful to base them on. Those questions are still recorded, which is
what makes the coverage query meaningful.

## Experiments (see `results/RESULTS.md`)

| | Question | Result |
|---|---|---|
| E1 | Can a question be mapped to the right explanation type? 150 held-out questions, 10 per type | hybrid strategy 80.0% (95% CI 72.9 to 85.6); chance is 6.7% |
| E2 | Does a reasoner infer the intended type for every generated explanation? | 168 of 168, and both reasoners agree on all 168 |
| E3 | If one component is removed, is the type still inferred? | no in 13 of 16 ablations; the 3 exceptions come from how EO 3.0.0 is axiomatised |
| E4 | Competency questions | 10 of 10 checks pass |
| E5 | Run time | question to stored explanation: about 15 ms (median) |

The test questions (`data/questions_test.csv`) were written before any
classifier existed and were not used for tuning; their SHA-256 is in
`data/questions_test.sha256`. The cue rules and the question bank were written
from EO's own text and `data/questions_dev.csv`.

## Layout

```
run.py                      start the web application
eoexplain/
  kg.py                     namespaces, loading, SPARQL helpers
  ontology.py               reads explanation types and class expressions from EO
  recommender.py            guideline rule engine (rules live in data/guideline.ttl)
  classify.py               question -> explanation type (rules, similarity, hybrid)
  questions.py              question parameters (drug classes, what-if changes)
  explainers.py             one generator per explanation type; builds the RDF
  reasoner.py               structural instance checker and OWL 2 RL wrapper
  competency.py             competency questions (SPARQL)
  llm.py                    optional language-model client with grounding guard
  service.py                the pipeline: question in, explanation out
  web/                      Flask application (one page, JSON API)
ontology/                   EO 3.0.0, SIO/PROV module, application ontology
data/                       rules and evidence, patients, cohort, question sets
experiments/                run_experiments.py
results/                    RESULTS.md, results.json, figures
tests/                      pytest suite
tools/                      scripts that generated the data files
```

## Data and sources

* Guideline rules: a simplified encoding of recommendations 9.5, 9.7, 9.8, 9.10,
  9.11, 9.19 and 9.20 of *ADA Standards of Care in Diabetes-2026, Section 9*
  (Diabetes Care 2026;49(Suppl. 1):S183-S215). The numeric weights are a design
  choice of this prototype and are not part of the guideline.
* Trial findings: the primary publications of EMPA-REG OUTCOME, LEADER,
  SUSTAIN-6, DAPA-HF, CREDENCE, DAPA-CKD, FLOW, UKPDS 34 and STEP 2.
* Patients P1-P8 are invented vignettes. The cohort of 240 prior cases is
  synthetic (`tools/make_cohort.py`, fixed seed); its outcomes are simulated.

## Licences

The Explanation Ontology is distributed under Apache-2.0
(`ontology/EXPLANATION-ONTOLOGY-LICENSE.txt`); SIO under CC BY 4.0.
