# EO-Explain: experiment results

Generated on 2026-11-19 by `python experiments/run_experiments.py` (Python 3.13.18, rdflib 7.6.0, owlrl 7.6.2; 8883 triples at start-up).

## E1. Mapping questions to explanation types

150 held-out test questions, 10 per explanation type, written and hashed before any classifier existed and never used for tuning. Chance level is 1/15 = 6.7%. A strategy that abstains is counted as wrong.

| Strategy | Test accuracy | 95% CI (Wilson) | Macro F1 | Answered | Dev accuracy | ms / question |
|---|---|---|---|---|---|---|
| Cue rules | 68.0% (102/150) | 60.2% to 74.9% | 0.762 | 117/150 | 98.9% (resubstitution) | 0.042 |
| Similarity to EO text only | 32.7% (49/150) | 25.7% to 40.5% | 0.338 | 147/150 | 43.3% (resubstitution) | 0.057 |
| Similarity to EO text + question bank | 73.3% (110/150) | 65.7% to 79.8% | 0.735 | 149/150 | 42.2% (leave-one-out) | 0.135 |
| Hybrid: rules, then similarity | 80.0% (120/150) | 72.9% to 85.6% | 0.806 | 149/150 | n/a | 0.051 |

The LLM strategy was **not evaluated** in this run (no model configured). Set `EO_LLM_BASE_URL` and `EO_LLM_MODEL` and re-run to add its row.

Per-type results of the default (hybrid) strategy:

| Type | Precision | Recall | F1 |
|---|---|---|---|
| case based | 0.73 | 0.80 | 0.76 |
| contextual | 0.75 | 0.90 | 0.82 |
| contrastive | 0.78 | 0.70 | 0.74 |
| counterfactual | 0.82 | 0.90 | 0.86 |
| everyday | 1.00 | 0.70 | 0.82 |
| scientific | 1.00 | 0.70 | 0.82 |
| simulation based | 0.82 | 0.90 | 0.86 |
| statistical | 0.64 | 0.70 | 0.67 |
| trace based | 0.89 | 0.80 | 0.84 |
| data | 0.73 | 0.80 | 0.76 |
| rationale | 0.56 | 0.90 | 0.69 |
| safety performance | 0.86 | 0.60 | 0.71 |
| impact | 0.90 | 0.90 | 0.90 |
| fairness | 1.00 | 0.80 | 0.89 |
| responsibility | 1.00 | 0.90 | 0.95 |

Test questions the hybrid strategy got wrong (30):

| Id | Question | Written for | Predicted |
|---|---|---|---|
| T005 | Are there precedents for giving this drug to someone with this profile? | case based | rationale |
| T009 | Is there a patient in the cohort whose situation mirrors this one? | case based | contextual |
| T014 | How did the fact that he lives alone affect what you proposed? | contextual | impact |
| T025 | Why was pioglitazone not chosen instead? | contrastive | rationale |
| T026 | Why did you prefer empagliflozin to a DPP-4 inhibitor? | contrastive | rationale |
| T027 | Why is metformin ranked below the SGLT2 inhibitor? | contrastive | rationale |
| T040 | What happens to the recommendation if albuminuria is absent? | counterfactual | simulation based |
| T045 | Explain it to me like I'm not a doctor. | everyday | contrastive |
| T049 | What common-sense reason is there for taking this pill? | everyday | rationale |
| T050 | Any clinical pearls about using this drug? | everyday | rationale |
| T052 | Which clinical trials back the use of this drug in patients like this? | scientific | case based |
| T055 | How does this medication work at the physiological level? | scientific | statistical |
| T056 | What does the literature say about this drug for heart failure? | scientific | counterfactual |
| T069 | Can you play out the scenario of adopting this recommendation? | simulation based | contextual |
| T078 | What share of the cohort was started on an SGLT2 inhibitor? | statistical | contrastive |
| T079 | How frequent is it for patients like him to reach target on this drug? | statistical | case based |
| T080 | What is the success rate among similar patients? | statistical | case based |
| T084 | How did the system get from the patient data to this result? | trace based | data |
| T086 | Can I see the decision path that led here? | trace based | rationale |
| T098 | Did the system look at the eGFR and the HbA1c? | data | counterfactual |
| T100 | Which variables from the chart were considered? | data | contextual |
| T104 | What led you to propose this medication? | rationale | statistical |
| T114 | What steps were taken to ensure the robustness of the system? | safety performance | trace based |
| T116 | How often is the system wrong? | safety performance | statistical |
| T117 | Can I trust the output of this system? What is its track record? | safety performance | data |
| T120 | What is the error rate of this decision support tool? | safety performance | statistical |
| T128 | What downsides come with this therapy? | impact | simulation based |
| T135 | Does the tool disadvantage older patients? | fairness | safety performance |
| T139 | Could the data the system relies on be skewed towards certain populations? | fairness | data |
| T149 | Which person or team stands behind this software? | responsibility | no answer |

![accuracy](fig_accuracy.png)

![confusion matrix](fig_confusion.png)

![F1 by type](fig_f1_by_type.png)

### E1b. Question parameters

Parameters parsed from the test questions that carry them, against `data/params_gold.json`. This is a regression check rather than a held-out estimate: the parser's patterns were designed with these twenty questions in view.

- drug classes: 10 of 10 questions parsed exactly as expected
- what-if change: 10 of 10 questions parsed exactly as expected

## E2. Ontology conformance of generated explanations

168 explanations were generated (8 patients, 13 intended types and sub-types, several question variants). Each is stored only as an ep:Explanation. The structural checker inferred the intended type for 168 of 168; the OWL 2 RL reasoner (owlrl), run once over all of them, inferred exactly the same set of types for 168 of 168.

| Intended type | Explanations | Intended type inferred | OWL 2 RL agrees | Types inferred |
|---|---|---|---|---|
| Rationale Explanation | 8 | 8 | 8 | Rationale Explanation |
| Contrastive Explanation | 40 | 40 | 40 | Contrastive Explanation |
| Counterfactual Explanation | 40 | 40 | 40 | Counterfactual Explanation |
| Trace Based Explanation | 8 | 8 | 8 | Rationale Explanation, Trace Based Explanation |
| Evidence Based Explanation | 7 | 7 | 7 | Evidence Based Explanation, Scientific Explanation |
| Mechanistic Explanation | 9 | 9 | 9 | Mechanistic Explanation, Scientific Explanation |
| Statistical Explanation | 8 | 8 | 8 | Statistical Explanation |
| Case Based Explanation | 8 | 8 | 8 | Case Based Explanation |
| Contextual Explanation | 8 | 8 | 8 | Contextual Explanation |
| Clinical Pearls | 8 | 8 | 8 | Clinical Pearls, Everyday Explanation |
| Data Explanation | 8 | 8 | 8 | Data Explanation, Safety and Performance Explanation |
| Impact Explanation | 8 | 8 | 8 | Impact Explanation |
| Responsibility Explanation | 8 | 8 | 8 | Responsibility Explanation |

Additional types are entailed by EO itself: Trace Based is a subclass of Rationale; Clinical Pearls of Everyday; Evidence Based and Mechanistic of Scientific; and the sufficiency condition of Safety and Performance coincides with one disjunct of the Data condition.

## E3. Ablation of explanation components

One component was removed from a generated explanation and the explanation re-classified. In 13 of 16 ablations the intended type was no longer inferred, so the sufficiency conditions do the work. The 3 exceptions are instructive. Two are contrastive: EO 3.0.0 gives eo:ContrastiveExplanation separate owl:equivalentClass axioms for 'based on a recommendation that used a fact' and '... that used a foil', so an explanation with facts but no foil (or the reverse) is still classified as contrastive, although the class definition speaks of a contrast between the two. The third is counterfactual: the link from the altered input to the patient record can be dropped without effect, because EO states that every Object Characteristic is in relation to some Object Record, so the link is entailed by the input's class alone. The OWL 2 RL reasoner gave the same result in 16 of 16 ablations.

| Explanation type | Component removed | Still classified as the type? | Types inferred afterwards | OWL 2 RL confirms |
|---|---|---|---|---|
| Contrastive Explanation | every foil (keep the facts) | yes | Contrastive Explanation | yes |
| Contrastive Explanation | every fact (keep the foils) | yes | Contrastive Explanation | yes |
| Contrastive Explanation | facts and foils | no | none | yes |
| Counterfactual Explanation | the altered input used by the what-if statement | no | none | yes |
| Counterfactual Explanation | only the link from the altered input to the patient record | yes | Counterfactual Explanation | yes |
| Evidence Based Explanation | the studies the findings come from | no | none | yes |
| Mechanistic Explanation | the scientific method the mechanism comes from | no | none | yes |
| Statistical Explanation | the numerical evidence produced by the task | no | none | yes |
| Case Based Explanation | the prior cases given to the retrieval method | no | none | yes |
| Contextual Explanation | link from the contextual knowledge to the patient record | no | none | yes |
| Clinical Pearls | link from the experiential knowledge to the user | no | none | yes |
| Data Explanation | the patient record as a direct basis | no | none | yes |
| Impact Explanation | the statements of consequence | no | none | yes |
| Responsibility Explanation | the system's developer | no | none | yes |
| Rationale Explanation | the rationale method that produced the reason summary | no | none | yes |
| Trace Based Explanation | the trace output of the rule engine | no | none | yes |

## E4. Competency questions

10 of 10 checks passed.

| Id | Question | Source | Rows | Expected | Check | ms |
|---|---|---|---|---|---|---|
| CQ1 | Which AI methods are capable of generating a trace-based explanation? | Chari et al. 2024, Table 6, Q1 | 2 | the authors' answer: decision trees and knowledge-based systems | passed | 139.0 |
| CQ2 | What example questions have been identified for counterfactual explanations? | Chari et al. 2024, Table 6, Q2 (authors' query, unchanged) | 48 | includes EO's two user-study questions | passed | 125.0 |
| CQ3 | What are the components of a scientific explanation? | Chari et al. 2024, Table 6, Q3 (authors' query, unchanged) | 2 | names scientific knowledge | passed | 5.0 |
| CQ4 | Given that the system compared medications (a fact for one, a foil for the other), which explanation type can it provide? | Chari et al. 2024, Table 6, Q4 | 1 | the authors' answer: contrastive explanation | passed | 2685.9 |
| CQ5 | Which explanation type suits a question about numerical evidence, and how would the system generate the answer? | Chari et al. 2024, Table 6, Q5 | 1 | the authors' answer: statistical explanation, generated by an inductive task | passed | 214.9 |
| A1 | Which explanation types has the system produced in this session, as classified by the reasoner? | This project (cf. Chari et al. 2024, Table 7, Q1) | 16 | at least twelve inferred types | passed | 22.9 |
| A2 | Which user questions could the system NOT answer - which user needs are not covered? | This project (research question of RR1) | 24 | exactly the three unsupported types | passed | 33.2 |
| A3 | What does the system recommend for each patient it has seen, and which rules fired? | This project | 8 | one row per patient | passed | 12.5 |
| A4 | Which published trials back the recommendation given to each patient? | This project | 11 | all nine trials in the knowledge base are reachable | passed | 20.9 |
| A5 | Which altered inputs did counterfactual explanations use, and what would the system have recommended? | This project | 40 | at least eight what-if inputs | passed | 46.8 |

## E5. Run time

| Measure | Value |
|---|---|
| Knowledge graph at start-up (ontology + knowledge base) | 8883 triples |
| Session graph after the E2 run | 8018 triples |
| Start-up (load graph, build classifiers), median of 5 | 0.38 s |
| Question to stored explanation, median of 168 | 15.1 ms |
| Question to stored explanation, 95th percentile | 56.5 ms |
| Structural type check per explanation, median | 8.8 ms |
| OWL 2 RL materialisation for one explanation, median of 3 | 4.0 s |
| OWL 2 RL materialisation for all 168 explanations in one run | 26.8 s |

Timings are from one machine (Linux x86_64) and will differ elsewhere.
