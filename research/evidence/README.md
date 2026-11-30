# Counting a patient's evidence once

The baseline and two evaluations run on CPU with the data included in this Git repository. From the repository root, install the pinned Python environment and run the study.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r research/evidence/requirements.txt
bash research/evidence/run.sh
```

Tested with Python 3.12.14. The first script stops the pipeline on a published-score mismatch. To rebuild the two-page PDF from this directory, run `pdflatex note.tex`. The included Git bundle can be cloned using `git clone MoBayes-research.bundle MoBayes`. The resulting repository contains the input KBs and archived observations. The upstream revision is 4324c614950ff067c9101b885e6b93a8c5975547. The numeric loader repair is in the main world model. The appendix copy preserves the published loader for reproduction. No API credential is needed.

## Verified

- The Table 2 replay uses only released extracted values, confidence weights for follow-up answers, the KB and prior for inference. Saved predictions and posteriors serve as audit targets. See [baseline.csv](results/baseline.csv), [case audit](results/baseline_cases.csv) and [engine checks](results/engine_checks.json).
- Appendix B.2 and the code do multi-feature intake on the opening. The bulk prompt enumerates allowable IDs and values, asks for ordinal confidence, omits silence, permits supported overlaps and requests demographics. The PatientSim benchmark discards the demographics object, normalizes values, drops unknowns and caps weights at 0.8. Subsequent turns target one feature. The legacy PatientSim path can clarify an unknown once. The unified benchmark follows its separate question loop.
- The repeated-evidence issue comes from updating the posterior before overwriting the same evidence key. The case-level output, [paired contrasts](results/paired.csv), [full metrics](results/metrics.csv), [reliability diagram](results/reliability.png) and [prediction analysis](results/prediction.csv) distinguish correctness, signed bias and absolute calibration error.
- Each adaptive run uses the repaired numeric loader, including the asked-only comparator. The 400 IDs are disjoint from both published PatientSim subsets. The [split manifest](results/adaptive_split.json) enumerates them. Eight hundred perturbation replays cover 100 independently authored simulator transcripts including cases with no known answer. Questions-to-threshold there are censored at the logged horizon. See the reached indicator.
- The ledger in accounting.py accepts structured Report objects and a released WorldModel. Use one ledger per patient episode. It keeps a chronological report history, active values and disputes. Controlled speech is independently parsed from text using schema-derived names. It cannot extract arbitrary clinical prose. Numeric inputs and duplicate/correction posterior identities are exercised by check_engine.py.

## Assumed

- Confirmed scripted reports have weight 0.8, hedges 0.5. Unknown sparse profile items stay unknown. Supplied details come from the case, independently of diagnosis, and selected extras can also be asked about. A repeated true detail can improve accuracy in this simulation. Raw record frequency does not estimate clinic prevalence.
- The alternative repeat model adds at most a quarter-weight confirmation per mention, capped at 0.95 for the gain. Its dependence parameter is a sensitivity assumption. Only positive generic/productive cough has a cross-feature implication rule. Broader symptom dependence remains unsolved.
- Clinical losses, minimum exposure, interview cap and study endpoints are specified in [the protocol](PROTOCOL.md). Clarification opportunity counts questions with an unresolved earlier spoken gap. Retention uses the latest distinct feature-value pairs spoken in this episode. Quantitative retention uses the digit-valued subset. These operationalizations adapt the user's metrics. The Azerbaijan percentages were not benchmark targets.
- Two thousand patient bootstrap resamples preserve within-person comparisons. Intervals are marginal and exploratory. Brier differences condition on fitted predictions. At 20% discordance, about 628 independent patients are needed to detect a five-point paired accuracy effect (normal approximation). ECE and rare unsafe commits require separate precision targets. With zero wrong commits, about 299 independent commitments are needed for a one-sided 95% binomial upper limit below 1%.

## Failed or unverified

- Fresh PatientSim generation stopped at credential preflight. No patient or sensor API sessions ran. One archived opening lacks enough information for exact posterior replay without fitting its missing weight. The published aggregate scores still reconstruct. No simulator was retrained.
- The archived Set B replays use the numeric repair and a common 0.8 opening weight. PatientSim reproduced 50/50 logged top diagnoses and HT-sim 49/50. Full confidence discrepancies are in [the fidelity audit](results/external_fidelity.csv). Comparisons are paired against our own clean replay. The two simulator sets are distinct and both use simulated language. The echo intervention is at the parsed-observation boundary.
- In the initially uncorrected adaptive loader, digit-valued profile facts failed schema matching. That run was superseded. The regression test checks all affected count rows against the original CSV. The controlled original arm preserves asked-feature handling while sharing the modified policy, grammar, and numeric fix with competitors. Only the Table 2 replay reproduces the published baseline settings.
- ECE improved under naive repetition in the controlled study. Retention and clarification failed to improve held-out correctness prediction. Only two unique patients had wrong commitments in the controlled study. A rare-event predictor could not be validated.
- No clinician assessed realism. The [20-dialogue review form](results/clinician_review.md) mixes ten unedited simulator dialogues and ten controlled interviews. Withhold the separate review key from the reviewer. No email was sent. No patient outcomes, real-clinic utility, or unconstrained extractor accuracy were measured.

## Methods that changed the implementation

Grouping repeated reports by underlying observation follows [Cochrane Handbook chapter 4](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-04). Separating an uncertain report from a denial and asking a resolution question draws on [CDC cognitive interviewing](https://www.cdc.gov/nchs/ccqder/question-evaluation/cognitive-interviewing.html). Preserving both statements and soliciting clarification on disagreement draws on [Rule 613](https://www.govinfo.gov/content/pkg/USCODE-2024-title28/html/USCODE-2024-title28-app-federalru-dup2-rule613.htm). See [MoBayes v3](https://arxiv.org/html/2604.20022v3) for the original diagnostic procedure.
