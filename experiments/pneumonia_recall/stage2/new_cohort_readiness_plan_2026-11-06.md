# QRadAssist New-Cohort Readiness Plan

**Prepared:** 2026-11-06  
**Status:** Planning only; no new cohort has been accessed or evaluated.

## Decision

The existing `valid.csv` cohort is excluded from any future confirmatory evaluation. Its results have informed prior model decisions, so it cannot now provide an independent confirmation. This plan does not inspect or use that cohort, its labels, predictions, or metrics.

The pneumonia detection issue remains **unresolved**. Existing development results are not evidence of reliable clinical performance. Keep the application checkpoint, application threshold, and existing experiment artifacts unchanged while a new independent cohort and its protocol are prepared.

## Proposed cohort and minimum size

Acquire a new, patient-disjoint cohort from an external site or a later, non-overlapping time period. Prefer consecutive eligible patients from the intended-use population. Use one prospectively defined index frontal chest radiograph per patient for the primary analysis. If multiple studies per patient must be included, preserve patient clusters in all uncertainty estimates and report the number of patients as well as images.

As an initial precision floor, target at least:

- **400 adjudicated pneumonia-positive patients**.
- **1,000 adjudicated pneumonia-negative patients**.

These counts are planning targets, not a formal power guarantee or a claim that a smaller cohort is always inadequate. With a two-sided 95% Wilson interval, 400 positive cases give a worst-case sensitivity interval width of about 9.8 percentage points; 1,000 negative cases give an interval width of about 3.7 points when specificity is 90%. The final calculation should be signed off before acquisition and should account for the expected operating point, desired precision, prevalence, subgroup reporting, and the paired model comparisons. There is no universal sample size for diagnostic accuracy; it depends on those assumptions and the desired interval precision ([sample-size planning guidance](https://pmc.ncbi.nlm.nih.gov/articles/PMC10137289/)).

For a consecutive cohort, let `π` be the anticipated patient-level pneumonia prevalence. To meet both event-count targets, the approximate total is:

`N ≥ max(400 / π, 1,000 / (1 − π))`.

Illustrative totals are 40,000 patients at 1% prevalence, 20,000 at 2%, or 8,000 at 5%. These are arithmetic examples only, not estimates of the new site’s prevalence. A case-enriched sample can help collect enough positive cases, but it distorts prevalence-sensitive quantities such as average precision and precision/PPV unless sampling is accounted for. A consecutive representative cohort is preferred for those measures and for intended-use interpretation.

Before acquisition is considered sufficient, calculate a formal sample-size plan for the pre-specified primary paired comparison and confidence-interval widths. Increase the target if needed for adequate precision in AUROC/AP differences, important subgroups, missing or indeterminate labels, or site/device strata. Do not use old held-out outcomes to set these assumptions.

## Cohort integrity and data-quality gates

An independent data custodian should control the cohort and labels, and complete these checks before model scores are released:

1. **Independence and deduplication:** confirm no patient appears in model training, development, the repeatedly used tuning set, or any previously evaluated cohort. Compare custodian-generated salted patient identifiers and available encounter identifiers; detect exact and near-duplicate images with cryptographic and perceptual hashes. Resolve overlaps before locking the cohort. Keep the crosswalk with the custodian.
2. **Eligibility and representativeness:** predefine inclusion/exclusion rules, index-study selection, frontal-view requirements, care setting, age range, and study period. Record the full patient flow and reasons for exclusions. Document site, scanner/vendor, acquisition method, AP/PA view, portable status, and relevant demographic groups.
3. **Image integrity:** verify DICOM or source-image decoding, orientation, dimensions, view metadata, pixel-value handling, corruption, duplicates, and image-quality failures. Define exclusions without model outputs and report counts by reason.
4. **Reference labels:** define pneumonia at the index-study level and a fixed label window/source (for example, radiology plus clinical adjudication, as approved by clinical experts). Use at least two qualified readers blinded to model identity and scores, with a pre-specified third-reader or consensus process for disagreement. Preserve indeterminate labels as a separately reported category or apply a pre-specified adjudication rule; do not silently convert them to negative.
5. **Label audit:** measure inter-reader agreement and adjudication frequency, audit a random sample of agreements, and document label availability and missingness. Readers must not see predictions or thresholds.
6. **Governance:** obtain required ethics, privacy, and data-use approvals. Store a manifest, protocol version, access log, label specification, and checksums under controlled access.

Patient-disjoint partitioning is important for medical-imaging evaluation, and reporting should make data partitions, sample sizes, cutoffs, and external evaluation explicit ([CLAIM 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/), [STARD-AI](https://www.nature.com/articles/s41591-025-03953-8)).

## Locked evaluation protocol to sign before unblinding

The protocol and code should be versioned, hashed, and approved by the clinical and statistical leads before any model prediction is generated on the new cohort.

### Models and comparisons

Freeze these checkpoint files and record their SHA-256 hashes in the signed protocol:

| Role | Checkpoint | SHA-256 |
|---|---|---|
| Primary comparator | `experiments/full_gpu/best_full_model.pt` | `4b74019200acc0d0e7a9cdc7d5e005a6fb31ad55a482e947759808fd9726315a` |
| Primary challenger | `experiments/pneumonia_recall/stage2/recovery_2026-11-06/best_stage2_candidate_epoch_02.pt` | `9879121ca33a0f771ccebb799a0ce40ed8363c7eaff78e0909b43be33d8e66d6` |
| Secondary comparator | `experiments/pneumonia_recall/full_cohort/best_weighted_full_cohort.pt` | `cca1a599e45f4b37f3c9180fe59c666345a121c9fda0ea039063a6b0f4a8db93` |

The primary confirmatory contrast should be Stage 2 versus the original baseline. The previous weighted candidate is a pre-declared secondary comparator. All three are evaluated on the same locked cohort; do not choose a “winner” by comparing test results, retrain, or promote a model based on this single evaluation. The hashes above are copied from the prior audit and must be independently re-verified against the files immediately before protocol lock.

### Threshold and operating point

- Primary operating-point analysis: use the existing **0.5 threshold** for every model, with the score interpretation and class mapping frozen in code before predictions are produced.
- Do not choose or adjust a threshold using the new cohort’s labels, scores, or results.
- If a different operating threshold is required for intended use, select it using development data only, freeze the selection algorithm and numeric threshold before the new cohort is opened, and record it as a separate pre-specified analysis.
- The clinical team must approve a clinically acceptable false-positive-rate ceiling and any sensitivity target before lock. No ceiling or target should be invented from the new cohort. If the frozen development procedure cannot meet the agreed operating constraints, report that no feasible threshold was identified; do not relax the constraints after seeing results.

### Outcomes and statistical analysis

Report for pneumonia, for each model and with paired differences where applicable:

- AUROC and average precision (AP), with 95% confidence intervals.
- At the locked threshold: sensitivity, specificity, false-positive rate, precision/PPV, false positives, and false negatives, with denominators and 95% confidence intervals.
- Confusion matrices, score distributions, and the pre-specified precision-recall and ROC curves. Curves are descriptive; do not use them to select a new threshold.
- Other disease-class discrimination and operating-point metrics using the same frozen output mapping and threshold rules, plus calibration measures such as Brier score if those are validated and pre-specified.
- Patient flow, exclusions, indeterminate/missing labels, and results by pre-specified clinically relevant subgroups and site/device strata where sample sizes support meaningful estimates.

Use paired patient-level bootstrap resampling (for example, 10,000 replicates, with the seed and interval method fixed in advance) for AUROC/AP differences and other paired model contrasts. If more than one image per patient is included, resample patients with all their images together. For simple sensitivity/specificity proportions, report exact or Wilson intervals as specified in the statistical analysis plan. State clearly when subgroup intervals are too wide for conclusions. Follow transparent reporting of discrimination, calibration, and clinical utility ([TRIPOD+AI](https://www.bmj.com/content/385/bmj-2023-078378)).

### One-time access and no post-result changes

The custodian should retain labels and the patient crosswalk until the protocol, code, checkpoint hashes, and analysis plan are frozen. Then release the locked evaluation data once to the approved evaluation process. Archive inputs, predictions, logs, code/version hashes, and outputs. After results are inspected, do not alter model weights, thresholds, cohort rules, exclusions, or the primary analysis and rerun the same cohort as if it were confirmatory. Any new model or changed protocol requires another independent cohort.

## Readiness checklist

Proceed to the one-time evaluation only when every item below is recorded as complete:

- [ ] A genuinely new, patient-disjoint cohort is secured; the old `valid.csv` cohort is excluded.
- [ ] Minimum positive/negative patient counts and formal precision/power targets are approved.
- [ ] Eligibility, index-study, image-quality, label, indeterminate-case, and subgroup rules are locked.
- [ ] Patient-level overlap and duplicate checks pass through the independent custodian.
- [ ] Model files and SHA-256 hashes are re-verified; output mapping and inference code are frozen.
- [ ] Primary threshold is frozen at 0.5, or any alternative development-selected numeric threshold and procedure are frozen before access.
- [ ] Primary contrast, outcomes, confidence-interval methods, bootstrap procedure, and multiplicity/subgroup handling are signed off.
- [ ] The custodian confirms that no new-cohort predictions or labels have been examined by the model-development team.
- [ ] The evaluation environment, access log, and immutable archive location are ready.

Until these gates pass, the recommendation is **not ready for confirmatory evaluation**. No new cohort was accessed and no model evaluation was performed in preparing this plan. QRadAssist’s pneumonia detection remains unresolved.

## References

1. Sounderajah V, et al. An elaboration on sample size planning for performing a one-sample sensitivity and specificity analysis. *Journal of Clinical Epidemiology*. 2023. [Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC10137289/).
2. Mongan J, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. *Radiology: Artificial Intelligence*. [Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/).
3. Sounderajah V, et al. The STARD-AI reporting guideline for diagnostic accuracy studies using artificial intelligence. *Nature Medicine*. 2025. [Article](https://www.nature.com/articles/s41591-025-03953-8).
4. Collins GS, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*. 2024. [Article](https://www.bmj.com/content/385/bmj-2023-078378).
