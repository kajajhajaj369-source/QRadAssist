# QRadAssist Pneumonia Experiment — Pre-Held-Out Audit

**Audit date:** 2026-11-06  
**Repository root:** `E:\College\QRadAssist` (paths are relative to this root unless shown as absolute).  
**Scope:** Read-only audit before any proposed held-out evaluation. No training, model inference, checkpoint writes, application changes, or held-out cohort reads were performed for this audit.

## Executive decision

**The Stage 2 candidate is not ready for a valid one-time evaluation on the existing held-out cohort.** Earlier experiment records establish that the same internal CheXpert `valid.csv` cohort has already been evaluated for the original full-GPU baseline and an earlier weighted candidate. Its labels and results were used in a documented model comparison and non-promotion decision. Reusing that cohort to assess Stage 2 would be a repeated, adaptive test and must not be described as a fresh or independent held-out evaluation.

The audit did not open `valid.csv`, the held-out metric file, or any held-out predictions. This finding comes from the historical experiment report and the prior evaluation script's source code. Stage 2 training and the three-way tuning comparison themselves use only the training and shared tuning partitions, according to their code and recorded metadata.

## 1. Checkpoint identity and hashes

SHA-256 and file sizes were computed from the current checkpoint files. The hashes match those stored in the Stage 2 tuning comparison JSON.

| Role | Exact path | Bytes | SHA-256 |
|---|---|---:|---|
| Original full-GPU baseline | `E:\College\QRadAssist\experiments\full_gpu\best_full_model.pt` | 28,446,149 | `4b74019200acc0d0e7a9cdc7d5e005a6fb31ad55a482e947759808fd9726315a` |
| Previous weighted epoch-2 candidate | `E:\College\QRadAssist\experiments\pneumonia_recall\full_cohort\best_weighted_full_cohort.pt` | 28,456,475 | `cca1a599e45f4b37f3c9180fe59c666345a121c9fda0ea039063a6b0f4a8db93` |
| Stage 2 epoch-2 candidate | `E:\College\QRadAssist\experiments\pneumonia_recall\stage2\recovery_2026-11-06\best_stage2_candidate_epoch_02.pt` | 28,442,641 | `9879121ca33a0f771ccebb799a0ce40ed8363c7eaff78e0909b43be33d8e66d6` |

**Result: PASS.** All three files exist and their current hashes match the evaluation record. No checkpoint was written or modified by the audit.

## 2. Active application checkpoint and threshold

Current source configuration in `src/api/app.py:36-49` sets `DEFAULT_INFERENCE_CHECKPOINT` to `experiments/full_gpu/best_full_model.pt`; `src/api/app.py:181` and `:230` call `generate_report(probs)` without an override. `src/models/classical/report.py:52` defines the report cutoff default as `0.5`.

The active default checkpoint therefore resolves to the original full-GPU file above, SHA-256 `4b74019200acc0d0e7a9cdc7d5e005a6fb31ad55a482e947759808fd9726315a`. No candidate promotion or application/configuration edit occurred in the tuning comparison or this audit. `QRADASSIST_CHECKPOINT_PATH` was unset in the audit shell.

**Result: PASS for the repository default configuration.** The application and report-helper file timestamps predate the tuning comparison artifacts, and this audit made no edits to them. A process-specific environment override or already-running service's loaded checkpoint could not be verified from this workspace; the service process environment was not accessible. No pre-comparison hash snapshot of the app configuration was recorded, so the historical byte-for-byte comparison is unavailable. The recorded default and threshold are verified, while live-process state remains unverified.

## 3. Held-out-use audit

### Verified evidence

- `experiments/pneumonia_recall/evaluate_locked_candidate.py:26` sets `TEST_CSV` to `valid.csv`; lines `101` and `107-108` read that CSV and run inference on it for the baseline and the earlier weighted candidate. Lines `30-31` identify a `locked_test_metrics.json` output and a threshold selected from tuning data.
- `experiments/pneumonia_recall/experiment_report.md:26-27` states that a held-out evaluation was run on **202 frontal images from 200 patients**. The report describes the results and the resulting decision not to promote the earlier weighted candidate. The audit read this report as documentary evidence only; it did not read the held-out CSV or `locked_test_metrics.json`.
- The earlier weighted-candidate records identify `data/splits/val_manifest.csv` as the tuning manifest and state that epoch selection used highest Pneumonia AP. The report documents a tuning-selected research threshold of `0.03` for at least 90% sensitivity.
- `experiments/pneumonia_recall/stage2/train_stage2.py:247-268, 414` loads `train_manifest.csv`, forms a deterministic patient-disjoint split within that training data, and evaluates the selection subset from `Subset(full, val_idx)`. It does not load `valid.csv` or `val_manifest.csv`; `TUNING_CSV` is recorded as reserved metadata only.
- `stage2_metrics_after_epoch_02.json` records `held_out_cohort_loaded: false` and `reserved_tuning_cohort_loaded: false` for Stage 2 training. The three-way comparison runner loads only `train_manifest.csv` and `val_manifest.csv` (`run_tuning_comparison.py:22-23, 167-168`) and records `held_out_cohort_loaded: false`.

### Finding and limits

**Result: FAIL for the assertion that held-out data/results have never been used in the experiment history.** Historical use is positively documented. The historical evaluation predates Stage 2 and did not score the Stage 2 candidate, but it did expose held-out labels/results for earlier candidates and influenced a model-selection/non-promotion decision. That makes the same cohort unsuitable as a fresh, one-time confirmatory test for Stage 2.

**Verified for the current Stage 2 and three-way tuning run:** their source code and metadata show no held-out cohort loading. This audit did not open held-out data, labels, predictions, or `locked_test_metrics.json`.

**Cannot establish:** absence of unlogged manual access, copies, or experiments outside the checked repository records. The repository does not provide a complete historical filesystem-access log. The audit also cannot verify whether an external service process has a checkpoint override in its own environment.

## 4. Tuning comparison artifact consistency

The artifacts are under `E:\College\QRadAssist\experiments\pneumonia_recall\stage2\tuning_comparison_2026-11-06\`.

Checks performed read-only:

1. Loaded the saved tuning predictions (`probabilities` shape `[3, 18994, 3]`, plus targets and masks); no model inference was run.
2. Confirmed the stored targets and masks exactly match the current `val_manifest.csv` labels in the same row order. The manifest hash matches the comparison metadata.
3. Recomputed AUROC, AP, fixed-0.5 confusion metrics, threshold-grid metrics, target-sensitivity cutoffs, and Pneumonia PR coordinates from the saved predictions. All match `comparison_metrics.json` for all three diseases and all three checkpoints.
4. Regenerated the report body from the JSON payload in memory and confirmed it matches `comparison_report.md` (which also contains an execution note).
5. Verified that the PR PNG decodes successfully at 1730 × 1136 pixels. `render_pr_curve.py` reads the JSON PR coordinates to draw the figure.
6. Confirmed zero patient overlap between the 172,033-image training manifest (58,081 patients) and the shared tuning manifest (18,994 images; 6,453 patients).

**Result: PASS.** The comparison report, metrics JSON, PR curve, and raw predictions are mutually consistent. All three checkpoint hashes also match the JSON record.

### Artifact hashes

| Artifact | SHA-256 |
|---|---|
| `data/splits/train_manifest.csv` | `6f8a2036a4a01c05730243fbb6c2e01c488d6f066b953ee596c826a5b0ba7daa` |
| `data/splits/val_manifest.csv` | `045c7053777ec050e718d812e65da208b9598d535189c771194bac4bfdbf2a72` |
| `stage2/tuning_comparison_2026-11-06/comparison_metrics.json` | `9ca6c1d38318bbbf6ac14907176f058b73c9cc5a66098ac56d9a3e66d5fd18fd` |
| `stage2/tuning_comparison_2026-11-06/comparison_report.md` | `08e2c0ee9e0d48cd045841fb2d2105f7e080e578138bb078e1d3511c91351630` |
| `stage2/tuning_comparison_2026-11-06/pneumonia_precision_recall.png` | `61e44d7ee4831e417c0561836af3f3947fb4afc4954644e5180033f2d646dcf1` |
| `stage2/tuning_comparison_2026-11-06/tuning_predictions.npz` | `3622fc7da8bfc5b13f90c406f574cdac24ae100d7d9245d212ce005aacc34fe1` |

## 5. Script, leakage, and threshold review

- Stage 2 updates use only `train_idx`; the selection loader uses only the disjoint `val_idx` created from the training manifest. The recorded split contains 163,476 update images and 8,557 selection images across 2,904 selection patients. The script asserts patient disjointness.
- The full-cohort weighted wrapper delegates to `train_weighted_candidate.py`, which intentionally loads the shared tuning manifest for epoch selection. Its metrics say checkpoint selection was by highest tuning Pneumonia AP. This is documented reuse, not accidental held-out access.
- The comparison runner intentionally evaluates the three fixed checkpoints on the shared tuning manifest and derives target-sensitivity cutoffs from that same cohort. Its rule—highest empirical cutoff meeting the target—correctly minimizes false positives among empirical cutoffs for that cohort, but is adaptive to the cohort and cannot yield unbiased operating-point performance.
- The fixed threshold-0.5 comparison does not adapt the cutoff. The target-80/85/90 thresholds in the comparison report are exploratory tuning-derived cutoffs; they were not applied to the API or used to score held-out data.
- Earlier candidate epoch selection, the previous weighted candidate selection, and the current multi-model comparison repeatedly reuse the same tuning patients. The current results have no selection-adjusted uncertainty interval. Image-level metrics also include multiple images per patient and should not be interpreted as independent-patient uncertainty.

An initial audit string check for the Stage 2 selection loader returned false because its pattern omitted the source's whitespace (`Subset(full, val_idx)`). Direct inspection of the cited source lines confirmed the loader is built from the training dataset and patient-disjoint training split. This was a check-harness false negative, not evidence of data leakage.

The comparison runner completed all three inference passes and wrote its artifacts, then raised a `NameError` in its final console-summary formatting. The stored outputs passed the consistency checks above; the summary formatting was corrected. No checkpoint or application state was involved in that error.

## 6. Repeated-tuning limitations and recommendation

The shared tuning cohort has been used to select epochs for multiple weighted runs, select an earlier research threshold, and compare the Stage 2 candidate. The current Stage 2 candidate has not been evaluated on the held-out cohort, but the cohort itself has already been viewed for prior candidates. Any new result on it would be a repeated look after adaptive development, not a one-time independent test. Thresholds chosen from the current tuning PR curves would add further adaptation if used for held-out evaluation.

**Recommendation: do not describe another evaluation on this existing cohort as a one-time held-out evaluation.** For a confirmatory estimate, obtain a new, patient-disjoint cohort that has not been used in model or threshold development, lock the candidate and operating threshold before access, and evaluate it once. If the existing cohort is used again by explicit decision, label the result exploratory/repeated and do not claim independent validation.

## 7. Files and source hashes

| File | SHA-256 |
|---|---|
| `src/api/app.py` | `113ab3a35ee55bb3190749b8587b76a1f5f91fbda9563d56a0de1ffeabd15306` |
| `src/models/classical/report.py` | `48a0b1fac14ab47839562f352f32b9c580aa4b09d542c64a3b6bada414e03961` |
| `experiments/pneumonia_recall/train_weighted_candidate.py` | `6346da9a04878338e8e740d1302ccbd7297bd76a5aa5c0e7081129e8007ad6ad` |
| `experiments/pneumonia_recall/train_full_cohort.py` | `1d0f09d8290c70cf56990c5620a40099da75c3d3ce3593c096edffe9c4407bab` |
| `experiments/pneumonia_recall/evaluate_locked_candidate.py` | `0297db044818fb444708b53599499aeadf90edf8775b1e77600dc2b30496c959` |
| `experiments/pneumonia_recall/experiment_report.md` | `6ac617043c1fc92741cc0e06e29a1ae7a6cdf82cc0bb75265572472af9fd3ff0` |
| `experiments/pneumonia_recall/candidate_metrics.json` | `02bdcb3e81f385e62aeb99bf162022e29754a600cfa279e1da5c76246ea8d894` |
| `experiments/pneumonia_recall/full_cohort/full_cohort_metrics.json` | `73d77ff8c4c196b095861de079e418be68920b4ca0dc84dbf911ca8eea47ebda` |
| `experiments/pneumonia_recall/stage2/train_stage2.py` | `3140778ee78206b051677abb5b32f2351698dd1ed257516cb1cd9fd98b7a893c` |
| `experiments/pneumonia_recall/stage2/recovery_2026-11-06/stage2_metrics_after_epoch_02.json` | `a200dbc4568340c1d89bbaaeb933554b8b181403823932bc38cfcc9dba530bc2` |
| `experiments/pneumonia_recall/stage2/tuning_comparison_2026-11-06/run_tuning_comparison.py` | `1e0c54dbd2472fe22be5ed1d2563bd18d547bb7fddccadbb2f47d75011f55d0b` |
| `experiments/pneumonia_recall/stage2/tuning_comparison_2026-11-06/render_pr_curve.py` | `3326f00c8ff22e76a60b62279cce56b5cc0e6153fa62e163b76c61436fcedbcc` |

## Final audit state

- Held-out data/labels/predictions/metrics were **not opened or evaluated by this audit**.
- The repository documents a prior held-out evaluation for earlier candidates; therefore the existing held-out cohort is **not pristine** for Stage 2.
- No checkpoint, application file, threshold, configuration, or dataset was modified. No candidate was promoted.
- Stop point: await approval. No held-out evaluation was performed.
