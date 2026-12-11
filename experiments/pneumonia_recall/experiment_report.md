# Pneumonia Recall Fine-Tuning Experiment

## Decision

The weighted candidate is **not promoted**. It slightly increased Pneumonia
average precision on the internal tuning cohort, but it underperformed the
baseline on the locked CheXpert held-out cohort and produced many false
positives at its tuning-selected threshold. The API continues to use the
existing `experiments/full_gpu/best_full_model.pt` only when explicitly
configured; its default checkpoint is unchanged.

## Protocol

- Initialization: `experiments/full_gpu/best_full_model.pt`.
- Training: `data/splits/dev_cohort_manifest.csv` (15,000 patient-aware
  development images), 3 epochs, batch size 8, Adam at `1e-5`.
- Loss: masked binary cross-entropy with per-class positive weights computed
  only from the development cohort using `min(sqrt(negative/positive), 10)`.
  Uncertain entries remain masked; blank-label handling follows the existing
  project policy.
- Epoch selection: highest Pneumonia average precision on
  `data/splits/val_manifest.csv` (internal tuning cohort).
- Selected research threshold: `0.03`, the highest tested threshold meeting
  at least 90% sensitivity on that tuning cohort. It was fixed before the
  held-out evaluation and is not a clinically approved operating point.
- Held-out evaluation: once, on the 202 frontal CheXpert images from 200
  patients. This is an internal held-out cohort from the same dataset source,
  not external-site testing.

## Results

| Measure | Original model | Weighted candidate |
| --- | ---: | ---: |
| Internal tuning Pneumonia AUROC | 0.7869 | 0.7809 |
| Internal tuning Pneumonia average precision | 0.1186 | 0.1263 |
| Held-out AUROC | 0.8183 | 0.6566 |
| Held-out average precision | 0.1588 | 0.1086 |
| Held-out Brier score (lower is better) | 0.0375 | 0.0520 |
| Held-out sensitivity at locked candidate threshold 0.03 | 37.5% (3/8) | 75.0% (6/8) |
| Held-out specificity at locked candidate threshold 0.03 | 86.1% | 38.1% |
| Held-out false positives at locked candidate threshold 0.03 | 27 | 120 |

The older API default checkpoint (`src/models/classical/best_model.pt`) was
also scored on the internal tuning cohort before changing the app default:
Pneumonia AUROC 0.5365 and average precision 0.0250, compared with 0.7869 and
0.1186 for the full-GPU checkpoint. On the held-out cohort the older checkpoint
had AUROC 0.5496 and average precision 0.0813; at 0.5 it detected 0/8, and at
0.03 it flagged all 202 images. The full-GPU checkpoint is therefore the app's
default because of its better tuning-cohort ranking and existing held-out
results, but its 0.5-threshold pneumonia sensitivity remains 0/8.

At the original 0.5 threshold, the original model detected 0/8 pneumonia
cases. The candidate's sensitivity at threshold 0.03 was 6/8; its patient
cluster bootstrap 95% interval was 0.40–1.00, reflecting the small number of
positive patients. The candidate's held-out performance is worse by AUROC,
average precision, and Brier score despite higher sensitivity at the locked
threshold. The tradeoff does not support replacing the original model.

## Artifacts

- Training script: `train_weighted_candidate.py`
- Tuning metrics and selected checkpoint hash:
  `candidate_metrics.json`
- Locked held-out metrics and patient-cluster bootstrap interval:
  `locked_test_metrics.json`
- Candidate weights: `best_weighted_candidate.pt`

The single held-out cohort is small and shares the CheXpert source. No
independent external-site dataset or prospective clinical evaluation was
available. This experiment does not establish clinical validity.
