# Stage 2 Shared Tuning Cohort Comparison

## Scope and reuse disclosure

- Tuning manifest: `data\splits\val_manifest.csv` (18,994 images, 6,453 patients).
- Patient overlap with the original training manifest: **0**.
- All three checkpoints were evaluated against the same manifest rows, labels, masks, and deterministic preprocessing.
- **This shared tuning cohort has been used in earlier model comparisons.** Earlier weighted-candidate comparisons used this manifest for epoch selection by Pneumonia AP and for research-threshold selection; the full-cohort weighted candidate was also selected using it. These new results are therefore not an independent validation estimate and may be optimistic.
- The held-out cohort was not loaded. No checkpoint, threshold, API default, or active application model was changed.
- Thresholds derived below are descriptive tuning-cohort analyses only; none is a promoted or locked operating point.

## Pneumonia ranking and fixed 0.5 operating point

| Checkpoint | AUROC | Average precision | Sensitivity | Specificity | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Original full-GPU baseline | 0.78689 | 0.11862 | 3.82% | 99.83% | 28 | 378 |
| Previous epoch-2 weighted candidate | 0.79897 | 0.13723 | 25.95% | 97.30% | 457 | 291 |
| Stage 2 epoch-2 candidate | 0.79291 | 0.13581 | 28.24% | 96.89% | 526 | 282 |

## Pneumonia sensitivity / false-positive trade-off

### Fixed comparison cutoffs

| Checkpoint | Threshold | Sensitivity | FPR | Precision | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Original full-GPU baseline | 0.005 | 94.91% | 74.29% | 2.88% | 12581 | 20 |
| Original full-GPU baseline | 0.010 | 87.02% | 51.73% | 3.76% | 8760 | 51 |
| Original full-GPU baseline | 0.015 | 79.64% | 37.64% | 4.68% | 6375 | 80 |
| Original full-GPU baseline | 0.020 | 71.25% | 28.72% | 5.44% | 4863 | 113 |
| Original full-GPU baseline | 0.030 | 60.56% | 18.57% | 7.04% | 3145 | 155 |
| Original full-GPU baseline | 0.050 | 46.82% | 9.98% | 9.82% | 1690 | 209 |
| Original full-GPU baseline | 0.075 | 34.61% | 6.15% | 11.55% | 1041 | 257 |
| Original full-GPU baseline | 0.100 | 27.23% | 4.23% | 13.00% | 716 | 286 |
| Original full-GPU baseline | 0.150 | 19.85% | 2.29% | 16.74% | 388 | 315 |
| Original full-GPU baseline | 0.200 | 16.03% | 1.43% | 20.66% | 242 | 330 |
| Original full-GPU baseline | 0.300 | 10.18% | 0.61% | 27.97% | 103 | 353 |
| Original full-GPU baseline | 0.500 | 3.82% | 0.17% | 34.88% | 28 | 378 |
| Previous epoch-2 weighted candidate | 0.005 | 96.69% | 79.53% | 2.74% | 13469 | 13 |
| Previous epoch-2 weighted candidate | 0.010 | 93.64% | 67.19% | 3.13% | 11379 | 25 |
| Previous epoch-2 weighted candidate | 0.015 | 91.09% | 58.59% | 3.48% | 9923 | 35 |
| Previous epoch-2 weighted candidate | 0.020 | 87.02% | 52.18% | 3.73% | 8836 | 51 |
| Previous epoch-2 weighted candidate | 0.030 | 82.70% | 43.02% | 4.27% | 7286 | 68 |
| Previous epoch-2 weighted candidate | 0.050 | 76.34% | 31.75% | 5.28% | 5377 | 93 |
| Previous epoch-2 weighted candidate | 0.075 | 68.96% | 23.80% | 6.30% | 4031 | 122 |
| Previous epoch-2 weighted candidate | 0.100 | 63.61% | 18.59% | 7.36% | 3148 | 143 |
| Previous epoch-2 weighted candidate | 0.150 | 55.47% | 13.10% | 8.95% | 2218 | 175 |
| Previous epoch-2 weighted candidate | 0.200 | 48.35% | 9.82% | 10.25% | 1663 | 203 |
| Previous epoch-2 weighted candidate | 0.300 | 39.44% | 6.04% | 13.16% | 1023 | 238 |
| Previous epoch-2 weighted candidate | 0.500 | 25.95% | 2.70% | 18.25% | 457 | 291 |
| Stage 2 epoch-2 candidate | 0.005 | 95.93% | 79.63% | 2.72% | 13486 | 16 |
| Stage 2 epoch-2 candidate | 0.010 | 93.38% | 67.72% | 3.10% | 11468 | 26 |
| Stage 2 epoch-2 candidate | 0.015 | 91.35% | 59.92% | 3.42% | 10147 | 34 |
| Stage 2 epoch-2 candidate | 0.020 | 87.02% | 53.75% | 3.62% | 9103 | 51 |
| Stage 2 epoch-2 candidate | 0.030 | 83.46% | 44.78% | 4.15% | 7583 | 65 |
| Stage 2 epoch-2 candidate | 0.050 | 77.35% | 33.89% | 5.03% | 5740 | 89 |
| Stage 2 epoch-2 candidate | 0.075 | 69.72% | 25.85% | 5.89% | 4378 | 119 |
| Stage 2 epoch-2 candidate | 0.100 | 65.65% | 20.67% | 6.87% | 3500 | 135 |
| Stage 2 epoch-2 candidate | 0.150 | 55.73% | 14.70% | 8.09% | 2489 | 174 |
| Stage 2 epoch-2 candidate | 0.200 | 50.38% | 11.12% | 9.51% | 1884 | 195 |
| Stage 2 epoch-2 candidate | 0.300 | 40.97% | 6.93% | 12.06% | 1174 | 232 |
| Stage 2 epoch-2 candidate | 0.500 | 28.24% | 3.11% | 17.43% | 526 | 282 |

### Empirical cutoffs for target sensitivities

For each target, the report uses the highest observed score cutoff that reaches at least that sensitivity on this tuning cohort.

| Checkpoint | Target sensitivity | Threshold | Achieved sensitivity | FPR | Precision | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original full-GPU baseline | 80% | 0.014843 | 80.15% | 37.97% | 4.67% | 6431 | 78 |
| Original full-GPU baseline | 85% | 0.011596 | 85.24% | 46.40% | 4.09% | 7858 | 58 |
| Original full-GPU baseline | 90% | 0.008749 | 90.08% | 56.41% | 3.57% | 9553 | 39 |
| Previous epoch-2 weighted candidate | 80% | 0.040470 | 80.15% | 36.39% | 4.86% | 6163 | 78 |
| Previous epoch-2 weighted candidate | 85% | 0.023855 | 85.24% | 48.10% | 3.95% | 8145 | 58 |
| Previous epoch-2 weighted candidate | 90% | 0.016681 | 90.08% | 56.11% | 3.59% | 9502 | 39 |
| Stage 2 epoch-2 candidate | 80% | 0.040946 | 80.15% | 38.16% | 4.65% | 6462 | 78 |
| Stage 2 epoch-2 candidate | 85% | 0.026359 | 85.24% | 47.69% | 3.98% | 8076 | 58 |
| Stage 2 epoch-2 candidate | 90% | 0.017313 | 90.08% | 56.76% | 3.55% | 9612 | 39 |

![Pneumonia precision-recall curves](pneumonia_precision_recall.png)

## Other disease metrics

AUROC, average precision, and confusion metrics use the same masked labels. Confusion metrics use the fixed 0.5 threshold.

| Checkpoint | Disease | AUROC | AP | Sensitivity | Specificity | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|
| Original full-GPU baseline | Atelectasis | 0.71363 | 0.36067 | 9.77% | 97.79% | 287 | 2743 |
| Original full-GPU baseline | Pleural Effusion | 0.88981 | 0.84880 | 71.65% | 87.17% | 1344 | 2234 |
| Previous epoch-2 weighted candidate | Atelectasis | 0.71809 | 0.36481 | 31.71% | 88.38% | 1509 | 2076 |
| Previous epoch-2 weighted candidate | Pleural Effusion | 0.89512 | 0.85559 | 80.81% | 81.96% | 1889 | 1512 |
| Stage 2 epoch-2 candidate | Atelectasis | 0.71751 | 0.36363 | 37.76% | 85.10% | 1935 | 1892 |
| Stage 2 epoch-2 candidate | Pleural Effusion | 0.89495 | 0.85529 | 80.79% | 82.10% | 1874 | 1514 |

## Artifacts and checkpoint identity

Raw probabilities, labels, and masks are in `tuning_predictions.npz`; complete metrics and PR curve coordinates are in `comparison_metrics.json`.

| Checkpoint | SHA-256 |
|---|---|
| Original full-GPU baseline (`experiments\full_gpu\best_full_model.pt`) | `4b74019200acc0d0e7a9cdc7d5e005a6fb31ad55a482e947759808fd9726315a` |
| Previous epoch-2 weighted candidate (`experiments\pneumonia_recall\full_cohort\best_weighted_full_cohort.pt`) | `cca1a599e45f4b37f3c9180fe59c666345a121c9fda0ea039063a6b0f4a8db93` |
| Stage 2 epoch-2 candidate (`experiments\pneumonia_recall\stage2\recovery_2026-11-06\best_stage2_candidate_epoch_02.pt`) | `9879121ca33a0f771ccebb799a0ce40ed8363c7eaff78e0909b43be33d8e66d6` |

Tuning manifest SHA-256: `045c7053777ec050e718d812e65da208b9598d535189c771194bac4bfdbf2a72`.

## Run note

All three checkpoint inference passes completed and the metrics, report, and raw prediction artifacts were written. The evaluation process then hit a NameError only in its final console-summary formatting. The stored outputs were parsed and verified afterward; the summary-formatting code has been corrected, and model inference was not rerun.
