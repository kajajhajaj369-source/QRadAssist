"""Read-only comparison of the three fixed checkpoints on the shared tuning cohort."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from models.classical.dataset import CheXpertDataset
from models.classical.model import DenseNet121MultiLabel
from preprocessing.labels import TARGET_LABELS
from preprocessing.transforms import DeterministicPreprocessor

OUT = Path(__file__).resolve().parent
TRAIN_MANIFEST = ROOT / "data/splits/train_manifest.csv"
TUNING_MANIFEST = ROOT / "data/splits/val_manifest.csv"
CHECKPOINTS = {
    "Original full-GPU baseline": ROOT / "experiments/full_gpu/best_full_model.pt",
    "Previous epoch-2 weighted candidate": ROOT / "experiments/pneumonia_recall/full_cohort/best_weighted_full_cohort.pt",
    "Stage 2 epoch-2 candidate": ROOT / "experiments/pneumonia_recall/stage2/recovery_2026-11-06/best_stage2_candidate_epoch_02.pt",
}
FIXED_THRESHOLD = 0.5
GRID_THRESHOLDS = (0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5)
TARGET_SENSITIVITIES = (0.80, 0.85, 0.90)
OUTPUT_NAMES = (
    "comparison_metrics.json", "comparison_report.md", "pneumonia_precision_recall.png",
    "tuning_predictions.npz",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_weights(path: Path, device: torch.device) -> dict:
    state = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    return state


def confusion(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = p >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum((~pred) & (y == 1)))
    tn = int(np.sum((~pred) & (y == 0)))
    return {
        "threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
    }


def target_sensitivity_rows(y: np.ndarray, p: np.ndarray) -> list[dict]:
    rows = []
    # Highest score threshold satisfying the requested sensitivity minimizes FP
    # among all empirical cutoffs on this cohort. These are research summaries,
    # not proposed application threshold changes.
    for target in TARGET_SENSITIVITIES:
        selected = None
        for threshold in np.sort(np.unique(p))[::-1]:
            row = confusion(y, p, float(threshold))
            if row["sensitivity"] >= target:
                selected = row
                break
        if selected is None:
            selected = confusion(y, p, float(np.nextafter(np.min(p), -np.inf)))
        selected["target_sensitivity"] = target
        rows.append(selected)
    return rows


def markdown_report(payload: dict) -> str:
    lines = [
        "# Stage 2 Shared Tuning Cohort Comparison",
        "",
        "## Scope and reuse disclosure",
        "",
        f"- Tuning manifest: `{payload['tuning_manifest']}` ({payload['cohort']['images']:,} images, {payload['cohort']['patients']:,} patients).",
        f"- Patient overlap with the original training manifest: **{payload['cohort']['patient_overlap_with_training']}**.",
        "- All three checkpoints were evaluated against the same manifest rows, labels, masks, and deterministic preprocessing.",
        "- **This shared tuning cohort has been used in earlier model comparisons.** Earlier weighted-candidate comparisons used this manifest for epoch selection by Pneumonia AP and for research-threshold selection; the full-cohort weighted candidate was also selected using it. These new results are therefore not an independent validation estimate and may be optimistic.",
        "- The held-out cohort was not loaded. No checkpoint, threshold, API default, or active application model was changed.",
        "- Thresholds derived below are descriptive tuning-cohort analyses only; none is a promoted or locked operating point.",
        "",
        "## Pneumonia ranking and fixed 0.5 operating point",
        "",
        "| Checkpoint | AUROC | Average precision | Sensitivity | Specificity | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in payload["models"].items():
        m = result["labels"]["Pneumonia"]
        c = m["at_threshold_0_5"]
        lines.append(
            f"| {name} | {m['auroc']:.5f} | {m['average_precision']:.5f} | "
            f"{c['sensitivity']:.2%} | {c['specificity']:.2%} | {c['fp']} | {c['fn']} |"
        )
    lines += ["", "## Pneumonia sensitivity / false-positive trade-off", "", "### Fixed comparison cutoffs", "",
              "| Checkpoint | Threshold | Sensitivity | FPR | Precision | FP | FN |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, result in payload["models"].items():
        for row in result["labels"]["Pneumonia"]["threshold_grid"]:
            lines.append(
                f"| {name} | {row['threshold']:.3f} | {row['sensitivity']:.2%} | "
                f"{row['false_positive_rate']:.2%} | {row['precision']:.2%} | {row['fp']} | {row['fn']} |"
            )
    lines += ["", "### Empirical cutoffs for target sensitivities", "",
              "For each target, the report uses the highest observed score cutoff that reaches at least that sensitivity on this tuning cohort.", "",
              "| Checkpoint | Target sensitivity | Threshold | Achieved sensitivity | FPR | Precision | FP | FN |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, result in payload["models"].items():
        for row in result["labels"]["Pneumonia"]["target_sensitivity_cutoffs"]:
            lines.append(
                f"| {name} | {row['target_sensitivity']:.0%} | {row['threshold']:.6f} | "
                f"{row['sensitivity']:.2%} | {row['false_positive_rate']:.2%} | {row['precision']:.2%} | {row['fp']} | {row['fn']} |"
            )
    lines += ["", "![Pneumonia precision-recall curves](pneumonia_precision_recall.png)", "",
              "## Other disease metrics", "",
              "AUROC, average precision, and confusion metrics use the same masked labels. Confusion metrics use the fixed 0.5 threshold.", "",
              "| Checkpoint | Disease | AUROC | AP | Sensitivity | Specificity | FP | FN |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, result in payload["models"].items():
        for label, m in result["labels"].items():
            if label == "Pneumonia":
                continue
            c = m["at_threshold_0_5"]
            lines.append(
                f"| {name} | {label} | {m['auroc']:.5f} | {m['average_precision']:.5f} | "
                f"{c['sensitivity']:.2%} | {c['specificity']:.2%} | {c['fp']} | {c['fn']} |"
            )
    lines += ["", "## Artifacts and checkpoint identity", "",
              "Raw probabilities, labels, and masks are in `tuning_predictions.npz`; complete metrics and PR curve coordinates are in `comparison_metrics.json`.", "",
              "| Checkpoint | SHA-256 |", "|---|---|"]
    for name, result in payload["models"].items():
        lines.append(f"| {name} (`{result['checkpoint']}`) | `{result['sha256']}` |")
    lines += ["", f"Tuning manifest SHA-256: `{payload['cohort']['tuning_manifest_sha256']}`.", ""]
    return "\n".join(lines)


def main() -> None:
    existing = [name for name in OUTPUT_NAMES if (OUT / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite comparison artifacts: {existing}")
    missing = [str(path) for path in [TRAIN_MANIFEST, TUNING_MANIFEST, *CHECKPOINTS.values()] if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required tuning input(s) missing: {missing}")

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preprocess = DeterministicPreprocessor()
    train_data = CheXpertDataset(TRAIN_MANIFEST, preprocess)
    tuning_data = CheXpertDataset(TUNING_MANIFEST, preprocess)
    train_patients = {sample.patient_id for sample in train_data.samples}
    tuning_patients = {sample.patient_id for sample in tuning_data.samples}
    overlap = train_patients & tuning_patients
    if overlap:
        raise RuntimeError(f"Tuning cohort is not patient-separated from training: {len(overlap)} overlapping patients")
    loader = DataLoader(tuning_data, batch_size=32, shuffle=False, num_workers=0)
    model_results: dict[str, dict] = {}
    all_probabilities = []
    reference_targets = reference_masks = None
    for name, checkpoint in CHECKPOINTS.items():
        print(f"Scoring {name} on {len(tuning_data.samples)} shared tuning images", flush=True)
        model = DenseNet121MultiLabel(pretrained=False).to(device)
        model.load_state_dict(load_weights(checkpoint, device))
        model.eval()
        probabilities, target_batches, mask_batches = [], [], []
        with torch.inference_mode():
            for batch in loader:
                logits = model(batch["image"].to(device))
                probabilities.append(torch.sigmoid(logits).cpu().numpy())
                target_batches.append(batch["target"].numpy())
                mask_batches.append(batch["mask"].numpy().astype(bool))
        probs = np.concatenate(probabilities)
        targets = np.concatenate(target_batches)
        masks = np.concatenate(mask_batches)
        if reference_targets is None:
            reference_targets, reference_masks = targets.copy(), masks.copy()
        elif not np.array_equal(targets, reference_targets) or not np.array_equal(masks, reference_masks):
            raise RuntimeError("Tuning labels/masks changed between checkpoint inference passes")
        all_probabilities.append(probs)

        label_results: dict[str, dict] = {}
        for j, label in enumerate(TARGET_LABELS):
            valid = masks[:, j]
            y = targets[valid, j].astype(int)
            p = probs[valid, j]
            precision, recall, pr_thresholds = precision_recall_curve(y, p)
            label_results[label] = {
                "labeled_samples": int(len(y)),
                "positives": int(y.sum()),
                "negatives": int((y == 0).sum()),
                "auroc": float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None,
                "average_precision": float(average_precision_score(y, p)) if y.sum() else None,
                "at_threshold_0_5": confusion(y, p, FIXED_THRESHOLD),
            }
            if label == "Pneumonia":
                label_results[label]["threshold_grid"] = [confusion(y, p, t) for t in GRID_THRESHOLDS]
                label_results[label]["target_sensitivity_cutoffs"] = target_sensitivity_rows(y, p)
                label_results[label]["precision_recall_curve"] = {
                    "precision": precision.astype(float).tolist(),
                    "recall": recall.astype(float).tolist(),
                    "thresholds": pr_thresholds.astype(float).tolist(),
                }
        model_results[name] = {
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "sha256": digest(checkpoint),
            "labels": label_results,
        }
        del model

    model_names = list(CHECKPOINTS)
    predictions_path = OUT / "tuning_predictions.npz"
    with predictions_path.open("xb") as stream:
        np.savez_compressed(
            stream,
            model_names=np.asarray(model_names),
            target_labels=np.asarray(TARGET_LABELS),
            probabilities=np.stack(all_probabilities),
            targets=reference_targets,
            masks=reference_masks,
        )

    payload = {
        "evaluation": "shared tuning cohort comparison; inference only",
        "device": str(device),
        "batch_size": 32,
        "threshold_for_fixed_metrics": FIXED_THRESHOLD,
        "threshold_rule_for_target_sensitivity": "highest empirical probability cutoff with sensitivity >= target on this tuning cohort",
        "tuning_manifest": str(TUNING_MANIFEST.relative_to(ROOT)),
        "training_manifest": str(TRAIN_MANIFEST.relative_to(ROOT)),
        "cohort": {
            "images": len(tuning_data.samples),
            "patients": len(tuning_patients),
            "training_images": len(train_data.samples),
            "training_patients": len(train_patients),
            "patient_overlap_with_training": len(overlap),
            "tuning_manifest_sha256": digest(TUNING_MANIFEST),
            "training_manifest_sha256": digest(TRAIN_MANIFEST),
            "labels": list(TARGET_LABELS),
        },
        "prior_tuning_reuse_disclosure": (
            "This exact val_manifest.csv cohort was used in earlier comparisons: the initial weighted candidate's epoch selection and 90%-sensitivity research-threshold selection, and the full-cohort weighted candidate's epoch selection. "
            "These three-checkpoint results are not independent validation and may be optimistic."
        ),
        "held_out_cohort_loaded": False,
        "thresholds_or_application_model_changed": False,
        "models": model_results,
        "raw_predictions_file": predictions_path.name,
    }
    metrics_path = OUT / "comparison_metrics.json"
    with metrics_path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
    report_path = OUT / "comparison_report.md"
    with report_path.open("x", encoding="utf-8") as stream:
        stream.write(markdown_report(payload))
    summary = {
        name: {
            "auroc": result["labels"]["Pneumonia"]["auroc"],
            "average_precision": result["labels"]["Pneumonia"]["average_precision"],
            "threshold_0_5": result["labels"]["Pneumonia"]["at_threshold_0_5"],
        }
        for name, result in model_results.items()
    }
    print(json.dumps({"cohort": payload["cohort"], "models": summary, "outputs": [str(metrics_path), str(report_path), str(predictions_path)]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
