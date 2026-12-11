"""One-time held-out evaluation of the candidate locked on internal tuning data."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from models.classical.model import DenseNet121MultiLabel
from preprocessing.labels import TARGET_LABELS, encode_labels
from preprocessing.manifest import DEFAULT_IMAGE_ROOT, parse_row_to_sample
from preprocessing.transforms import DeterministicPreprocessor

TEST_CSV = DEFAULT_IMAGE_ROOT / "valid.csv"
BASELINE_CHECKPOINT = ROOT / "experiments" / "full_gpu" / "best_full_model.pt"
CANDIDATE_CHECKPOINT = Path(__file__).resolve().parent / "best_weighted_candidate.pt"
TUNING_METRICS = Path(__file__).resolve().parent / "candidate_metrics.json"
OUTPUT = Path(__file__).resolve().parent / "locked_test_metrics.json"
LOCKED_THRESHOLD = 0.03  # chosen on tuning data for >= 90% sensitivity; no test-set threshold selection
BOOTSTRAPS = 2000


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class TestImages(Dataset):
    def __init__(self, rows: list[dict[str, str]]) -> None:
        self.samples = [parse_row_to_sample(row, image_root=DEFAULT_IMAGE_ROOT, check_file_exists=True) for row in rows]
        self.preprocess = DeterministicPreprocessor()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        sample = self.samples[index]
        arr = self.preprocess(sample.image_path)
        targets, masks = encode_labels(sample.raw_labels)
        return {
            "image": torch.from_numpy(arr).float(),
            "target": torch.tensor([targets[label] for label in TARGET_LABELS], dtype=torch.float32),
            "mask": torch.tensor([masks[label] for label in TARGET_LABELS], dtype=torch.float32),
            "patient_id": sample.patient_id,
        }


def inference(checkpoint: Path, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    model = DenseNet121MultiLabel(pretrained=False).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    probs, targets, masks, patient_ids = [], [], [], []
    with torch.inference_mode():
        for batch in loader:
            probs.append(torch.sigmoid(model(batch["image"].to(device))).cpu().numpy())
            targets.append(batch["target"].numpy())
            masks.append(batch["mask"].numpy())
            patient_ids.extend(batch["patient_id"])
    return np.concatenate(probs), np.concatenate(targets), np.concatenate(masks).astype(bool), patient_ids


def confusion_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = p >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum((~pred) & (y == 1)))
    tn = int(np.sum((~pred) & (y == 0)))
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
    }


def main() -> None:
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with TEST_CSV.open(encoding="utf-8", newline="") as handle:
        all_rows = list(csv.DictReader(handle))
    frontal_rows = [row for row in all_rows if row.get("Frontal/Lateral", "").strip() == "Frontal"]
    dataset = TestImages(frontal_rows)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    base_p, y, mask, patient_ids = inference(BASELINE_CHECKPOINT, loader, device)
    cand_p, y2, mask2, patients2 = inference(CANDIDATE_CHECKPOINT, loader, device)
    if not np.array_equal(y, y2) or not np.array_equal(mask, mask2) or patient_ids != patients2:
        raise RuntimeError("Reference labels differ across checkpoint inference passes.")

    index = TARGET_LABELS.index("Pneumonia")
    valid = mask[:, index]
    labels = y[valid, index].astype(int)
    base = base_p[valid, index]
    candidate = cand_p[valid, index]
    groups = np.asarray(patient_ids)[valid]
    patient_to_rows: dict[str, np.ndarray] = {
        patient: np.flatnonzero(groups == patient) for patient in np.unique(groups)
    }

    def summary(scores: np.ndarray, threshold: float) -> dict:
        result = {
            "samples": int(len(labels)),
            "positive": int(labels.sum()),
            "negative": int((labels == 0).sum()),
            "auroc": float(roc_auc_score(labels, scores)),
            "average_precision": float(average_precision_score(labels, scores)),
            "brier_score": float(brier_score_loss(labels, scores)),
            "threshold_metrics": confusion_metrics(labels, scores, threshold),
        }
        return result

    # Patient-clustered percentile bootstrap for sensitivity at the candidate's locked cutoff.
    rng = np.random.default_rng(42)
    patient_names = list(patient_to_rows)
    sens_values = []
    for _ in range(BOOTSTRAPS):
        sampled = rng.choice(patient_names, size=len(patient_names), replace=True)
        row_indices = np.concatenate([patient_to_rows[name] for name in sampled])
        boot_y = labels[row_indices]
        if np.any(boot_y == 1):
            sens_values.append(confusion_metrics(boot_y, candidate[row_indices], LOCKED_THRESHOLD)["sensitivity"])
    ci = [float(np.percentile(sens_values, 2.5)), float(np.percentile(sens_values, 97.5))] if sens_values else None

    tuning = json.loads(TUNING_METRICS.read_text(encoding="utf-8"))
    payload = {
        "device": str(device),
        "test_source": str(TEST_CSV.relative_to(ROOT)),
        "cohort": "frontal views from CheXpert official validation cohort; internal held-out cohort, not external-site testing",
        "patients": int(len(set(patient_ids))),
        "candidate_threshold": LOCKED_THRESHOLD,
        "candidate_threshold_source": "preselected on internal tuning data to meet at least 90% sensitivity; not changed using this cohort",
        "baseline_checkpoint_sha256": digest(BASELINE_CHECKPOINT),
        "candidate_checkpoint_sha256": digest(CANDIDATE_CHECKPOINT),
        "tuning_selected_epoch": tuning.get("selected_epoch"),
        "pneumonia": {
            "baseline_at_0_5": summary(base, 0.5),
            "baseline_at_candidate_threshold": summary(base, LOCKED_THRESHOLD),
            "candidate_at_locked_threshold": summary(candidate, LOCKED_THRESHOLD),
            "candidate_sensitivity_patient_cluster_bootstrap_95ci": ci,
            "bootstrap_resamples": BOOTSTRAPS,
            "bootstrap_seed": 42,
        },
        "note": "This evaluation does not establish clinical validity. The cohort is small and from the same CheXpert source; no independent external-site test was available.",
    }
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
