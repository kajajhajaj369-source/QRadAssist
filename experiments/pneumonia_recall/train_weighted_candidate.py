"""Fine-tune an isolated pneumonia-recall candidate and report tuning metrics.

This experiment never writes to the API's default checkpoint or the existing
full-GPU checkpoint. It initializes from the existing full-GPU model, trains
on the patient-aware development cohort, selects epochs by pneumonia average
precision on the internal tuning split, and leaves the held-out CheXpert
cohort untouched.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from models.classical.dataset import CheXpertDataset
from models.classical.loss import masked_bce_with_logits
from models.classical.model import DenseNet121MultiLabel
from preprocessing.labels import TARGET_LABELS, encode_labels
from preprocessing.transforms import DeterministicPreprocessor

TRAIN_MANIFEST = ROOT / "data" / "splits" / "dev_cohort_manifest.csv"
TUNING_MANIFEST = ROOT / "data" / "splits" / "val_manifest.csv"
INITIAL_CHECKPOINT = ROOT / "experiments" / "full_gpu" / "best_full_model.pt"
OUTPUT_DIR = Path(__file__).resolve().parent
BEST_CHECKPOINT = OUTPUT_DIR / "best_weighted_candidate.pt"
METRICS_PATH = OUTPUT_DIR / "candidate_metrics.json"

SEED = 42
EPOCHS = 3
BATCH_SIZE = 8
TUNING_BATCH_SIZE = 32
LEARNING_RATE = 1e-5
MAX_POS_WEIGHT = 10.0
TARGET_VALIDATION_SENSITIVITY = 0.90  # research operating point, not a clinical recommendation


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def class_pos_weights(dataset: CheXpertDataset) -> torch.Tensor:
    positives = np.zeros(len(TARGET_LABELS), dtype=np.int64)
    negatives = np.zeros(len(TARGET_LABELS), dtype=np.int64)
    for sample in dataset.samples:
        targets, masks = encode_labels(sample.raw_labels, policy=dataset.policy)
        for i, label in enumerate(TARGET_LABELS):
            if masks[label] == 0:
                continue
            if targets[label] == 1:
                positives[i] += 1
            else:
                negatives[i] += 1
    ratios = np.divide(negatives, np.maximum(positives, 1))
    return torch.tensor(np.minimum(np.sqrt(ratios), MAX_POS_WEIGHT), dtype=torch.float32)


def evaluate(model: DenseNet121MultiLabel, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    logits_all, targets_all, masks_all = [], [], []
    with torch.inference_mode():
        for batch in loader:
            logits_all.append(model(batch["image"].to(device)).cpu())
            targets_all.append(batch["target"].cpu())
            masks_all.append(batch["mask"].cpu())

    logits = torch.cat(logits_all)
    targets = torch.cat(targets_all).numpy()
    masks = torch.cat(masks_all).numpy().astype(bool)
    probabilities = torch.sigmoid(logits).numpy()
    metrics: dict = {"labels": {}, "thresholds": {}}
    for i, label in enumerate(TARGET_LABELS):
        valid = masks[:, i]
        y = targets[valid, i].astype(int)
        p = probabilities[valid, i]
        if np.unique(y).size == 2:
            auc = float(roc_auc_score(y, p))
        else:
            auc = None
        ap = float(average_precision_score(y, p)) if y.sum() else None
        metrics["labels"][label] = {
            "samples": int(len(y)),
            "positive": int(y.sum()),
            "negative": int((y == 0).sum()),
            "auroc": auc,
            "average_precision": ap,
        }
        if label == "Pneumonia":
            threshold_rows = []
            for threshold in (0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5):
                pred = p >= threshold
                tp = int(np.sum(pred & (y == 1)))
                fp = int(np.sum(pred & (y == 0)))
                fn = int(np.sum((~pred) & (y == 1)))
                tn = int(np.sum((~pred) & (y == 0)))
                threshold_rows.append({
                    "threshold": threshold,
                    "tp": tp,
                    "fp": fp,
                    "tn": tn,
                    "fn": fn,
                    "sensitivity": tp / (tp + fn) if tp + fn else None,
                    "specificity": tn / (tn + fp) if tn + fp else None,
                    "precision": tp / (tp + fp) if tp + fp else 0.0,
                })
            metrics["thresholds"][label] = threshold_rows
            eligible = [row for row in threshold_rows if row["sensitivity"] is not None and row["sensitivity"] >= TARGET_VALIDATION_SENSITIVITY]
            metrics["research_threshold_at_target_sensitivity"] = max(eligible, key=lambda row: row["threshold"]) if eligible else None
    return metrics


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not TRAIN_MANIFEST.is_file() or not TUNING_MANIFEST.is_file() or not INITIAL_CHECKPOINT.is_file():
        raise FileNotFoundError("Training/tuning manifests or initial checkpoint are missing.")

    preprocessor = DeterministicPreprocessor()
    train_data = CheXpertDataset(TRAIN_MANIFEST, preprocessor)
    tuning_data = CheXpertDataset(TUNING_MANIFEST, preprocessor)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    tuning_loader = DataLoader(tuning_data, batch_size=TUNING_BATCH_SIZE, shuffle=False, num_workers=0)
    pos_weight = class_pos_weights(train_data).to(device)

    model = DenseNet121MultiLabel(pretrained=False).to(device)
    initial_state = torch.load(INITIAL_CHECKPOINT, map_location=device, weights_only=True)
    if isinstance(initial_state, dict) and "model_state_dict" in initial_state:
        initial_state = initial_state["model_state_dict"]
    model.load_state_dict(initial_state)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    baseline = evaluate(model, tuning_loader, device)
    best_ap = baseline["labels"]["Pneumonia"]["average_precision"]
    history = [{"epoch": 0, "checkpoint": str(INITIAL_CHECKPOINT.relative_to(ROOT)), "metrics": baseline}]
    run_meta = {
        "experiment": "sqrt-capped-positive-weight-finetune",
        "train_manifest": str(TRAIN_MANIFEST.relative_to(ROOT)),
        "tuning_manifest": str(TUNING_MANIFEST.relative_to(ROOT)),
        "initial_checkpoint": str(INITIAL_CHECKPOINT.relative_to(ROOT)),
        "initial_checkpoint_sha256": sha256(INITIAL_CHECKPOINT),
        "device": str(device),
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "positive_weights": {label: float(pos_weight[i].cpu()) for i, label in enumerate(TARGET_LABELS)},
        "weighting_rule": "min(sqrt(negative_count / positive_count), 10); uncertain labels masked; blank labels retain current negative policy",
        "checkpoint_selection": "highest internal tuning Pneumonia average precision",
        "target_sensitivity_for_reported_research_threshold": TARGET_VALIDATION_SENSITIVITY,
        "note": "Research experiment only. Threshold is not clinically approved. Held-out test cohort is not used in training or selection.",
        "history": history,
    }

    print(json.dumps({"device": str(device), "train_samples": len(train_data), "tuning_samples": len(tuning_data), "positive_weights": run_meta["positive_weights"], "baseline": baseline["labels"]["Pneumonia"]}, indent=2), flush=True)
    for epoch in range(1, EPOCHS + 1):
        started = time.time()
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            images = batch["image"].to(device)
            targets = batch["target"].to(device)
            masks = batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = masked_bce_with_logits(logits, targets, masks, pos_weight=pos_weight)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach())
            if step % 250 == 0:
                print(f"epoch={epoch}/{EPOCHS} batches={step}/{len(train_loader)} loss={running_loss/step:.4f}", flush=True)

        metrics = evaluate(model, tuning_loader, device)
        pneumonia_ap = metrics["labels"]["Pneumonia"]["average_precision"]
        history.append({"epoch": epoch, "mean_train_loss": running_loss / max(len(train_loader), 1), "elapsed_seconds": round(time.time() - started, 1), "metrics": metrics})
        if pneumonia_ap is not None and (best_ap is None or pneumonia_ap > best_ap):
            best_ap = pneumonia_ap
            tmp = BEST_CHECKPOINT.with_suffix(".tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(BEST_CHECKPOINT)
            run_meta["selected_epoch"] = epoch
            run_meta["candidate_checkpoint_sha256"] = sha256(BEST_CHECKPOINT)
        run_meta["history"] = history
        METRICS_PATH.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
        print(json.dumps({"epoch": epoch, "train_loss": history[-1]["mean_train_loss"], "pneumonia": metrics["labels"]["Pneumonia"], "threshold_at_recall_target": metrics["research_threshold_at_target_sensitivity"], "elapsed_seconds": history[-1]["elapsed_seconds"]}, indent=2), flush=True)

    if not BEST_CHECKPOINT.is_file():
        print("No candidate epoch improved Pneumonia average precision over the initial model; no candidate checkpoint promoted.", flush=True)
    else:
        print(f"Selected isolated candidate: {BEST_CHECKPOINT} (epoch {run_meta.get('selected_epoch')}, tuning AP {best_ap})", flush=True)


if __name__ == "__main__":
    main()
