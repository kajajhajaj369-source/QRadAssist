"""Resume the Stage 2 fine-tune from an explicitly selected full-state checkpoint.

Gradient updates use only the original training partition. A deterministic,
patient-disjoint subset of that partition is reserved for epoch selection.
Reserved tuning and held-out cohorts are not loaded by this script.

Every checkpoint is written as a uniquely named version in the requested
recovery directory. A failed save leaves the last published version untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from models.classical.dataset import CheXpertDataset
from models.classical.loss import masked_bce_with_logits
from models.classical.model import DenseNet121MultiLabel
from preprocessing.labels import TARGET_LABELS, encode_labels
from preprocessing.transforms import DeterministicPreprocessor
from pneumonia_recall.train_weighted_candidate import evaluate, sha256

OUT = Path(__file__).resolve().parent
TRAIN_CSV = ROOT / "data/splits/train_manifest.csv"
INIT = ROOT / "experiments/pneumonia_recall/full_cohort/best_weighted_full_cohort.pt"
TUNING_CSV = ROOT / "data/splits/val_manifest.csv"  # Recorded as reserved; never loaded here.
SEED, EPOCHS, BATCH, LR, CHECKPOINT_EVERY = 42, 2, 8, 2e-6, 250
RENAME_RETRY_DELAYS = (0.25, 0.5, 1.0, 2.0, 4.0)
REQUIRED_STATE_KEYS = {
    "init_hash", "model", "optimizer", "scheduler", "epoch", "next_batch",
    "permutation", "best_ap", "history", "rng",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume-checkpoint", required=True, type=Path,
        help="Full Stage 2 state checkpoint to restore (model, optimizer, scheduler, cursor and RNG).",
    )
    parser.add_argument(
        "--recovery-dir", required=True, type=Path,
        help="Separate directory for new versioned checkpoints and recovery reports.",
    )
    parser.add_argument(
        "--verify-restore-only", action="store_true",
        help="Restore and validate state/data split, write a report, then exit before training.",
    )
    return parser.parse_args()


def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state: dict) -> None:
    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("Checkpoint contains CUDA RNG state but CUDA is unavailable; exact resume is not possible.")
        if len(state["cuda"]) != torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA RNG state has {len(state['cuda'])} device(s), but this process sees "
                f"{torch.cuda.device_count()}; refusing a non-exact resume."
            )
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def patient_split(samples):
    patients = sorted(
        {sample.patient_id for sample in samples},
        key=lambda patient: hashlib.sha256(("qrassist-stage2-42-" + patient).encode()).hexdigest(),
    )
    val_patients = set(patients[:max(1, round(len(patients) * 0.05))])
    train_idx = [i for i, sample in enumerate(samples) if sample.patient_id not in val_patients]
    val_idx = [i for i, sample in enumerate(samples) if sample.patient_id in val_patients]
    assert not ({samples[i].patient_id for i in train_idx} & {samples[i].patient_id for i in val_idx})
    assert set(train_idx).isdisjoint(val_idx)
    return train_idx, val_idx, val_patients


def nested_equal(left, right) -> bool:
    """Exact equality for the tensor/array/container state stored in checkpoints."""
    if torch.is_tensor(left) or torch.is_tensor(right):
        return (
            torch.is_tensor(left) and torch.is_tensor(right)
            and torch.equal(left.detach().cpu(), right.detach().cpu())
        )
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return isinstance(left, np.ndarray) and isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict) or isinstance(right, dict):
        return (
            isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys()
            and all(nested_equal(left[key], right[key]) for key in left)
        )
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return (
            isinstance(left, (list, tuple)) and isinstance(right, (list, tuple))
            and len(left) == len(right) and all(nested_equal(a, b) for a, b in zip(left, right))
        )
    try:
        result = left == right
        return bool(result) if not isinstance(result, np.ndarray) else bool(result.all())
    except (TypeError, ValueError):
        return False


def versioned_path(directory: Path, stem: str, suffix: str) -> Path:
    """Choose an unused name; existing recovery files are never overwritten."""
    version = 1
    while True:
        label = stem if version == 1 else f"{stem}_v{version:03d}"
        candidate = directory / f"{label}{suffix}"
        if not candidate.exists():
            return candidate
        version += 1


def publish_temp(temp: Path, target: Path) -> Path:
    """Atomically publish to a new versioned name with bounded Windows retries.

    os.rename on Windows refuses to replace an existing target. If publication
    keeps failing, the complete temporary file is deliberately retained and
    the caller stops, leaving every previously published checkpoint untouched.
    """
    for attempt in range(len(RENAME_RETRY_DELAYS) + 1):
        try:
            os.rename(temp, target)
            return target
        except FileExistsError:
            raise
        except PermissionError:
            if attempt >= len(RENAME_RETRY_DELAYS):
                raise
            time.sleep(RENAME_RETRY_DELAYS[attempt])
    raise AssertionError("unreachable")


def save_versioned_torch(payload, directory: Path, stem: str) -> Path:
    target = versioned_path(directory, stem, ".pt")
    temp = directory / f".{target.stem}.{uuid.uuid4().hex}.tmp"
    # Exclusive creation protects a pre-existing temp file; fsync makes the
    # serialized bytes durable before the atomic rename is attempted.
    with temp.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        return publish_temp(temp, target)
    except Exception as exc:
        raise RuntimeError(
            f"Could not publish checkpoint after bounded retries. Existing checkpoints were preserved. "
            f"Complete or partial temp path retained at {temp}; target was {target}."
        ) from exc


def save_versioned_json(payload: dict, directory: Path, stem: str) -> Path:
    target = versioned_path(directory, stem, ".json")
    temp = directory / f".{target.stem}.{uuid.uuid4().hex}.tmp"
    encoded = json.dumps(payload, indent=2).encode("utf-8")
    with temp.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        return publish_temp(temp, target)
    except Exception as exc:
        raise RuntimeError(
            f"Could not publish report after bounded retries. Existing files were preserved. "
            f"Temporary report retained at {temp}."
        ) from exc


def validate_checkpoint(state: dict, init_hash: str, train_size: int, total_batches: int) -> None:
    missing = REQUIRED_STATE_KEYS - set(state)
    if missing:
        raise RuntimeError(f"Resume checkpoint is missing required state: {sorted(missing)}")
    if state["init_hash"] != init_hash:
        raise RuntimeError("Resume initialization checkpoint hash mismatch")
    if not 0 <= int(state["epoch"]) < EPOCHS:
        raise RuntimeError(f"Checkpoint epoch {state['epoch']} is outside this experiment's epoch range")
    next_batch = int(state["next_batch"])
    if not 0 <= next_batch <= total_batches:
        raise RuntimeError(f"Checkpoint batch cursor {next_batch} is invalid for {total_batches} batches")
    permutation = state["permutation"]
    if next_batch > 0 and permutation is None:
        raise RuntimeError("Checkpoint has a nonzero batch cursor but no saved permutation")
    if permutation is not None:
        if not torch.is_tensor(permutation) or permutation.numel() != train_size:
            raise RuntimeError("Saved permutation has the wrong type or length")
        if not torch.equal(torch.sort(permutation.cpu()).values, torch.arange(train_size, dtype=permutation.dtype)):
            raise RuntimeError("Saved permutation is not a permutation of the update subset")
    rng = state["rng"]
    if not isinstance(rng, dict) or not {"python", "numpy", "torch", "cuda"}.issubset(rng):
        raise RuntimeError("Checkpoint does not contain every expected RNG state")


def restore_model_and_optimizers(state: dict, model, optimizer, scheduler) -> None:
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    restore_rng(state["rng"])


def main() -> None:
    args = parse_args()
    resume_path = args.resume_checkpoint.expanduser().resolve()
    recovery_dir = args.recovery_dir.expanduser().resolve()
    if not resume_path.is_file():
        raise FileNotFoundError(f"Explicit resume checkpoint does not exist: {resume_path}")
    if recovery_dir == OUT.resolve():
        raise RuntimeError("Recovery output must be separate from the original Stage 2 directory")
    recovery_dir.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # This loads only the original training manifest. The tuning path is recorded
    # in metadata but never opened, and the held-out cohort is not referenced.
    preprocessor = DeterministicPreprocessor()
    full = CheXpertDataset(TRAIN_CSV, preprocessor)
    train_idx, val_idx, val_patients = patient_split(full.samples)
    update_patients = {full.samples[i].patient_id for i in train_idx}
    selection_patients = {full.samples[i].patient_id for i in val_idx}
    if update_patients & selection_patients:
        raise RuntimeError("Patient overlap between gradient-update and epoch-selection subsets")
    subset = Subset(full, train_idx)

    # Positive class weights are calculated only from gradient-update patients.
    positives = np.zeros(len(TARGET_LABELS))
    negatives = np.zeros(len(TARGET_LABELS))
    for i in train_idx:
        targets, masks = encode_labels(full.samples[i].raw_labels)
        for j, label in enumerate(TARGET_LABELS):
            if masks[label]:
                positives[j] += targets[label]
                negatives[j] += 1 - targets[label]
    weights = torch.tensor(
        np.minimum(np.sqrt(negatives / np.maximum(positives, 1)), 10), dtype=torch.float32
    ).to(device)
    train_loader = DataLoader(subset, batch_size=BATCH, shuffle=False, num_workers=0)
    val_loader = DataLoader(Subset(full, val_idx), batch_size=32, shuffle=False, num_workers=0)
    init_hash = sha256(INIT)

    model = DenseNet121MultiLabel(pretrained=False).to(device)
    model.load_state_dict(torch.load(INIT, map_location=device, weights_only=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    # Keep CPU and CUDA RNG ByteTensors on CPU while deserializing. Model and
    # optimizer load_state_dict methods then copy/cast their state to the model
    # device without corrupting the CPU RNG-state device expected by PyTorch.
    state = torch.load(resume_path, map_location="cpu", weights_only=False)
    total_batches = len(train_loader)
    validate_checkpoint(state, init_hash, len(train_idx), total_batches)
    restore_model_and_optimizers(state, model, optimizer, scheduler)

    # Verify every restored object against the serialized state before any step.
    restore_checks = {
        "model": nested_equal(model.state_dict(), state["model"]),
        "optimizer": nested_equal(optimizer.state_dict(), state["optimizer"]),
        "scheduler": nested_equal(scheduler.state_dict(), state["scheduler"]),
        "rng": nested_equal(rng_state(), state["rng"]),
        "permutation": (
            (state["permutation"] is None and int(state["next_batch"]) == 0)
            or (state["permutation"] is not None and len(state["permutation"]) == len(train_idx))
        ),
        "patient_disjoint_selection": not bool(update_patients & selection_patients),
    }
    if not all(restore_checks.values()):
        raise RuntimeError(f"Non-training restore verification failed: {restore_checks}")

    report = {
        "verification": "passed",
        "training_steps_run": 0,
        "resume_checkpoint": str(resume_path),
        "resume_checkpoint_sha256": sha256(resume_path),
        "recovery_directory": str(recovery_dir),
        "restored_epoch_one_based": int(state["epoch"]) + 1,
        "restored_next_batch_zero_based_cursor": int(state["next_batch"]),
        "total_batches_per_epoch": total_batches,
        "restored_state_components": restore_checks,
        "model_tensor_count": len(state["model"]),
        "optimizer_state_entries": len(state["optimizer"].get("state", {})),
        "scheduler_state": state["scheduler"],
        "permutation_length": len(state["permutation"]) if state["permutation"] is not None else None,
        "rng_components": sorted(state["rng"]),
        "gradient_update_images": len(train_idx),
        "epoch_selection_images": len(val_idx),
        "epoch_selection_patients": len(val_patients),
        "gradient_update_patient_overlap_with_selection": 0,
        "selection_indices_in_gradient_updates": 0,
        "reserved_tuning_cohort_loaded": False,
        "held_out_cohort_loaded": False,
    }
    if args.verify_restore_only:
        report_path = save_versioned_json(report, recovery_dir, "restore_verification")
        print(json.dumps(report, indent=2))
        print(f"Restore verification report: {report_path}")
        print("Restore-only mode: exiting before any training batch.")
        return

    epoch = int(state["epoch"])
    start_batch = int(state["next_batch"])
    permutation = state["permutation"]
    best_ap = float(state["best_ap"])
    history = state["history"]
    loss_sum = state.get("epoch_loss_sum", 0.0 if start_batch == 0 else None)
    loss_batches = int(state.get("epoch_loss_batches", 0 if start_batch > 0 else 0))
    loss_complete = bool(state.get("epoch_loss_complete", start_batch == 0))

    base_metrics = {
        "experiment": "stage2-recovery-resume",
        "resume_checkpoint": str(resume_path),
        "resume_checkpoint_sha256": sha256(resume_path),
        "initialization_checkpoint": str(INIT.relative_to(ROOT)),
        "initialization_checkpoint_sha256": init_hash,
        "optimizer_and_scheduler_restored": True,
        "training_partition": str(TRAIN_CSV.relative_to(ROOT)),
        "gradient_update_images": len(train_idx),
        "train_only_epoch_selection_images": len(val_idx),
        "train_only_epoch_selection_patients": len(val_patients),
        "reserved_tuning_partition": str(TUNING_CSV.relative_to(ROOT)),
        "reserved_tuning_cohort_loaded": False,
        "held_out_cohort_loaded": False,
        "learning_rate_from_restored_scheduler": scheduler.get_last_lr(),
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "checkpoint_every_batches": CHECKPOINT_EVERY,
        "checkpoint_policy": "unique versioned files; exclusive publication; bounded PermissionError retries",
        "history": history,
    }
    print(
        f"RESUMING epoch={epoch + 1} next_batch={start_batch} from {resume_path}; "
        f"new checkpoints will be written under {recovery_dir}",
        flush=True,
    )

    resume_epoch = epoch
    for ep in range(epoch, EPOCHS):
        if permutation is None or ep != resume_epoch:
            permutation = torch.randperm(len(train_idx))
        if ep != resume_epoch:
            loss_sum, loss_batches, loss_complete = 0.0, 0, True
        model.train()
        for bidx in range(start_batch if ep == resume_epoch else 0, total_batches):
            # The saved cursor is the first not-yet-processed batch. Its earlier
            # permutation entries are never passed to the update loop again.
            ids = permutation[bidx * BATCH:(bidx + 1) * BATCH].tolist()
            batch = [subset[i] for i in ids]
            images = torch.stack([item["image"] for item in batch]).to(device)
            targets = torch.stack([item["target"] for item in batch]).to(device)
            masks = torch.stack([item["mask"] for item in batch]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = masked_bce_with_logits(logits, targets, masks, pos_weight=weights)
            loss.backward()
            optimizer.step()
            if loss_sum is None:
                loss_sum, loss_batches, loss_complete = 0.0, 0, False
            loss_sum += float(loss.detach())
            loss_batches += 1
            next_batch = bidx + 1
            if next_batch % CHECKPOINT_EVERY == 0 or next_batch == total_batches:
                payload = {
                    "init_hash": init_hash,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": ep,
                    "next_batch": next_batch,
                    "permutation": permutation,
                    "best_ap": best_ap,
                    "history": history,
                    "rng": rng_state(),
                    "epoch_loss_sum": loss_sum,
                    "epoch_loss_batches": loss_batches,
                    "epoch_loss_complete": loss_complete,
                }
                saved = save_versioned_torch(
                    payload, recovery_dir, f"stage2_state_epoch_{ep + 1:02d}_batch_{next_batch:05d}"
                )
                print(
                    f"epoch={ep + 1}/{EPOCHS} batches={next_batch}/{total_batches} "
                    f"checkpoint={saved}",
                    flush=True,
                )

        train_metrics = evaluate(model, val_loader, device)
        pneumonia_metric = train_metrics["labels"]["Pneumonia"]
        history.append({
            "epoch": ep + 1,
            "training_loss_mean_over_epoch": (loss_sum / loss_batches) if loss_complete else None,
            "training_loss_mean_over_observed_batches": loss_sum / max(loss_batches, 1),
            "training_loss_complete": loss_complete,
            "training_loss_batches_observed": loss_batches,
            "train_only_validation": train_metrics,
        })
        if pneumonia_metric["average_precision"] is not None and pneumonia_metric["average_precision"] > best_ap:
            best_ap = pneumonia_metric["average_precision"]
            best_path = save_versioned_torch(
                model.state_dict(), recovery_dir, f"best_stage2_candidate_epoch_{ep + 1:02d}"
            )
            candidate_hash = sha256(best_path)
        else:
            best_path = None
            candidate_hash = None

        scheduler.step()
        metrics = dict(base_metrics)
        metrics.update({
            "history": history,
            "selected_epoch": max(history, key=lambda row: row["train_only_validation"]["labels"]["Pneumonia"]["average_precision"] or -1)["epoch"],
            "best_pneumonia_average_precision": best_ap,
            "candidate_checkpoint": str(best_path) if best_path else None,
            "candidate_sha256": candidate_hash,
        })
        metrics_path = save_versioned_json(metrics, recovery_dir, f"stage2_metrics_after_epoch_{ep + 1:02d}")
        # Publish an epoch-boundary full-state version before clearing the cursor.
        boundary_payload = {
            "init_hash": init_hash,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": ep + 1,
            "next_batch": 0,
            "permutation": None,
            "best_ap": best_ap,
            "history": history,
            "rng": rng_state(),
            "epoch_loss_sum": 0.0,
            "epoch_loss_batches": 0,
            "epoch_loss_complete": True,
        }
        boundary_path = save_versioned_torch(boundary_payload, recovery_dir, f"stage2_state_after_epoch_{ep + 1:02d}")
        print(json.dumps({
            "epoch": ep + 1,
            "train_only_validation_pneumonia": pneumonia_metric,
            "training_loss_complete": loss_complete,
            "metrics_file": str(metrics_path),
            "epoch_boundary_checkpoint": str(boundary_path),
        }, indent=2), flush=True)
        start_batch = 0

    print(f"Training finished. Recovery outputs: {recovery_dir}", flush=True)


if __name__ == "__main__":
    main()
