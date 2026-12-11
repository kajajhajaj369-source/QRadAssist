"""Run the weighted candidate fine-tune over the complete train partition.

Outputs are isolated under ``experiments/pneumonia_recall/full_cohort`` and
are selected only using the internal tuning partition. The API checkpoint is
never written by this script.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))

from pneumonia_recall import train_weighted_candidate as experiment

experiment.TRAIN_MANIFEST = ROOT / "data" / "splits" / "train_manifest.csv"
experiment.OUTPUT_DIR = Path(__file__).resolve().parent / "full_cohort"
experiment.BEST_CHECKPOINT = experiment.OUTPUT_DIR / "best_weighted_full_cohort.pt"
experiment.METRICS_PATH = experiment.OUTPUT_DIR / "full_cohort_metrics.json"
experiment.EPOCHS = 3

if __name__ == "__main__":
    experiment.main()
