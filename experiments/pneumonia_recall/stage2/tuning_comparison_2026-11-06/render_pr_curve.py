"""Render the saved tuning-cohort Pneumonia precision-recall curves."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
metrics_path = HERE / "comparison_metrics.json"
output_path = HERE / "pneumonia_precision_recall.png"
if output_path.exists():
    raise FileExistsError(f"Refusing to overwrite existing figure: {output_path}")
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

fig, ax = plt.subplots(figsize=(9.5, 6.2), constrained_layout=True)
for name, model in metrics["models"].items():
    pneumonia = model["labels"]["Pneumonia"]
    curve = pneumonia["precision_recall_curve"]
    ax.step(
        curve["recall"], curve["precision"], where="post",
        label=f"{name} (AP {pneumonia['average_precision']:.4f})",
        linewidth=1.7,
    )
    points = pneumonia["target_sensitivity_cutoffs"]
    ax.scatter(
        [row["sensitivity"] for row in points],
        [row["precision"] for row in points],
        s=26,
        edgecolors="black",
        linewidths=0.35,
        zorder=3,
    )

ax.set(
    xlim=(0, 1), ylim=(0, 1),
    xlabel="Recall / sensitivity",
    ylabel="Precision",
    title="Pneumonia precision–recall on the reused shared tuning cohort",
)
ax.grid(True, linewidth=0.5, alpha=0.35)
ax.legend(loc="upper right", frameon=False, fontsize=8)
fig.savefig(output_path, dpi=180, bbox_inches="tight")
plt.close(fig)
print(output_path)
