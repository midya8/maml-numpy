"""Two-panel figure: adaptation curves and final task MSE by init."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
results = json.loads((HERE / "results.json").read_text())
evals = results["eval"]

labels = {"control": "control (pretrained, no meta-learning)",
          "fomaml": "first-order MAML",
          "maml": "MAML (second order)"}
colors = {"control": "#888888", "fomaml": "#4878cf", "maml": "#d65f5f"}

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))

ax = axes[0]
for name in ("control", "fomaml", "maml"):
    ax.plot(range(11), evals[name]["curve_mean"], marker="o", ms=3.5,
            lw=1.6, label=labels[name], color=colors[name])
ax.set_yscale("log")
ax.set_xlabel("inner SGD steps")
ax.set_ylabel("mean test MSE on held-out tasks")
ax.set_title("Adaptation from each init (200 tasks)")
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=0.25, which="both")

ax = axes[1]
data = [evals[n]["finals"] for n in ("control", "fomaml", "maml")]
bp = ax.boxplot(data, tick_labels=["control", "first-order", "second-order"],
                showfliers=False, widths=0.55, patch_artist=True)
for patch, name in zip(bp["boxes"], ("control", "fomaml", "maml")):
    patch.set_facecolor(colors[name])
    patch.set_alpha(0.6)
ax.set_yscale("log")
ax.set_ylabel("test MSE after 10 inner steps")
ax.set_title("Per-task final MSE (medians: 2.02 / 0.15 / 0.08)")
ax.grid(alpha=0.25, which="both")

fig.tight_layout()
fig.savefig(HERE.parent / "assets" / "figure.png", dpi=160)
print("saved")
