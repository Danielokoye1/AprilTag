
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# File paths
folder = Path(__file__).resolve().parent / "rotational_results"

csv_file = folder / "results_rot_comparison.csv"
out_file = folder / "rotational_noise_comparison.png"

# Load CSV data
data = {}

with open(csv_file, newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        for column, value in row.items():
            value = value.strip()

            if value in ("", "None", "nan"):
                value = np.nan
            else:
                value = float(value)

            data.setdefault(column, []).append(value)

data = {
    column: np.array(values)
    for column, values in data.items()
}

sigma = data["Noise Sigma"]

# Plot configuration
methods = [
    ("Blurred", "Blurred image", "C0", "o--"),
    ("Wiener", "Wiener restored", "C1", "s-"),
    ("RL", "Richardson-Lucy restored", "C2", "^-")
]

panels = [
    ("PSNR", "PSNR (dB)"),
    ("SSIM", "SSIM"),
    ("Angle Error", "Angular error (degrees)")
]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# Plot each metric
for ax, (metric, ylabel) in zip(axes, panels):

    for method, label, color, style in methods:

        values = data[f"{metric} {method}"]

        ax.plot(
            sigma,
            values,
            style,
            color=color,
            label=label,
            markersize=4
        )

    ax.set_xlabel("Noise standard deviation")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel)
    ax.grid(alpha=0.3)

# Mark failed detections separately below zero
ax = axes[2]

for method, label, color, style in methods:

    missed = np.isnan(data[f"Angle Error {method}"])

    if missed.any():
        ax.plot(
            sigma[missed],
            np.full(missed.sum(), -0.12),
            "x",
            color=color,
            markersize=8,
            markeredgewidth=2,
            label=f"{method}: not detected"
        )

ax.set_ylim(bottom=-0.25)
axes[1].set_ylim(0, 1)

for ax in axes:
    ax.legend(fontsize=8)

fig.suptitle(
    "Rotational Motion Deblurring: "
    "24° Blur Sweep, 45° Tag Orientation"
)

fig.tight_layout()
fig.savefig(out_file, dpi=300, bbox_inches="tight")

print(f"Saved {out_file}")

plt.show()
