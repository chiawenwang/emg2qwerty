"""Recreate the report's data-efficiency figure from the recorded results.

This script plots existing measurements; it does not train or evaluate models.
Run from any working directory with Python and matplotlib installed.
"""

from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
with (ROOT / "data" / "tds_final_results.csv").open(
    newline="", encoding="utf-8-sig"
) as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise ValueError("The results CSV contains no data rows.")
window_key = next(
    (name for name in ("training_window_pct", "window_pct") if name in rows[0]),
    None,
)
if window_key is None:
    raise ValueError("The CSV must contain training_window_pct or window_pct.")
x = [float(row[window_key]) for row in rows]
val = [float(row["validation_CER_pct"]) for row in rows]
test = [float(row["test_CER_pct"]) for row in rows]
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
fig, ax = plt.subplots(figsize=(5.4, 3.0), layout="constrained")
ax.plot(x, val, "o-", color="#2563EB", lw=1.7, ms=5, label="Validation")
ax.plot(x, test, "s--", color="#C85824", lw=1.5, ms=4.5, label="Test")
ax.set(xlabel="Training windows used (% of full training set)",
       ylabel="CER (%)", xlim=(19, 105), ylim=(0, 100))
ax.set_xticks([25, 50, 100])
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.grid(axis="y", color="#D6D9DD", lw=0.6)
ax.set_axisbelow(True)
ax.legend(loc="upper right", frameon=False)
for xi, vi, ti in zip(x, val, test):
    ax.annotate(f"{ti:.2f}", (xi, ti), xytext=(0, 8),
                textcoords="offset points", ha="center", color="#9B3B13", fontsize=9)
    ax.annotate(f"{vi:.2f}", (xi, vi), xytext=(0, -15),
                textcoords="offset points", ha="center", color="#184DB6", fontsize=9)
out = ROOT / "figures" / "tds_data_efficiency_final.pdf"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
fig.savefig(out.with_suffix(".png"), dpi=200)
plt.close(fig)
print(out)
