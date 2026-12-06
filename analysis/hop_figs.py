"""Redraw paper/fig/hop_place.pdf and hop_travel.pdf from runs/ (run analysis/hop_runs.py first)."""
import os
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
B, O, A, G, INK, MUT = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": MUT, "ytick.color": MUT, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3, "font.family": "DejaVu Sans",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = 0.0254; OUT = os.path.join(ROOT, "paper", "fig") + os.sep; RUNS = os.path.join(ROOT, "runs")
L = np.load(os.path.join(RUNS, "hop_place.npz")); t = L["t"]
fig, ax = plt.subplots(3, 1, figsize=(6.4, 4.8), sharex=True)
ax[0].plot(t, L["clearance"] / IN, color=B, lw=0.9); ax[0].set_ylabel("foot height (in)")
for k, c, s in ((0, B, "along the bows"), (1, O, "across")):
    ax[1].plot(t, np.degrees(L["lean"][:, k]), color=c, label=s)
    ax[2].plot(t, np.degrees(L["arm"][:, k]), color=c, label=s)
ax[1].set_ylabel("body lean (deg)"); ax[2].set_ylabel("arm deflection (deg)"); ax[2].set_xlabel("time (s)")
ax[1].legend(loc="upper right", fontsize=7.5, frameon=False, ncol=2); ax[2].set_xlim(0, 8)
fig.savefig(OUT + "hop_place.pdf"); plt.close(fig)
L = np.load(os.path.join(RUNS, "hop_travel.npz")); t = L["t"]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"width_ratios": [1.5, 1]})
ax[0].plot(t, L["pos"][:, 0] / IN, color=B, label="x (asked direction)"); ax[0].plot(t, L["pos"][:, 1] / IN, color=O, label="y")
ax[0].plot([0, 15], [0, 0.25 * 15 / IN], color=G, ls=":", lw=1.0, label="asked 9.8 in/s")
ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("position (in)"); ax[0].legend(fontsize=7.5, frameon=False, loc="upper left"); ax[0].set_xlim(0, 15)
ax[1].plot(t, np.degrees(np.unwrap(L["yaw"])), color=A); ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("heading (deg)"); ax[1].set_xlim(0, 15)
fig.tight_layout(); fig.savefig(OUT + "hop_travel.pdf"); plt.close(fig)
print("ok")
