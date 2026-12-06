"""Design idea (2026-11-03): outriggers in the bow plane, following the inside of the bows from the block down
to about 7 in, with the two strings from their tips to the foot.  The masses (3.5 in to each side of the bow
plane) never meet them in a flip; a rolled mass passes between the strings.  To scale, inches."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
H = os.path.dirname(os.path.abspath(__file__))
B = json.load(open(os.path.join(H, "bows_spread.json")))
R_ROD, R_M, TW, ZS = 8.0, 0.47, 2.0, 0.0
TIP = (3.9, -7.0)
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 10))
for ax in (a, b):
    ax.set_aspect("equal"); ax.grid(alpha=0.2); ax.set_ylim(-19, 4); ax.add_patch(Circle((0, -18), 0.5, fc="0.4"))
ax = b; ax.set_xlim(-9, 9); ax.set_xlabel("x, along the bows (in)"); ax.set_title("SIDE (look across the bows): bow plane", fontsize=11)
ax.add_patch(Rectangle((-1.5, 0), 3, 2, fc="#c9d6e8", ec="k")); ax.text(0, 1, "block 3x3x2", ha="center", fontsize=8)
p = np.array([[1.5, 0.0]] + B["3.0"] + [[0, -18]])
for s in (-1, 1): ax.plot(s * p[:, 0], p[:, 1], color="k", lw=3, label="bows (today's shape)" if s == 1 else None)
zz = np.linspace(0, TIP[1], 20); xb = np.interp(-zz, -p[:, 1], p[:, 0]); xo = xb - np.linspace(0.15, 0.8, 20)  # strut follows the bow, 0.15-0.8 in inside
for s in (-1, 1):
    ax.plot(s * xo, zz, color="green", lw=3, label="outriggers (curved, inside the bows)" if s == 1 else None)
    ax.plot([s * TIP[0], 0], [TIP[1], -17.6], color="green", ls="--", lw=1.8, label="strings, tip to foot" if s == 1 else None)
    ax.plot(s * TIP[0], TIP[1], "o", color="green", ms=6)
ax.add_patch(Circle((0, ZS), R_ROD + R_M, fc="orange", alpha=0.12, ec="darkorange", ls="--"))
ax.plot([0, 0], [ZS, ZS - R_ROD], color="0.25", lw=2); ax.add_patch(Circle((0, ZS - R_ROD), R_M, fc="0.3"))
ax.text(-8.8, 2.8, "orange: circle the masses sweep in a flip (2 in to\neach side of this plane: they never meet bows,\noutriggers or strings while flipping)", fontsize=8, color="darkorange")
zm = ZS - R_ROD; xs = TIP[0] * (zm - (-17.6)) / (TIP[1] - (-17.6))
ax.annotate("", xy=(xs, zm), xytext=(-xs, zm), arrowprops=dict(arrowstyle="<->", color="b")); ax.text(0.2, zm - 0.7, f"strings {2*xs:.1f} in apart\nat mass height", color="b", fontsize=8)
ax.legend(loc="lower left", fontsize=8)
ax = a; ax.set_xlim(-9, 9); ax.set_xlabel("y, across the bows (in)"); ax.set_ylabel("z (in)"); ax.set_title("FRONT (look along the bows): roll is in this view", fontsize=11)
ax.add_patch(Rectangle((-1.5, 0), 3, 2, fc="#c9d6e8", ec="k"))
ax.plot([0, 0], [0, -17.5], color="k", lw=3); ax.text(0.2, -13, "bows, outriggers\nand strings all in\nthe bow plane (edge on)", fontsize=8)
ax.plot([-TW - 0.3, TW + 0.3], [ZS, ZS], color="b", lw=4)
for s in (-1, 1): ax.plot([s * TW] * 2, [ZS, ZS - R_ROD], color="0.25", lw=2); ax.add_patch(Circle((s * TW, ZS - R_ROD), R_M, fc="0.3"))
for deg, ls in ((15, ":"), (25, "--")):
    th = np.radians(deg); Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    for s in (-1, 1):
        p0 = Rm @ np.array([s * TW, 0]) + [0, ZS]; p1 = Rm @ np.array([s * TW, -R_ROD]) + [0, ZS]
        ax.plot(*np.c_[p0, p1], color="0.55", lw=1, ls=ls); ax.add_patch(Circle(p1, R_M, fc="none", ec="0.5", ls=ls))
ax.text(1.0, -10.8, f"rolled 15/25 deg: the inner mass crosses the\nbow plane between the strings ({2*xs:.1f} in apart)", fontsize=8, color="0.35")
fig.suptitle("Design E: outriggers and strings in the bow plane, flip masses 2 in to each side (to scale, in)", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(H, "design_e_sketch.png"), dpi=115); print("ok")
