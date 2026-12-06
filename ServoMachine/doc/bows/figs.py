# Figures for BowDesign.tex (needs shapes.npz from shapes.py). Run: python doc/bows/figs.py
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch, Arc
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
IN = 0.0254
import os; os.chdir(os.path.dirname(os.path.abspath(__file__))); D = np.load("shapes.npz")
BOW = "#d98c26"; BLK = "#555555"; STR = "#2b6cb0"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

def leg_xz(ax, key="rest", alpha=1.0, color=BOW, lw=2.5, label=None):
    for s in "lr":
        p = D[f"{key}_{s}"] / IN
        ax.plot(p[:, 0], p[:, 1], color=color, lw=lw, alpha=alpha, label=label if s == "l" else None, solid_capstyle="round")

# ---------- Fig 1: orientation (3D ribbon + section) ----------
fig = plt.figure(figsize=(7.2, 3.6))
ax = fig.add_subplot(1, 2, 1, projection="3d")
w = 0.75
for s in "lr":
    p = D[f"rest_{s}"] / IN
    for i in range(len(p) - 1):
        x0, z0 = p[i]; x1, z1 = p[i + 1]
        verts = [[(x0, -w / 2, z0), (x1, -w / 2, z1), (x1, w / 2, z1), (x0, w / 2, z0)]]
        ax.add_collection3d(Poly3DCollection(verts, facecolor=BOW, edgecolor="#a0601a", lw=0.3, alpha=0.95))
# block
bx, by, bz = 3, 3, 2
for verts in [[(-1.5, -1.5, 0), (1.5, -1.5, 0), (1.5, 1.5, 0), (-1.5, 1.5, 0)], [(-1.5, -1.5, bz), (1.5, -1.5, bz), (1.5, 1.5, bz), (-1.5, 1.5, bz)],
              [(-1.5, -1.5, 0), (1.5, -1.5, 0), (1.5, -1.5, bz), (-1.5, -1.5, bz)], [(-1.5, 1.5, 0), (1.5, 1.5, 0), (1.5, 1.5, bz), (-1.5, 1.5, bz)],
              [(1.5, -1.5, 0), (1.5, 1.5, 0), (1.5, 1.5, bz), (1.5, -1.5, bz)], [(-1.5, -1.5, 0), (-1.5, 1.5, 0), (-1.5, 1.5, bz), (-1.5, -1.5, bz)]]:
    ax.add_collection3d(Poly3DCollection([verts], facecolor="#bbbbbb", edgecolor="#444", lw=0.4, alpha=0.6))
ax.set_xlim(-5, 5); ax.set_ylim(-5, 5); ax.set_zlim(-18.5, 2.5)
ax.set_box_aspect((10, 10, 21)); ax.view_init(elev=14, azim=-58)
ax.set_xlabel("x (in)", labelpad=-6); ax.set_ylabel("y (in)", labelpad=-6); ax.set_zlabel("z (in)", labelpad=-4)
ax.tick_params(labelsize=6, pad=-2)
ax.set_title("(a) Two bows, each a 3/4 in wide ribbon", fontsize=9)
ax2 = fig.add_subplot(1, 2, 2); ax2.set_aspect("equal"); ax2.axis("off")
# section A-A: width along y (horizontal), thickness along bow normal (vertical, exaggerated x5)
ex = 5.0; t = 0.040
ax2.add_patch(Rectangle((-w / 2, -t * ex / 2), w, t * ex, facecolor=BOW, edgecolor="#a0601a"))
ax2.annotate("", (-w / 2, -0.25), (w / 2, -0.25), arrowprops=dict(arrowstyle="<->", lw=1))
ax2.text(0, -0.33, "width $w$ = 0.75 in (along y, across the robot)", ha="center", va="top", fontsize=8)
ax2.annotate("", (w / 2 + 0.08, -t * ex / 2), (w / 2 + 0.08, t * ex / 2), arrowprops=dict(arrowstyle="<->", lw=1))
ax2.text(w / 2 + 0.13, 0, "thickness $t$ = 0.040 in\n(in the bow plane; drawn 5x)", va="center", fontsize=8)
ax2.plot([-0.55, 0.55], [0, 0], "k--", lw=0.8); ax2.text(-0.56, 0.02, "neutral axis", ha="right", va="bottom", fontsize=7)
ax2.annotate("bow bends this way\n(toward and away from\nthe leg's centre line)", (0, t * ex / 2 + 0.02), (0, 0.55), ha="center", fontsize=8,
             arrowprops=dict(arrowstyle="->", lw=1))
ax2.set_xlim(-0.9, 1.35); ax2.set_ylim(-0.6, 0.8)
ax2.set_title("(b) Cross-section of one bow (cut across the strip)", fontsize=9)
fig.tight_layout(); fig.savefig("fig/orientation.pdf"); plt.close(fig)

# ---------- Fig 2: shapes + curvature ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw=dict(width_ratios=[1, 1.5]))
leg_xz(a1, "rest", label="unloaded"); leg_xz(a1, "comp", color="#c53030", lw=2, label="bottom of a 9 in hop")
a1.add_patch(Rectangle((-1.5, 0), 3, 2, facecolor="#bbbbbb", edgecolor="#444"))
a1.set_aspect("equal"); a1.set_xlabel("x (in)"); a1.set_ylabel("z (in), block frame"); a1.legend(fontsize=7, loc="lower right", frameon=False)
a1.set_title("(a) Bow shape (side view)", fontsize=9)
for side, mk in (("l", "o-"),):
    kc = D[f"kap_{side}"].copy(); k0 = D["kap0"].copy(); k0[0] = k0[1]; kc[0] = k0[1] + kc[0]  # root hinge: rest bend + change
    s = (np.arange(len(kc))) / (len(kc) - 1) * 20.3
    a2.plot(s, -k0, "o-", color=BOW, ms=3, label="unloaded (bent from a straight strip)")
    a2.plot(s, -kc, "o-", color="#c53030", ms=3, label="bottom of a 9 in hop")
a2.axhline(0, color="k", lw=0.6)
a2.set_xlabel("distance along the bow from the block clamp (in)"); a2.set_ylabel("curvature (1/m), + = bulging outward")
sec = a2.secondary_yaxis("right", functions=(lambda k: k * 0.040 * IN / 2 * 100, lambda e: e / (0.040 * IN / 2 * 100)))
sec.set_ylabel("strain at 0.040 in thick (%)")
a2.annotate("peak at the middle\n(0.46%; 0.51% in a hard drop)", (10.2, 8.8), (12.5, 6.4), fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.8))
a2.annotate("near the clamps the bow\nbends the OTHER way", (0.0, -3.95), (2.5, -6.5), fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.8))
a2.legend(fontsize=7, loc="upper left", frameon=False); a2.set_ylim(-8, 11)
a2.set_title("(b) How sharply each part of the bow is bent", fontsize=9)
fig.tight_layout(); fig.savefig("fig/shape_curvature.pdf"); plt.close(fig)

# ---------- Fig 3: strain through thickness ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
R = 3.0; th = np.linspace(-0.45, 0.45, 50)
for r, c in ((R + 0.25, "#a0601a"), (R - 0.25, "#a0601a")):
    a1.plot(r * np.sin(th), r * np.cos(th) - R, color=c)
a1.fill(np.r_[(R + 0.25) * np.sin(th), (R - 0.25) * np.sin(th[::-1])], np.r_[(R + 0.25) * np.cos(th), (R - 0.25) * np.cos(th[::-1])] - R, color=BOW, alpha=0.8)
a1.plot(R * np.sin(th), R * np.cos(th) - R, "k--", lw=0.8)
a1.text(0, 0.32, "outside: stretched", ha="center", fontsize=8); a1.text(0, -0.62, "inside: squeezed", ha="center", fontsize=8); a1.set_ylim(-0.8, 0.6)
a1.text(1.45, -0.18, "neutral axis\n(no strain)", fontsize=7)
a1.set_aspect("equal"); a1.axis("off"); a1.set_title("(a) A bent strip (thickness exaggerated)", fontsize=9, pad=12)
z = np.linspace(-1, 1, 3)
a2.plot([0, 0], [-1, 1], "k", lw=0.8); a2.fill_betweenx([-1, 1], [-1, 1], 0, color=BOW, alpha=0.5)
a2.plot([-1, 1], [-1, 1], color="#a0601a", lw=2)
a2.text(1.05, 1, r"$\varepsilon_{max} = \kappa\, t/2$", va="center", fontsize=9)
a2.text(-1.05, -1, r"$-\kappa\, t/2$", ha="right", va="center", fontsize=9)
a2.set_yticks([-1, 0, 1]); a2.set_yticklabels(["$-t/2$", "0", "$+t/2$"]); a2.set_xticks([]); a2.set_xlabel("strain (stretch +, squeeze -)")
a2.set_xlim(-1.8, 2.2); a2.set_title("(b) Strain grows straight out from the middle", fontsize=9)
fig.tight_layout(); fig.savefig("fig/strain.pdf"); plt.close(fig)

# ---------- Fig 4: side by side vs stacked ----------
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
def strips(ax, rects, title, note):
    for (x, y, ww, tt) in rects:
        ax.add_patch(Rectangle((x, y), ww, tt, facecolor=BOW, edgecolor="#a0601a"))
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-0.9, 0.9); ax.set_ylim(-0.45, 0.45)
    ax.set_title(title, fontsize=9); ax.text(0, -0.42, note, ha="center", va="bottom", fontsize=7)
tt = 0.032 * 4
strips(axs[0], [(-0.775 + i * 0.31, -tt / 2, 0.30, tt) for i in range(5)], "(a) Side by side (edge to edge)",
       "one shared neutral axis: nothing slips\nstiffness adds: 5 strips = 5x one strip")
axs[0].plot([-0.85, 0.85], [0, 0], "k--", lw=0.7)
strips(axs[1], [(-0.155, -2.5 * tt + i * tt, 0.31, tt) for i in range(5)], "(b) Stacked, free to slip",
       "each strip has its own neutral axis\nsame stiffness as (a), but layers rub")
for i in range(5): axs[1].plot([-0.2, 0.2], [-2 * tt + i * tt] * 2, "k--", lw=0.5)
strips(axs[2], [(-0.155, -2.5 * tt, 0.31, 5 * tt)], "(c) Stacked, ends clamped or glued",
       "acts as one thick strip: 25x stiffer\nthan (b) and 5x the strain (cracks)")
axs[2].plot([-0.25, 0.25], [0, 0], "k--", lw=0.7)
fig.tight_layout(); fig.savefig("fig/sidebyside.pdf"); plt.close(fig)

# ---------- Fig 5: design chart ----------
EI = 0.223; kap = 10.0
fig, ax = plt.subplots(figsize=(6.0, 3.6))
t_in = np.linspace(0.025, 0.07, 200); t_m = t_in * IN
for E, name, c in ((134e9, "carbon (pultruded, 134 GPa)", "#222222"), (40e9, "bow fibreglass (40 GPa)", "#2f855a")):
    wv = 12 * EI / (E * t_m ** 3) / IN
    ax.plot(t_in, wv, color=c, lw=2, label=f"{name}: width for the hop spring")
for e, ls in ((0.4, ":"), (0.5, "--"), (0.6, "-.")):
    tmax = 2 * e / 100 / kap / IN
    ax.axvline(tmax, color="#c53030", ls=ls, lw=1); ax.text(tmax + 0.0005, 0.05, f"{e}% strain at a hard landing", color="#c53030", fontsize=6.5, rotation=90, va="bottom")
pts = [(0.032, 1.46, "5 x 0.310 in DragonPlate", (0.0335, 1.75)), (0.040, 0.75, "2 x 3/8 in (sim now)", (0.0425, 0.62)),
       (0.040, 0.83, "old 5 x 0.166 in", (0.0425, 0.95)), (0.050, 0.38, "carbon 0.050 in", (0.052, 0.45)), (0.050, 1.29, "Gordon Glass 0.050 cut to 1.3 in", (0.052, 1.5))]
for x, y, lab, xy in pts:
    ax.plot(x, y, "o", color="#2b6cb0", ms=5)
    ax.annotate(lab, (x, y), xy, fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6, color="#555"))
ax.axhline(3.0, color="#999", lw=0.8); ax.text(0.0255, 3.05, "block is 3 in wide", fontsize=7, color="#666")
ax.set_xlim(0.025, 0.07); ax.set_ylim(0, 3.7); ax.set_xlabel("thickness t (in)"); ax.set_ylabel("total width per bow (in)")
ax.legend(fontsize=7, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.98)); ax.set_title("Each bow: pick t from the strain limit, then w from the spring", fontsize=9)
fig.tight_layout(); fig.savefig("fig/design_chart.pdf"); plt.close(fig)

# ---------- Fig 6: taper ----------
kc = -D["kap_l"].copy(); k0 = -D["kap0"].copy(); k0[0] = k0[1]; kc[0] = k0[1] + kc[0]
dk = np.abs(kc - k0); s = np.arange(len(kc)) / (len(kc) - 1) * 20.3
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 3.8), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.1]))
a1.plot(s, dk, "o-", color="#c53030", ms=3); a1.set_ylabel("bending added\nin a landing (1/m)")
a1.set_title("Bending moment along a constant-width bow (bending added = moment / EI)", fontsize=9)
ss = np.linspace(0, 20.3, 200); wid = 0.35 + 0.65 * np.interp(ss, s, dk) / dk.max()
a2.fill_between(ss, -wid / 2, wid / 2, color=BOW, alpha=0.85, label="idea: width follows the moment")
a2.plot([0, 20.3, 20.3, 0, 0], [-0.375, -0.375, 0.375, 0.375, -0.375], "k--", lw=0.8, label="today: constant 3/4 in")
for x0 in (0, 20.3 - 1.0):
    a2.add_patch(Rectangle((x0, -0.6), 1.0, 1.2, facecolor="#bbbbbb", edgecolor="#444", alpha=0.5))
a2.text(0.5, 0.65, "clamp", ha="center", fontsize=7); a2.text(19.8, 0.65, "clamp", ha="center", fontsize=7)
a2.set_ylim(-0.8, 0.85); a2.set_ylabel("width (in)"); a2.set_xlabel("distance along the bow from the block clamp (in)")
a2.legend(fontsize=7, frameon=False, loc="lower center", ncol=2)
fig.tight_layout(); fig.savefig("fig/taper.pdf"); plt.close(fig)

# ---------- Fig 7: clamp ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.4))
for ax, good in ((a1, False), (a2, True)):
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-0.5, 3.2); ax.set_ylim(-0.9, 0.9)
    xs = np.linspace(0, 3, 50); ys = np.where(xs < 1.0, 0, -0.18 * (xs - 1.0) ** 2)
    ax.fill_between(xs, ys - 0.05, ys + 0.05, color=BOW)
    if not good:
        ax.add_patch(Rectangle((-0.3, 0.05), 1.3, 0.45, facecolor="#bbb", edgecolor="#444"))
        ax.add_patch(Rectangle((-0.3, -0.5), 1.3, 0.45, facecolor="#bbb", edgecolor="#444"))
        ax.plot(0.5, 0, "ko", ms=4); ax.text(0.5, -0.75, "hole through the strip", ha="center", fontsize=7)
        ax.annotate("sharp corner: strip bends\nover it, cracks start here", (1.0, -0.05), (1.6, 0.45), fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.8))
        ax.set_title("Avoid", fontsize=9, color="#c53030")
    else:
        top = Polygon([(-0.3, 0.07), (0.9, 0.07), (1.15, 0.2), (1.15, 0.5), (-0.3, 0.5)], facecolor="#bbb", edgecolor="#444")
        bot = Polygon([(-0.3, -0.07), (0.9, -0.07), (1.2, -0.25), (1.2, -0.5), (-0.3, -0.5)], facecolor="#bbb", edgecolor="#444")
        ax.add_patch(top); ax.add_patch(bot)
        ax.fill_between([-0.3, 1.0], [0.05, 0.05], [0.07, 0.07], color=STR); ax.fill_between([-0.3, 1.0], [-0.07, -0.07], [-0.05, -0.05], color=STR)
        ax.text(-0.35, 0.7, "epoxy-bonded, about 1 in long; screws only outside the strip", fontsize=7)
        ax.annotate("rounded / flared lip", (1.1, -0.15), (1.7, -0.6), fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.8))
        ax.annotate("thin wear pad\n(0.030 in phenolic)", (0.6, 0.06), (1.5, 0.35), fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.8))
        ax.set_title("Better", fontsize=9, color="#2f855a")
fig.tight_layout(); fig.savefig("fig/clamp.pdf"); plt.close(fig)
print("ok")
