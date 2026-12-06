#!/usr/bin/env python3
"""Quick design numbers for the 3D hopper from rigid-body formulas only (no simulation).

Run:
    python -m design.design_calc                 # the sweep tables (around the first bottom-mount design) and design B4
    python -m design.design_calc --check         # compare with the MuJoCo model's own numbers

The robot is split into body 1 (upper block, bows, foot, struts, gimbal) and
body 2 (arm rod + tip ball), joined at the gimbal pivot P on the bottom face
of the block.  Everything is worked out with the leg unloaded, arm hanging
straight down.  Units inside are SI; inputs and printouts in inches / pounds.

Numbers (one axis; the two axes differ by a few %):
  eps    tail effectiveness: body tilt per unit arm swing in the air,
         eps = (I2 + mu d2 D) / (I1 + I2 + mu D^2),  mu = M1 M2 / M,
         d1 = CM1 height above P, d2 = arm CM depth below P, D = d1 + d2.
  c_a    whole-robot CM shift per radian of arm swing (body held), M2 d2 / M.
  L_c    CM height above the foot center.
  G      foot shift relative to the CM per radian of arm swing in the air,
         G = L_c eps + c_a (the CM controller's denominator).
  clash  arm swing (deg) before the rod or tip ball touches a bow (swing
         along the bows) or the string (swing across); the usable swing.
  reach  G x the smaller clash angle: how far the arm can move the foot (in).
  k_yaw  body yaw per unit arm-loop area, Delta psi = -k_yaw * integral(a x da)
         (rad per rad^2), from the yaw angular momentum of all the masses
         (about 10% below the zero-g sim: 3.25 vs 3.6 bottom, 4.7 vs 5.0 top).
  turn   yaw from one arm loop of radius 0.05 rad (deg); loops this big were
         already the most the present design could take in the sims.
  I_sys  pitch inertia of the whole robot about its CM (stance, arm held).
  tip    depth of the tip ball below the robot CM (in); a deeper tip couples
         a roll over the foot into pitch and yaw more (seen in the sims).
  T_s    stance time, scaled from the sim's 0.13 s by sqrt(mass / leg k), with
         the leg k from a pinned curved-beam estimate (k ~ EI / (b^2 chord)).
  grow   how much a lean grows over one stance if nothing corrects it,
         exp(T_s * sqrt(M g L_c / (I_sys + M L_c^2))) (robot as a stiff pole on the foot).
  hold   servo torque to hold the arm at 20 deg under 4 g in stance (N*m).
"""
from __future__ import annotations

import argparse
import itertools
from dataclasses import dataclass, replace

import numpy as np

IN = 0.0254
LB = 0.45359237
G0 = 9.81


@dataclass(frozen=True)
class Design:
    span_in: float = 18.0        # bow top attachment to foot center (bow chord height)
    bulge_in: float = 4.0        # bow sagitta, square to its chord
    top_spread_in: float = 3.0
    strips_per_bow: int = 5
    block_lb: float = 1.0        # upper block with servos and battery
    block_x_in: float = 3.0      # along the bows
    block_y_in: float = 3.0      # across
    block_z_in: float = 2.0      # thickness (pivot on its bottom face)
    arm_in: float = 8.0          # pivot to tip-ball center
    tip_lb: float = 0.5
    rod_lb: float = 0.02
    gimbal_lb: float = 0.011
    foot_lb: float = 0.015
    foot_radius_in: float = 0.5
    strut_in: float = 8.2
    strut_angle_deg: float = 30.0
    strut_root_in: float = 1.0
    strut_lb: float = 0.0183
    pivot_on_top: bool = False   # for comparison only (the real block can't take it)


# The defaults are design B4 with the 3 x 3 block, the main design since 2026-10-29.
# FIRST is the first bottom-mount design the sweep started from (sim stance time 0.13 s).
FIRST = Design(span_in=15.5, bulge_in=3.0, strips_per_bow=3, block_y_in=2.0)


STRIP_W, STRIP_T, E_MOD, RHO_CF = 0.166 * IN, 0.040 * IN, 134e9, 1522.0
ROD_R = 0.004  # arm rod radius in the model


def _rot(v: np.ndarray) -> np.ndarray:
    """Rotation matrix for rotation vector v."""
    th = np.linalg.norm(v)
    if th < 1e-15:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def bow_points(d: Design, side: int, n: int = 40) -> np.ndarray:
    """Bow arc (x, z) from the top attachment (z = 0) to the foot center, as in config/robot.py."""
    top = np.array([side * 0.5 * d.top_spread_in * IN, 0.0])
    foot = np.array([0.0, -d.span_in * IN])
    chord = np.linalg.norm(foot - top)
    b = d.bulge_in * IN
    R = (chord**2 / 4 + b**2) / (2 * b)
    half = np.arcsin(chord / (2 * R))
    phi = np.linspace(half, -half, n + 1)
    out = R * np.cos(phi) - (R - b)
    along = 0.5 * chord - R * np.sin(phi)
    down = (foot - top) / chord
    outward = side * np.array([-down[1], down[0]])
    return top + along[:, None] * down + out[:, None] * outward


def arc_length(d: Design) -> float:
    chord = np.hypot(d.span_in, 0.5 * d.top_spread_in) * IN
    b = d.bulge_in * IN
    R = (chord**2 / 4 + b**2) / (2 * b)
    return 2 * R * np.arcsin(chord / (2 * R))


def strut_tip(d: Design, side: int) -> np.ndarray:
    a = np.radians(d.strut_angle_deg)
    return np.array([0.0, side * (d.strut_root_in + d.strut_in * np.sin(a)), -d.strut_in * np.cos(a)]) * IN


def body1_points(d: Design) -> tuple[np.ndarray, np.ndarray]:
    """Point masses (positions rel. P, masses) for body 1."""
    P, m = [], []
    # block as a 6x6x6 grid (its inertia comes out right to a few %)
    g = (np.arange(6) + 0.5) / 6 - 0.5
    z0 = 0.5 * d.block_z_in * IN - (d.block_z_in * IN if d.pivot_on_top else 0.0)
    for i, j, k in itertools.product(g, g, g):
        P.append([i * d.block_x_in * IN, j * d.block_y_in * IN, z0 + k * d.block_z_in * IN]); m.append(d.block_lb * LB / 216)
    off = -d.block_z_in * IN if d.pivot_on_top else 0.0  # leg hangs from the bottom face
    bow_m = d.strips_per_bow * RHO_CF * STRIP_W * STRIP_T * arc_length(d)
    for side in (-1, 1):
        pts = bow_points(d, side)
        mid = 0.5 * (pts[1:] + pts[:-1])
        for x, z in mid:
            P.append([x, 0.0, z + off]); m.append(bow_m / len(mid))
        root = np.array([0.0, side * d.strut_root_in * IN, 0.0])
        for s in (np.arange(10) + 0.5) / 10:
            P.append(list(root + s * (strut_tip(d, side) - root) + [0, 0, off])); m.append(d.strut_lb * LB / 10)
    P.append([0, 0, -d.span_in * IN + off]); m.append(d.foot_lb * LB)
    P.append([0, 0, 0]); m.append(d.gimbal_lb * LB)
    return np.array(P), np.array(m)


def tip_radius(d: Design) -> float:
    return (3 * d.tip_lb * LB / (4 * np.pi * 7850)) ** (1 / 3)


def body2_points(d: Design) -> tuple[np.ndarray, np.ndarray]:
    L = d.arm_in * IN
    P = [[0, 0, -s * L] for s in (np.arange(10) + 0.5) / 10]
    m = [d.rod_lb * LB / 10] * 10
    r = tip_radius(d)  # ball: 7 points that give its inertia 2/5 m r^2 about each axis
    q = r * np.sqrt(2 / 5 * 6 / 6 / (6 / 7))  # sum m_i x_i^2 over 2 of 7 points = 2/5 m r^2
    for v in ([0, 0, 0], [q, 0, 0], [-q, 0, 0], [0, q, 0], [0, -q, 0], [0, 0, q], [0, 0, -q]):
        P.append([v[0], v[1], -L + v[2]]); m.append(d.tip_lb * LB / 7)
    return np.array(P), np.array(m)


def inertia(P: np.ndarray, m: np.ndarray, c: np.ndarray) -> np.ndarray:
    r = P - c
    return np.einsum("i,ij->j", m, np.c_[r[:, 1]**2 + r[:, 2]**2, r[:, 0]**2 + r[:, 2]**2, r[:, 0]**2 + r[:, 1]**2])


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
    return np.linalg.norm(p - (a + t * ab))


def clash_angles(d: Design) -> tuple[float, float]:
    """(swing along the bows to a bow, swing across to the string), deg, leg unloaded."""
    if d.pivot_on_top:
        return np.nan, np.nan
    L, r = d.arm_in * IN, tip_radius(d)
    bow = bow_points(d, 1, 200)
    half_t = 0.5 * STRIP_T
    along = 45.0  # cap: about the most a hobby servo gimbal is worth swinging
    for a in np.arange(0.0, 45.0, 0.25):
        u = np.array([np.sin(np.radians(a)), -np.cos(np.radians(a))])
        tip = L * u
        dist_tip = np.min(np.linalg.norm(bow - tip, axis=1)) - r - half_t
        s = np.clip(bow @ u, 0, L)  # rod: nearest point on the rod to each bow point
        dist_rod = np.min(np.linalg.norm(bow - s[:, None] * u, axis=1)) - ROD_R - half_t
        if min(dist_tip, dist_rod) < 0:
            along = a
            break
    eye = np.array([0, 0, -d.span_in * IN])
    tipS = strut_tip(d, 1)
    across = 45.0
    for a in np.arange(0.0, 45.0, 0.25):
        c = np.array([0, np.sin(np.radians(a)), -np.cos(np.radians(a))]) * L
        if _seg_dist(c, tipS, eye) - r < 0:
            across = a
            break
    return along, across


def yaw_per_circulation(d: Design, eps: np.ndarray) -> float:
    """k_yaw: body yaw = -k_yaw * integral(a x da) for small arm loops, from yaw momentum of all masses."""
    P1, m1 = body1_points(d)
    P2, m2 = body2_points(d)
    I_z = None
    M = m1.sum() + m2.sum()

    def positions(a):  # a = (swing about y, swing about x) of the arm relative to the body
        R1 = _rot(np.array([-eps[1] * a[1], -eps[0] * a[0], 0.0]))
        R2 = R1 @ _rot(np.array([a[1], a[0], 0.0]))
        X = np.vstack([P1 @ R1.T, P2 @ R2.T])
        return X - (np.r_[m1, m2] @ X) / M

    mm = np.r_[m1, m2]
    X0 = positions(np.zeros(2))
    I_z = float(np.sum(mm * (X0[:, 0]**2 + X0[:, 1]**2)))
    h = 1e-4
    a = np.array([0.0, 0.02])  # at a deflection about x, moving about y
    v = (positions(a + [h, 0]) - positions(a - [h, 0])) / (2 * h)  # d/d(a_y-swing)
    X = positions(a)
    Hz = float(np.sum(mm * (X[:, 0] * v[:, 1] - X[:, 1] * v[:, 0])))
    cross = a[1] * 1.0 - a[0] * 0.0  # a x da with a = (0, 0.02), da = (1, 0) -> -0.02 in (x, y) order
    return abs(Hz / I_z / cross)


def leg_k(d: Design) -> float:
    """Two bows, pinned curved beams loaded along the chord: k = EI / integral(y^2 ds) each (N/m)."""
    EI = E_MOD * d.strips_per_bow * STRIP_W * STRIP_T**3 / 12
    pts = bow_points(d, 1, 400)
    top, foot = pts[0], pts[-1]
    u = (foot - top) / np.linalg.norm(foot - top)
    y = np.abs((pts - top) @ np.array([-u[1], u[0]]))
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return 2 * EI / np.sum(0.5 * (y[1:]**2 + y[:-1]**2) * ds)


def numbers(d: Design) -> dict:
    P1, m1 = body1_points(d)
    P2, m2 = body2_points(d)
    M1, M2 = m1.sum(), m2.sum()
    M = M1 + M2
    c1 = m1 @ P1 / M1
    c2 = m2 @ P2 / M2
    I1 = inertia(P1, m1, c1)
    I2 = inertia(P2, m2, c2)
    d1, d2 = c1[2], -c2[2]
    D = d1 + d2
    mu = M1 * M2 / M
    eps = np.array([(I2[i] + mu * d2 * D) / (I1[i] + I2[i] + mu * D**2) for i in (1, 0)])  # [along bows, across]
    c_a = M2 * d2 / M
    off = -d.block_z_in * IN if d.pivot_on_top else 0.0
    foot_z = -d.span_in * IN + off
    c = (M1 * c1 + M2 * c2) / M
    L_c = c[2] - foot_z
    Gp = L_c * eps + c_a
    along, across = clash_angles(d)
    reach = Gp * np.radians([along, across]) / IN
    I_sys = inertia(np.vstack([P1, P2]), np.r_[m1, m2], c)
    k_yaw = yaw_per_circulation(d, eps)
    rho = 0.05  # rad: loops this big already upset the first bottom-mount design's hopping in the sim
    k0, M0 = leg_k(FIRST), 0.7348  # first bottom-mount design and its mass; sim stance time 0.13 s
    T_s = 0.13 * np.sqrt((M / M0) * (k0 / leg_k(d)))
    return dict(
        mass_lb=M / LB, L_c_in=L_c / IN, cm_below_P_in=-c[2] / IN, eps=eps, c_a_in=c_a / IN, G_in_per_rad=Gp / IN,
        clash_deg=(along, across), reach_in=reach, k_yaw=k_yaw, turn_deg=np.degrees(k_yaw * 2 * np.pi * rho**2),
        I_sys=I_sys[:2], tip_below_cm_in=(c[2] - (-d.arm_in * IN + 0)) / IN if not d.pivot_on_top else (c[2] + d.arm_in * IN - 0) / IN,
        leg_k=leg_k(d), T_s=T_s, grow=np.exp(T_s * np.sqrt(M * G0 * L_c / (I_sys[1] + M * L_c**2))), hold_Nm=M2 * d2 * 4 * G0 * np.sin(np.radians(20)), arc_in=arc_length(d) / IN)


def row(name: str, d: Design) -> str:
    n = numbers(d)
    return (f"{name:<28} {n['mass_lb']:5.2f} {n['L_c_in']:5.1f} {n['cm_below_P_in']:5.2f} {n['eps'][0]:5.2f}/{n['eps'][1]:4.2f} "
            f"{n['G_in_per_rad'][0]:5.1f} {n['clash_deg'][0]:5.1f}/{n['clash_deg'][1]:4.1f} {min(n['reach_in']):5.2f} "
            f"{n['k_yaw']:5.2f} {n['turn_deg']:5.1f} {n['tip_below_cm_in']:5.1f} {n['I_sys'][1]*1e3:5.1f} {n['T_s']:5.3f} {n['grow']:5.2f} {n['hold_Nm']:5.2f}")


HEAD = (f"{'design':<28} {'lb':>5} {'L_c':>5} {'CMbP':>5} {'eps x/y':>9} {'G':>5} {'clash b/s':>10} {'reach':>5} "
        f"{'k_yaw':>5} {'turn':>5} {'tip':>5} {'I_sys':>5} {'T_s':>5} {'grow':>5} {'hold':>5}")


def check() -> None:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import mujoco
    from config.robot import load_config
    from model.builder import build_xml
    from control.measure import tail_effectiveness
    from control.cm_placement import arm_cm_shift
    cfg = load_config()
    m = mujoco.MjModel.from_xml_string(build_xml(cfg))
    dd = mujoco.MjData(m)
    mujoco.mj_forward(m, dd)
    n = numbers(Design())
    print("eps MuJoCo", tail_effectiveness(m).round(3), "formula", n["eps"].round(3))
    print("c_a MuJoCo", round(arm_cm_shift(m) / IN, 3), "in, formula", round(n["c_a_in"], 3))
    up = m.body("upper").id
    print("L_c MuJoCo", round((dd.subtree_com[up][2] - dd.xpos[m.body('foot').id][2]) / IN, 2), "in, formula", round(n["L_c_in"], 2))
    print("mass MuJoCo", round(m.body_subtreemass[up] / LB, 3), "lb, formula", round(n["mass_lb"], 3))
    print("clash (bow, string; sim scan of design B4: bow 30 deg)", n["clash_deg"], "  k_yaw (zero-g sim 3.6)", round(n["k_yaw"], 2))
    top = numbers(replace(FIRST, pivot_on_top=True))
    print("top-pivot: eps", top["eps"].round(3), "(MuJoCo was 0.76)  k_yaw", round(top["k_yaw"], 2), "(zero-g sim 5.0)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check()
    else:
        B = FIRST  # the sweep around the first bottom-mount design, as in the design-sweep doc
        sweeps = {
            "Bows": [("first bottom design", B)] + [(f"span {v} in", replace(B, span_in=v)) for v in (12, 14, 18)]
                    + [(f"bulge {v} in", replace(B, bulge_in=v)) for v in (2, 3.5, 4)] + [("4 strips per bow", replace(B, strips_per_bow=4))],
            "Arm": [(f"{L} in, {t} lb tip", replace(B, arm_in=L, tip_lb=t)) for L in (5, 6, 8, 10) for t in (0.3, 0.5, 0.75)],
            "Block": [(f"{m} lb", replace(B, block_lb=m)) for m in (0.75, 1.0, 1.25)]
                     + [(f"{x} x {y} x {z} in", replace(B, block_x_in=x, block_y_in=y, block_z_in=z))
                        for x, y, z in ((3, 2, 1), (3, 2, 3), (3, 3, 1), (4, 2, 2), (2, 2, 2), (2, 1.5, 3), (1.5, 1.5, 2))],
            "Candidates": [("first bottom design", B), ("pivot on top (reference)", replace(B, pivot_on_top=True)),
                           ("B4: 2x2x2, span 18, bulge 4, 4 strips", replace(B, block_x_in=2, span_in=18, bulge_in=4, strips_per_bow=4)),
                           ("C4: B4 + arm 9 in / 0.6 lb", replace(B, block_x_in=2, span_in=18, bulge_in=4, strips_per_bow=4, arm_in=9, tip_lb=0.6)),
                           ("B4 as built: 3x3x2, 5 strips (main)", Design())],
        }
        for title, designs in sweeps.items():
            print(f"\n{title}\n{HEAD}")
            for name, d in designs:
                print(row(name, d))
