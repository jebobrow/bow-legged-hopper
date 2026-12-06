"""Search the arm + string program over two stances, starting from a normal hop (liftoff of hop 0), for
the largest spin x vertical speed at liftoff of the flip hop (a flip needs about 0.32), then (refine) for
a flip that lands on the foot.  usage: python search3.py VZ0 VH0 [maxiter] [mode: lv|land] [seed]"""
import sys, json, numpy as np
from scipy.optimize import differential_evolution
from flip3 import Run3
VZ0, VH0 = float(sys.argv[1]), float(sys.argv[2])
ITER = int(sys.argv[3]) if len(sys.argv) > 3 else 40
MODE = sys.argv[4] if len(sys.argv) > 4 else "lv"
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 1
import os
AXIS = "pitch"; CL = float(os.environ.get("CL", "29.0")); EMAX = float(os.environ.get("EMAX", "29.0"))
KEYS = ["th0", "w0", "b0", "c1", "b1", "c2", "e", "d1", "r1", "d2", "r2", "f0", "f1", "wind0", "wind1", "hold", "f2_s"]
TH0B = float(os.environ.get("TH0B", "5")); W0B = float(os.environ.get("W0B", "40")); EMIN = float(os.environ.get("EMIN", str(-EMAX)))
B = [(-TH0B, TH0B), (-W0B, W0B), (-CL, CL), (-CL, CL), (-CL, CL), (-CL, CL), (EMIN, EMAX), (0, 0.08), (0.02, 0.1), (0, 0.08), (0.02, 0.1),
     (0.3, 0.95), (0.3, 0.95), (30, 80), (30, 80), (1, 8), (0.1, 0.5)]

if os.environ.get("CENTER"):  # search near a known program: +-NARROW of each range around it
    C = json.loads(os.environ["CENTER"]); fr = float(os.environ.get("NARROW", "0.2"))
    B = [(max(lo, C[k] - fr * (hi - lo)), min(hi, C[k] + fr * (hi - lo))) for k, (lo, hi) in zip(KEYS, B)]

def params(x):
    v = dict(zip(KEYS, map(float, x))); v.update(axis=AXIS, vz0=VZ0, vh0=VH0); return v

def cost(r):
    if r.get("crash") or r.get("L_lo2") is None: return 1.0
    clash = max(r.get("arm_max_pre_deg", 0.0) - CL, 0.0) * 0.02  # arm past the bows (29.5 deg) is not allowed
    if MODE == "lv":
        return -abs(r["L_lo2"] * max(r["vz_lo2"], 0.0)) + (0.0 if r["vz_lo2"] > 1.0 else 0.1 * (1.0 - r["vz_lo2"])) + clash
    if MODE == "land2":
        th = r.get("th_contact")
        if th is None: return 2.0 + clash
        ae = abs((r["arm_end_deg"] + 180.0) % 360.0 - 180.0)
        return abs(abs(th) - 360.0) / 360.0 + (0.0 if r.get("on_foot") else 0.5) + ae / 360.0 + clash
    if MODE == "soft":  # a full flip on the foot with the arm ending near hanging down and as little spin as possible
        th = r.get("th_contact")
        if th is None: return 2.0 + clash
        ae = abs((r["arm_end_deg"] + 180.0) % 360.0 - 180.0)
        late = abs(r["arm_end_deg"] - r["e"]) / 90.0 if os.environ.get("ARMDONE") else 0.0  # arm still turning at landing
        return abs(abs(th) - 360.0) / 90.0 + (0.0 if r.get("on_foot") else 0.5) + ae / 360.0 + abs(r["L_lo2"]) / 0.2 + late + clash
    if MODE == "turn":
        th = r.get("th_contact")
        if th is None: return 1.0 + clash
        return -min(abs(th), 360.0) / 360.0 + (0.0 if r.get("on_foot") else 0.05) + clash
    if r.get("th_contact") is None: return 1000.0
    return abs(abs(r["th_contact"]) - 360.0) + (0.0 if r.get("on_foot") else 200.0) + clash * 1000

def f(x):
    try:
        v = params(x); r = Run3(v).go3(); r["e"] = v["e"]; return cost(r)
    except Exception: return 2000.0

if __name__ == "__main__":
    res = differential_evolution(f, B, maxiter=ITER, popsize=8, workers=4, updating="deferred", seed=SEED, polish=False, tol=1e-7)
    v = params(res.x); r = Run3(v).go3()
    print(f"SEARCH3 {MODE} vz0 {VZ0} vh0 {VH0} cost {res.fun:.3f}", flush=True)
    print(json.dumps({k: round(x, 3) for k, x in v.items() if k != 'axis'}))
    print({k: (round(float(x), 3) if isinstance(x, (float, np.floating)) else x) for k, x in r.items()}, flush=True)
