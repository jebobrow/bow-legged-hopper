"""Flip + catch on the MN4004 drive with the real motor off by +-12% in torque and/or speed (the maps don't know which).
Cases: nominal start, start errors, starts from hopping; each for a motor grid. python evalM.py [maps_suffix]"""
import os, sys, json, numpy as np
from multiprocessing import Pool
os.environ["PROG"] = "C"; os.environ.setdefault("S60", "0.05")
def job(c):
    name, dv, pre, st, ss = c
    from seq import Seq, NOMINAL, set_motor
    from seqctl import Policy
    set_motor(st, ss)
    v = dict(NOMINAL); [v.__setitem__(k, v[k] + d) for k, d in dv.items()]; v["axis"] = "pitch"
    maps = json.load(open("seqmapsC_hop.json" if pre else "seqmapsC.json")); T = json.load(open("seq_nominalC.json"))["target"]
    if os.environ.get("D2T"): T["D2"] = [float(os.environ["D2T"])]
    r = Seq(v).go(Policy(maps, T, active=("D1", "D2") if pre else ("D0", "D1", "D2")), float(os.environ.get("TAFTER", "5")), pre=pre, hand="td3")
    return name, st, ss, r.get("fail"), r.get("flip_deg") and round(r["flip_deg"], 1), round(r.get("survived", 0), 2)
STARTS = [("nominal", {}, None), ("th0 -1", {"th0": -1}, None), ("th0 +1", {"th0": 1}, None), ("w0 -10", {"w0": -10}, None), ("w0 +10", {"w0": 10}, None),
          ("vz0 -0.03", {"vz0": -0.03}, None), ("vz0 +0.03", {"vz0": 0.03}, None), ("vh0 -0.05", {"vh0": -0.05}, None), ("vh0 +0.05", {"vh0": 0.05}, None),
          ("hop 1.6s", {}, 1.6), ("hop 2.4s", {}, 2.4)]
MOT = [(1.0, 1.0), (0.88, 1.0), (1.12, 1.0), (1.0, 0.88), (1.0, 1.12), (0.88, 0.88), (1.12, 1.12), (0.88, 1.12), (1.12, 0.88)]
if __name__ == "__main__":
    C = [(n, dv, pre, st, ss) for st, ss in MOT for n, dv, pre in STARTS]
    with Pool(4) as p: R = p.map(job, C)
    for st, ss in MOT:
        rows = [r for r in R if r[1] == st and r[2] == ss]
        print(f"motor torque x{st} speed x{ss}: up {sum(r[3] is None for r in rows)}/{len(rows)}  flips {[r[4] for r in rows]}", flush=True)
    print("TOTAL", sum(r[3] is None for r in R), "/", len(R))
