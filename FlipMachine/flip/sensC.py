"""Open-loop sensitivity of FLIP_C + catch LAND_C (1200 deg/s): start errors, motor speed, and the start from hopping."""
import os, sys, json, numpy as np
from multiprocessing import Pool
LAND_C = json.loads(os.environ.get("LANDC", '{"c3": 2.445, "d3": 0.054, "r3": 0.07, "b3": -15.102, "f3": 0.777, "c4": -15.271, "d4": 0.054, "r4": 0.073, "b4": 3.27, "f4": 0.853, "wind3": 12.748, "wind4": 54.48}'))
def job(c):
    name, dv, s60, pre = c
    os.environ["S60"] = str(s60)
    from seq import Seq, NOMINAL, FLIP_C
    v = dict(NOMINAL, **FLIP_C); v.update(LAND_C)
    for k, d in dv.items(): v[k] = v[k] + d
    v["axis"] = "pitch"
    TR = os.environ.get("TRIM")
    if TR: v.update(json.loads(TR))
    P = None
    if os.environ.get("ACTIVE"):
        os.environ["PROG"] = "C"
        from seqctl import Policy
        T = json.load(open("seqmapsC_hop.json" if (pre is not None and not TR) else "seqmapsC.json")), json.load(open("seq_nominalC.json"))["target"]
        if os.environ.get("D2T"): T[1]["D2"] = [float(os.environ["D2T"])]
        P = Policy(T[0], T[1], active=tuple(a for a in os.environ["ACTIVE"].split(",") if not (pre is not None and a == "D0" and not TR)))  # D0's map is for set starts
    r = Seq(v).go(P, float(os.environ.get("TAFTER", "6")), pre=pre, hand=os.environ.get("HAND", "td5"))
    lo = lambda k, i: round(float(r[k][i]), 3) if k in r else None
    return name, s60, r.get("fail"), lo("lo2", 1), lo("td3", 0), lo("lo4", 1), lo("td5", 2), round(r.get("survived", 0), 2), r.get("flip_deg") and round(r["flip_deg"], 1), r.get("hops", [])[-3:]
CASES = [("nominal", {}, 0.05, None)] + [(f"{k} {s:+g}", {k: s}, 0.05, None) for k, ss in (("th0", (-1, -0.5, 0.5, 1)), ("w0", (-10, -5, 5, 10)), ("vz0", (-0.05, -0.03, 0.03, 0.05)), ("vh0", (-0.05, 0.05))) for s in ss] \
    + [("motor -12%", {}, 0.056, None), ("motor +12%", {}, 0.044, None)] + [(f"from hopping {p}s", {}, 0.05, p) for p in (1.6, 2.0, 2.4)]
if __name__ == "__main__":
    with Pool(4) as p: R = p.map(job, CASES)
    for row in R: print(*row)
    print("OK", sum(r[2] is None for r in R), "/", len(R))
