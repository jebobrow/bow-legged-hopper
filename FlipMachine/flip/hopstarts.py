"""Flip from CM hopping with the hop height target off (pre_hop_in) and different start times."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
def job(c):
    pre, hin = c
    from seq import Seq, NOMINAL
    from seqctl import Policy
    v = dict(NOMINAL, axis="pitch", pre_hop_in=hin)
    TR = os.environ.get("TRIM")
    if TR: v.update(json.loads(TR))
    T = json.load(open(os.environ.get("MAPS", "seqmapsC_hop.json"))), json.load(open("seq_nominalC.json"))["target"]
    if os.environ.get("D2T"): T[1]["D2"] = [float(os.environ["D2T"])]
    act = ("D1", "D2")
    r = Seq(v).go(Policy(T[0], T[1], active=act), 5.0, pre=pre, hand="td3")
    st = r.get("start"); 
    return pre, hin, r.get("fail"), None if st is None else round(float(st[3]), 3), r.get("flip_deg") and round(r["flip_deg"], 1), round(r.get("survived", 0), 2)
if __name__ == "__main__":
    C = [(p, h) for h in (9.0, 9.5, 10.0, 10.5, 11.0) for p in (1.6, 2.0, 2.4, 2.8)]
    with Pool(4) as p: R = p.map(job, C)
    for r in R: print(*r)
    print("OK", sum(r[2] is None for r in R), "/", len(R))
