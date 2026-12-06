"""Rows for the D1/D2 maps from starts out of normal CM hopping (program C): closed-loop D1 D2 + noise."""
import os, sys, json, pickle, numpy as np
os.environ["PROG"] = "C"; os.environ.setdefault("S60", "0.05")
from multiprocessing import Pool
from seq import Seq, NOMINAL, motor_rng
from seqfit import DEC, OUT
from seqctl import Policy, fit
def job(seed):
    rng = np.random.default_rng(seed + 77000); motor_rng(np.random.default_rng(seed + 77555))
    T = json.load(open("seq_nominalC.json"))["target"]
    P = Policy(json.load(open("seqmapsC.json")), T, active=("D1", "D2"))
    nz = {"b1": rng.uniform(-2, 2), "c2": rng.uniform(-2, 2), "wind1": rng.uniform(-4, 4), "e": rng.uniform(-12, 12)}
    def pol(name, x, r):
        u = P(name, x, r) or {k: NOMINAL[k] for k in DEC[name]}
        return {k: u.get(k, NOMINAL[k]) + nz.get(k, 0.0) for k in DEC[name]}
    r = Seq(dict(NOMINAL, axis="pitch")).go(pol, 0.0, hand="td3", pre=1.6 + rng.uniform(0, 1.0))
    return [(name, x, np.array([uu[k] for k in DEC[name]]), r[OUT[name]]) for name, (x, uu) in r["dec"].items() if name in ("D1", "D2") and OUT[name] in r]
if __name__ == "__main__":
    with Pool(4) as p: R = sum(p.map(job, range(int(sys.argv[1]))), [])
    old = pickle.load(open("seqfit_rowsC.pkl", "rb")); pickle.dump(old + R, open("seqfit_rowsC.pkl", "wb"))
    M = fit(old + R); json.dump(M, open("seqmapsC.json", "w"))
    for k, v in M.items(): print(k, v["n"], np.round(v["rms"], 4))
