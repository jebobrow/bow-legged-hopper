import os, sys, json, numpy as np, pickle
os.environ.setdefault("S60", "0.08" if os.environ.get("PROG", "A") == "A" else "0.05")
from multiprocessing import Pool
from seq import run, NOMINAL, SUF, PROG, motor_rng
from seqfit import DEC, OUT, NOISE, START_R
from seqctl import Policy, fit
NOM = json.load(open("seq_nominal" + SUF + ".json"))
def job(args):
    seed, noise_scale = args
    rng = np.random.default_rng(seed + 10000); s = rng.uniform(0, 1); motor_rng(np.random.default_rng(seed + 20555))
    R0 = START_R
    start = dict(th0=NOMINAL["th0"] + s * rng.uniform(-R0[0], R0[0]), w0=NOMINAL["w0"] + s * rng.uniform(-R0[1], R0[1]),
                 vz0=NOMINAL["vz0"] + s * rng.uniform(-R0[2], R0[2]), vh0=NOMINAL["vh0"] + s * rng.uniform(-R0[3], R0[3]))
    P = Policy(json.load(open("seqmaps" + SUF + ".json")), NOM["target"], active=tuple(os.environ.get("ACTIVE", "D0,D1,D2,D3,D4").split(",")))
    nz = {k: rng.uniform(-1, 1) * NOISE[k] * noise_scale * rng.uniform(0, 1) * (0.3 if k in ('b0','c1','wind0','b1','c2','wind1','e') else 1.0) for k in NOISE}
    if PROG == 'A': nz['e'] = 0.0
    class pol:
        def flip_law(self, x, r): return P.flip_law(x, r)
        def __call__(self, name, x, r): return polf(name, x, r)
    def polf(name, x, r):
        u = P(name, x, r) or {k: NOMINAL[k] for k in DEC[name]}
        return {k: u.get(k, NOMINAL[k]) + nz[k] for k in DEC[name]}
    r = run(start, pol(), T_after=0.0)
    rows = []
    for name, (x, uu) in r["dec"].items():
        y = r.get(OUT[name])
        if y is not None: rows.append((name, x, np.array([uu[k] for k in DEC[name]]), y))
    return rows
if __name__ == "__main__":
    n = int(sys.argv[1]); ns = float(sys.argv[2])
    with Pool(4) as p: R = sum(p.map(job, [(i + int(sys.argv[3]) * 100000, ns) for i in range(n)]), [])
    old = pickle.load(open("seqfit_rows" + SUF + ".pkl", "rb")); R = old + R
    pickle.dump(R, open("seqfit_rows" + SUF + ".pkl", "wb"))
    for name in DEC: print(name, sum(1 for r in R if r[0] == name))
    M = fit(R); json.dump(M, open("seqmaps" + SUF + ".json", "w"))
    for k, v in M.items(): print(k, v["n"], np.round(v["rms"], 4))
