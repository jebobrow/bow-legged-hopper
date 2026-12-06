import os, sys, json, numpy as np, pickle
os.environ.setdefault("S60", "0.08" if os.environ.get("PROG", "A") == "A" else "0.05")
from multiprocessing import Pool
from seq import run, NOMINAL, SUF, PROG, motor_rng
DEC = {"D0": ["b0", "c1", "wind0"], "D1": ["b1", "c2", "wind1"], "D2": ["e"], "D3": ["c3", "wind3"], "D4": ["b3", "c4", "wind4"]}
OUT = {"D0": "lo1", "D1": "lo2", "D2": "td3", "D3": "lo3", "D4": "lo4"}
NOISE = {"b0": 4, "c1": 5, "wind0": 8, "b1": 4, "c2": 5, "wind1": 8, "e": 40 if PROG == "A" else 12, "c3": 8, "wind3": 12, "b3": 6, "c4": 8, "wind4": 12}
START_R = (2, 20, 0.1, 0.1) if PROG == "A" else (1, 10, 0.05, 0.05)  # start errors sampled: tilt deg, spin deg/s, vz, v along

def job(seed):
    rng = np.random.default_rng(seed); s = rng.uniform(0, 1); motor_rng(np.random.default_rng(seed + 555))
    R0 = START_R
    start = dict(th0=NOMINAL["th0"] + s * rng.uniform(-R0[0], R0[0]), w0=NOMINAL["w0"] + s * rng.uniform(-R0[1], R0[1]),
                 vz0=NOMINAL["vz0"] + s * rng.uniform(-R0[2], R0[2]), vh0=NOMINAL["vh0"] + s * rng.uniform(-R0[3], R0[3]))
    u = {k: NOMINAL[k] + rng.uniform(-1, 1) * NOISE[k] * rng.uniform(0, 1) for k in NOISE}
    def pol(name, x, r): return {k: u[k] for k in DEC[name]}
    r = run(start, pol, T_after=0.0)
    rows = []
    for name, (x, uu) in r["dec"].items():
        y = r.get(OUT[name])
        if y is not None: rows.append((name, x, np.array([uu[k] for k in DEC[name]]), y))
    return rows

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    with Pool(4) as p: R = sum(p.map(job, range(n)), [])
    pickle.dump(R, open("seqfit_rows" + SUF + ".pkl", "wb"))
    for name in DEC: print(name, sum(1 for r in R if r[0] == name))
