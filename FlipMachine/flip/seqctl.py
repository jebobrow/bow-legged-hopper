"""Linear per-phase maps (fitted on perturbed runs, seqfit.py) and the closed-loop policy."""
import os, json, pickle, numpy as np
from seqfit import DEC, OUT
from seq import NOMINAL, SUF, PROG
SCALE_Y = np.array([2.0, 0.006, 0.06, 0.06])  # deg, N*m*s, m/s, m/s: what counts as 1 unit of error
YIDX = {"D0": [0, 1, 2, 3], "D1": [0, 1, 2, 3], "D2": [0], "D3": [0, 1, 2, 3], "D4": [0, 1, 2, 3]}

def fit(rows, ridge=1e-6):
    maps = {}
    for name in DEC:
        R = [r for r in rows if r[0] == name]
        if len(R) < 12: continue
        X = np.array([np.r_[r[1], r[2], 1.0] for r in R]); Y = np.array([r[3][YIDX[name]] for r in R])
        keep = np.ones(len(R), bool)
        for it in range(4):  # trim outliers (bounces, bad landings): rows far off the fit on any output
            W = np.linalg.solve(X[keep].T @ X[keep] + ridge * np.eye(X.shape[1]), X[keep].T @ Y[keep])
            res = Y - X @ W; mad = np.median(np.abs(res[keep]), 0) + 1e-9
            keep = (np.abs(res) < 4 * 1.4826 * mad).all(1)
        res = res[keep]
        maps[name] = dict(W=W.tolist(), nx=len(R[0][1]), nu=len(R[0][2]), rms=np.sqrt((res**2).mean(0)).tolist(), n=len(R))
    return maps

class Policy:
    def __init__(self, maps, target, lam=0.02, active=("D0", "D1", "D2", "D3", "D4"), clip=None):
        self.maps = {k: {**v, "W": np.array(v["W"])} for k, v in maps.items()}; self.target = target; self.lam = lam
        self.active = active; self.clip = clip or {"b0": 29, "b1": 29, "c1": 29, "c2": 29, "b3": 29, "c3": 40, "c4": 29, "wind0": 80, "wind1": 80, "wind3": 80, "wind4": 80}
        self.lo = {"wind0": 0, "wind1": 0, "wind3": 0, "wind4": 0}
    TAB = None
    def flip_law(self, x, run):
        """Arm angle at touchdown 3 that lands the body at the target tilt: th_td = th + L t_r / J - (G(a_td) - G(a)),
        G(a) = integral of h/J over the arm angle (pitchtab.py)."""
        if "D2" not in self.active or PROG != "A": return {}  # program C: D2 is a fitted map, decided once
        if Policy.TAB is None:
            t = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pitchtab.npy"))
            b = t[t[:, 0] < 360.0 - 1e-6]  # J and h repeat every arm turn: tile the table to +-3 turns
            t = np.vstack([np.c_[b[:, 0] + o, b[:, 1:]] for o in (-720.0, 0.0, 720.0)])
            a = t[:, 0]; g = np.r_[0, np.cumsum(0.5 * (t[1:, 2] / t[1:, 1] + t[:-1, 2] / t[:-1, 1]) * np.diff(np.radians(a)))]
            Policy.TAB = (a, np.degrees(g), float(t[:, 1].mean()))
        a_tab, g_tab, J = Policy.TAB
        th, L, _, _, a, tr = x[:6]
        th_free = th + np.degrees(L * tr / J)
        need = th_free - self.target["D2"][0] - getattr(self, "flip_bias", float(os.environ.get("FLIPBIAS", "28.5")))  # 20.4: the foot lands before the CM is back at its liftoff height; body turn the arm must take away (deg): G(a_td) - G(a)
        g_td = np.interp(a, a_tab, g_tab) + need
        a_td = float(np.interp(g_td, g_tab[::-1], a_tab[::-1]) if g_tab[-1] < g_tab[0] else np.interp(g_td, g_tab, a_tab))
        return {"e": a_td}

    def __call__(self, name, x, run):
        if name == "D2" and "D2" in self.active and PROG == "A": return self.flip_law(x, run)
        if name not in self.active or name not in self.maps: return {}
        M = self.maps[name]; W = M["W"]; nx, nu = M["nx"], M["nu"]
        keys = DEC[name]; u0 = np.array([NOMINAL[k] for k in keys])
        base = np.r_[x[:nx], u0, 1.0] @ W  # maps fitted without the arm-rate input use the first 6 state entries          # prediction with nominal settings
        Bu = W[nx:nx + nu]                    # d y / d u
        idx = YIDX[name]; sc = SCALE_Y[idx]
        err = (np.array(self.target[name]) - base) / sc
        B = Bu / sc
        uscale = np.array([40.0 if k == "e" else 5.0 for k in keys])  # penalize settings changes per this many deg
        A = B * uscale[:, None]
        z = np.linalg.solve(A @ A.T + self.lam * np.eye(nu), A @ err)
        du = z * uscale
        out = {}
        for k, val in zip(keys, u0 + du):
            if k in self.clip: val = float(np.clip(val, self.lo.get(k, -self.clip[k]), self.clip[k]))
            out[k] = float(val)
        return out
