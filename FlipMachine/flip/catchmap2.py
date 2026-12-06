"""Cubic catch model (along the bows) from catch_rows.pkl: [S, lean, a] at liftoff from the touchdown
[lean, a, a_rate, S_td] and the sweep D; written into a params json as catch_poly."""
import sys, json, pickle, numpy as np
R = pickle.load(open("catch_rows.pkl", "rb"))
X = np.array([[r[0][0][0], r[0][1][0], r[0][3][0], r[0][4][0], r[1][0]] for r in R]); Y = np.array([[r[1][2], r[1][6], r[1][8]] for r in R])
ok = (np.abs(Y[:, 1]) < 40) & (np.abs(Y[:, 2]) < 60); X, Y = X[ok], Y[ok]
mu, sd = X.mean(0), X.std(0)
def feats(Z):
    n = Z.shape[1]; F = [np.ones(len(Z))] + [Z[:, i] for i in range(n)]
    F += [Z[:, i] * Z[:, j] for i in range(n) for j in range(i, n)]
    F += [Z[:, i] * Z[:, j] * Z[:, k] for i in range(n) for j in range(i, n) for k in range(j, n)]
    return np.array(F).T
F = feats((X - mu) / sd); W = np.linalg.solve(F.T @ F + 1e-3 * np.eye(F.shape[1]), F.T @ Y)
print("rows", len(X), "rms S lean a", np.sqrt(((F @ W - Y) ** 2).mean(0)).round(2))
P = dict(mu=mu.tolist(), sd=sd.tolist(), W=W.tolist(), note="cubic catch model (experiments/flip/catchmap2.py): inputs lean, a, a_rate, S_td, D (along); outputs S, lean, a at liftoff")
if len(sys.argv) > 1:
    p = json.load(open(sys.argv[1])); p["catch_poly"] = P; json.dump(p, open(sys.argv[1], "w"), indent=1); print("written")
