"""Pitch-plane inertia tables of the flip robot vs arm angle (bows rigid): L = J(a) th_dot + h(a) a_dot about the CM."""
import os, json, numpy as np, mujoco
from flip2 import build
def tables(step=5):
    cfg, m = build({}); d = mujoco.MjData(m)
    q = m.joint("arm").qposadr[0]; qa = m.joint("arm").dofadr[0]; r0 = m.joint("root").dofadr[0]
    out = []
    for a in np.arange(-360, 361, step):
        mujoco.mj_resetData(m, d); d.qpos[2] = 1.0; d.qpos[q] = np.radians(a); mujoco.mj_forward(m, d)
        from model.builder import full_mass_matrix; M = full_mass_matrix(m, d)
        idx = [r0, r0 + 1, r0 + 2, r0 + 4, qa]  # translations, pitch, arm
        S = M[np.ix_(idx, idx)]; T = S[:3, :3]; C = S[:3, 3:]; E = S[3:, 3:] - C.T @ np.linalg.solve(T, C)
        out.append((a, E[0, 0], E[0, 1]))
    return np.array(out)
if __name__ == "__main__":
    t = tables(); np.save("pitchtab.npy", t)
    a = np.radians(t[:, 0]); rate = -t[:, 2] / t[:, 1]
    i0 = np.argmin(np.abs(t[:, 0])); i1 = np.argmin(np.abs(t[:, 0] - 360))
    print("J range", t[:, 1].min(), t[:, 1].max(), " body turn per arm turn", np.degrees(np.trapezoid(rate[i0:i1 + 1], a[i0:i1 + 1])))
