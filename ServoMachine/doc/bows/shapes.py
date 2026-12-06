# Bow shapes at rest and at the bottom of a hop -> shapes.npz. Run: python doc/bows/shapes.py
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, ROOT); os.chdir(ROOT)  # ROOT = ServoMachine folder
import numpy as np, mujoco
from config.robot import INCH_TO_M, load_config
from control.cm_placement import CMPlacement, load_cm_params
from control.string_pump import StringPump, WithString
from model.builder import build_xml, segment_angles
from sim.drop_test import DropTest
cfg = load_config(); m = mujoco.MjModel.from_xml_string(build_xml(cfg, dt=2e-4, string=True))
P = load_cm_params(); P["v_des_m_s"] = [0, 0]
k = CMPlacement(m, cfg, P); pump = StringPump(m, cfg); ctl = WithString(k, pump)
up, foot = m.body("upper").id, m.body("foot").id
n = cfg.bows.segments
ids = {bn: [m.body(f"{bn}_{i}").id for i in range(n)] for bn in ("bow_left", "bow_right")}
adr = {bn: [m.joint(f"{bn}_j{i}").qposadr[0] for i in range(n)] for bn in ids}
rel = {}; ls = None
for side, bn in ((-1, "bow_left"), (1, "bow_right")):
    nodes = cfg.geometry.nodes(side, n); ang, L = segment_angles(nodes); rel[bn] = np.r_[0.0, np.diff(ang)]; ls = np.mean(L)
class C:
    def __call__(self, d): ctl(d)
    def reset(self): ctl.reset()
t = DropTest(m, cfg, C()); t.reset(9 * INCH_TO_M, (0.5, 0))
def shape(d):
    R = d.xmat[up].reshape(3, 3); o = d.xpos[up]
    S = {}
    for bn in ids:
        pts = [R.T @ (d.xpos[b] - o) for b in ids[bn]] + [R.T @ (d.xpos[foot] - o)]
        S[bn] = np.array(pts)[:, [0, 2]]
    return S
mujoco.mj_forward(t.model, t.data)
rest = shape(t.data); best = None; Lmin = 1e9; kap = None; F = []
for i in range(int(4.0 / 2e-4)):
    t.step()
    d = t.data
    if d.time < 1.5: continue
    Lf = np.linalg.norm(d.xpos[foot] - d.xpos[up])
    if i % 10 == 0: F.append((d.time, Lf))
    if Lf < Lmin:
        Lmin = Lf; best = shape(d); kap = {bn: (rel[bn] + d.qpos[adr[bn]]) / ls for bn in ids}
kap_rest = {bn: rel[bn] / ls for bn in ids}
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "shapes.npz"), rest_l=rest["bow_left"], rest_r=rest["bow_right"], comp_l=best["bow_left"], comp_r=best["bow_right"],
         kap_l=kap["bow_left"], kap_r=kap["bow_right"], kap0=kap_rest["bow_left"], ls=ls, Lmin=Lmin, F=np.array(F))
print("leg length rest", np.linalg.norm(rest['bow_left'][-1]), "min", Lmin, "seg", ls)
print("kap comp L", np.round(kap["bow_left"], 2)); print("kap rest", np.round(kap_rest["bow_left"], 2))
