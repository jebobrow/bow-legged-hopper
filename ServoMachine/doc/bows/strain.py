# Bow curvature and strain from the sim. Run: python doc/bows/strain.py (from the ServoMachine folder)
import sys, os, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, ROOT); os.chdir(ROOT)  # ROOT = ServoMachine folder
import numpy as np, mujoco
from multiprocessing import Pool
from config.robot import INCH_TO_M, load_config
from control.cm_placement import CMPlacement, load_cm_params
from control.string_pump import StringPump, WithString
from model.builder import build_xml, segment_angles
from sim.drop_test import DropTest
CASES = {"in place 9 in": (9.0, (2, 0), (0, 0), 8.0, []),
         "travel 10 in/s": (9.0, (2, 0), (10, 0), 10.0, []),
         "hard 12 in drop, 6/6 deg lean": (12.0, (6, 6), (0, 0), 6.0, []),
         "pushes": (9.0, (0, 0), (0, 0), 10.0, [(3.0, 0, 0.15), (5.0, 1, -0.1), (7.0, 0, -0.12)])}
def run(name):
    drop, lean, speed, dur, pushes = CASES[name]
    cfg = load_config(); m = mujoco.MjModel.from_xml_string(build_xml(cfg, dt=2e-4, string=True))
    P = load_cm_params(); P["v_des_m_s"] = list(np.array(speed) * INCH_TO_M)
    k = CMPlacement(m, cfg, P); pump = StringPump(m, cfg); ctl = WithString(k, pump); up = m.body("upper").id
    out = {}
    for side, bn in ((-1, "bow_left"), (1, "bow_right")):
        nodes = cfg.geometry.nodes(side, cfg.bows.segments); ang, L = segment_angles(nodes)
        rel = np.r_[np.nan, np.diff(ang)]; out[bn] = (rel, np.mean(L), [m.joint(f"{bn}_j{i}").qposadr[0] for i in range(cfg.bows.segments)])
    class C:
        def __call__(self, d):
            f = np.zeros(3)
            for t0, ax, J in pushes:
                if t0 <= d.time < t0 + 0.01: f[ax] += J / 0.01
            d.xfrc_applied[up, :3] = f; ctl(d)
        def reset(self): ctl.reset()
    t = DropTest(m, cfg, C()); t.reset(drop * INCH_TO_M, lean)
    kmax = {bn: np.zeros(cfg.bows.segments) for bn in out}; kmin = {bn: np.full(cfg.bows.segments, 1e9) for bn in out}
    for i in range(int(dur / 2e-4)):
        t.step()
        if t.fall_time is not None: break
        if i % 5: continue
        for bn, (rel, ls, adr) in out.items():
            q = t.data.qpos[adr]
            kap = (np.nan_to_num(rel) + q) / ls  # interior hinges: total curvature (1/m), signed
            kmax[bn] = np.maximum(kmax[bn], np.abs(kap)); 
    R = 1 / (np.nanmean(np.abs(out["bow_left"][0][1:])) / out["bow_left"][1])
    res = {bn: np.round(kmax[bn][1:], 2).tolist() for bn in kmax}
    return name, t.fall_time, 1 / R, res, float(cfg.bows.thickness_m)
if __name__ == "__main__":
    with Pool(4) as p: R = p.map(run, list(CASES))
    for name, fall, k0, res, th in R:
        allk = np.r_[res["bow_left"], res["bow_right"]]
        kk = allk.max(); where = int(np.argmax(res["bow_left"] if max(res["bow_left"]) >= max(res["bow_right"]) else res["bow_right"])) + 1
        print(f"{name:32s} fell={fall}  built k0 {k0:.2f} 1/m (R {1/k0/0.0254:.1f} in)  max k {kk:.2f} 1/m at hinge {where}/15  -> strain at t=0.040 in {kk*th/2*100:.3f}%   profile L {res['bow_left']}")
