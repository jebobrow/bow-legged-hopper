"""Fit the stance leg model the real-sensor estimator uses (foot position in the block frame against the
block-frame specific force the accelerometer reads), and save it in config/leg_table.json "stance_fit".

    python -m scripts.fit_leg_model            # fit and print
    python -m scripts.fit_leg_model --write    # also save it

Redo it after any change to the leg (strips, bulge, span), the string or the masses.  It runs closed-loop
hopping with exact sensing (in place, travel, a hard drop, pushes), logs every 1 ms in stance (stance found
from the accelerometer, 2 g / 0.5 g, as on the robot) and least-squares fits
    z = c0 + c1 g + c2 g^2 + c3 g^3,   x = d0 + d1 gx + d2 gx gz     (g = specific force in g, block frame).
On the real robot the same fit can be made from a bench rig (foot position vs load) or from motion capture.
"""
import argparse, json
from multiprocessing import Pool
import numpy as np, mujoco
from config.robot import INCH_TO_M, load_config
from control.cm_placement import CMPlacement, load_cm_params
from control.string_pump import StringPump, WithString
from control.robot_estimator import LEG_TABLE_PATH
from model.builder import build_xml
from sim.drop_test import DropTest

G = 9.81
CASES = [  # drop (in), lean (deg), speed (in/s), duration (s), pushes [(t, axis, N*s)]
    (9.0, (2, 0), (0, 0), 8.0, []), (9.0, (2, 0), (10, 0), 10.0, []), (6.0, (-3, 3), (-7, 7), 10.0, []),
    (12.0, (6, 6), (0, 0), 8.0, []), (9.0, (0, 0), (0, 0), 12.0, [(3.0, 0, 0.12), (5.0, 1, -0.08), (7.0, 0, -0.1), (9.0, 1, 0.08)]),
]


def run(case, dt=2e-4):
    drop, lean, speed, dur, pushes = case
    cfg = load_config(); m = mujoco.MjModel.from_xml_string(build_xml(cfg, dt=dt, string=True))
    P = load_cm_params(); P["v_des_m_s"] = list(np.array(speed) * INCH_TO_M)
    k = CMPlacement(m, cfg, P); pump = StringPump(m, cfg); ctl = WithString(k, pump)
    up, foot = m.body("upper").id, m.body("foot").id
    acc = int(m.sensor_adr[m.sensor("imu_acc").id]); site = m.site("imu").id
    class C:
        def __call__(self, d):
            f = np.zeros(3)
            for t0, ax, J in pushes:
                if t0 <= d.time < t0 + 0.01: f[ax] += J / 0.01
            d.xfrc_applied[up, :3] = f
            ctl(d)
        def reset(self): ctl.reset()
    t = DropTest(m, cfg, C()); t.reset(drop * INCH_TO_M, lean)
    every = int(round(1e-3 / dt)); rows = []; stance = False
    for i in range(int(round(dur / dt))):
        t.step()
        if t.fall_time is not None: break
        if i % every or t.data.time < 1.0: continue
        d = t.data
        R = d.xmat[up].reshape(3, 3); Rs = d.site_xmat[site].reshape(3, 3)
        f_b = R.T @ (Rs @ d.sensordata[acc:acc + 3]) / G  # specific force in the block frame, g
        fz_w = (Rs @ d.sensordata[acc:acc + 3])[2] / G
        stance = (fz_w > 2.0) if not stance else (fz_w > 0.5)
        if stance: rows.append([*f_b, *(R.T @ (d.xpos[foot] - d.xpos[up]))])
    return np.array(rows).reshape(-1, 6)


def fit(rows):
    g, foot = rows[:, :3], rows[:, 3:]
    Xz = np.column_stack([np.ones(len(g)), g[:, 2], g[:, 2] ** 2, g[:, 2] ** 3])
    Xx = np.column_stack([np.ones(len(g)), g[:, 0], g[:, 0] * g[:, 2]])
    cz = np.linalg.lstsq(Xz, foot[:, 2], rcond=None)[0]; cx = np.linalg.lstsq(Xx, foot[:, 0], rcond=None)[0]
    return cz, cx, np.sqrt(np.mean((Xz @ cz - foot[:, 2]) ** 2)), np.sqrt(np.mean((Xx @ cx - foot[:, 0]) ** 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--write", action="store_true"); a = ap.parse_args()
    with Pool(4) as p: rows = np.vstack(p.map(run, CASES))
    cz, cx, ez, ex = fit(rows)
    print(f"{len(rows)} stance samples\n  leg_z {np.round(cz, 7).tolist()}  rms {ez * 1000:.2f} mm\n  leg_x {np.round(cx, 7).tolist()}  rms {ex * 1000:.2f} mm")
    if a.write:
        T = json.load(open(LEG_TABLE_PATH))
        T["stance_fit"] = dict(leg_z=[round(float(v), 7) for v in cz], leg_x=[round(float(v), 7) for v in cx],
                               note="Stance leg model from scripts/fit_leg_model.py: foot (m, block frame) z = leg_z . [1, g, g^2, g^3], "
                                    "x = leg_x . [1, gx, gx gz], g = block-frame specific force (g).  Used by control/robot_estimator.py.")
        json.dump(T, open(LEG_TABLE_PATH, "w"), indent=1)
        print("written to", LEG_TABLE_PATH)
