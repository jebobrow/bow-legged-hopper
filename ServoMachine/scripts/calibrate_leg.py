"""Leg shape in flight against the string horn angle, for the robot's own estimator.

In flight the robot is in free fall, so the leg carries no load but the string.
For each horn angle this settles the model with gravity off and records, in the
body frame, where the foot is and where the CM of everything but the arm is.
On the real robot the same table comes from the CAD model or from measuring
the leg (hang the robot by its block, wind the horn, measure the foot).

Writes config/leg_table.json.  Run: python -m scripts.calibrate_leg
"""
import json
import math

import mujoco
import numpy as np

from config.robot import PROJECT_ROOT, load_config
from model.builder import build_xml


def main():
    cfg = load_config()
    m = mujoco.MjModel.from_xml_string(build_xml(cfg, dt=2e-4))
    m.opt.gravity[:] = 0.0
    d = mujoco.MjData(m)
    up, gim, foot = m.body("upper").id, m.body("gimbal").id, m.body("foot").id
    ten = m.tendon("string").id
    rest = cfg.string_rest_length()
    r = cfg.string.horn_radius_m
    M, m_arm = m.body_subtreemass[up], m.body_subtreemass[gim]
    rows = []
    for deg in range(0, 95, 5):
        mujoco.mj_resetData(m, d)
        m.tendon_range[ten, 1] = rest - 2.0 * r * math.sin(math.radians(deg))
        fb, cb = [], []
        for i in range(int(0.8 / m.opt.timestep)):
            mujoco.mj_step(m, d)
            if i * m.opt.timestep > 0.6:
                R = d.xmat[up].reshape(3, 3); o = d.xpos[up]
                fb.append(R.T @ (d.xpos[foot] - o))
                all_b = R.T @ (d.subtree_com[up] - o); arm_b = R.T @ (d.subtree_com[gim] - o)
                cb.append((M * all_b - m_arm * arm_b) / (M - m_arm))
        rows.append(dict(horn_deg=deg, foot_b=np.mean(fb, 0).round(6).tolist(), rest_cm_b=np.mean(cb, 0).round(6).tolist(),
                         settle_mm=float(np.ptp(np.array(fb)[:, 2]) * 1000)))
        print(deg, rows[-1]["foot_b"], "settled within %.3f mm" % rows[-1]["settle_mm"])
    out = PROJECT_ROOT / "config" / "leg_table.json"
    json.dump(dict(note="Flight leg shape vs string horn angle (scripts/calibrate_leg.py): foot and the CM of all but the arm, "
                        "upper-body frame, m. Used by control/robot_estimator.py.", rows=rows), open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
