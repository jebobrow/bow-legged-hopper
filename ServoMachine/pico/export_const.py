#!/usr/bin/env python3
"""Write pico/hopper_const.py: every number the Pico controller needs, taken from the robot model and the
config files (run on the PC with the sim installed, then copy hopper_const.py to the Pico with hopctl.py).

    python -m pico.export_const          (from the ServoMachine folder)

Redo it after any change to robot.json, cm_placement_params.json, string_pump.json or leg_table.json.
"""

from __future__ import annotations

import json
import os
import pprint
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import numpy as np

from config.robot import PROJECT_ROOT, load_config
from control.cm_placement import arm_cm_shift, load_cm_params
from control.measure import tail_effectiveness
from control.robot_estimator import LEG_TABLE_PATH, RECOMMENDED_IMU
from control.string_pump import load_pump_params
from model.builder import arm_flight_inertia, build_xml

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hopper_const.py")


def _imu_default(name):
    import inspect
    from control.robot_estimator import stance_leg_model
    fit = stance_leg_model()
    if name in fit: return fit[name]
    from control.imu_estimator import ImuEstimator
    return inspect.signature(ImuEstimator.__init__).parameters[name].default


def build(cfg=None, params=None):
    cfg = cfg or load_config()
    m = mujoco.MjModel.from_xml_string(build_xml(cfg, string=True))
    P = dict(params or load_cm_params())
    pump = load_pump_params()
    up, gim, arm, foot = (m.body(n).id for n in ("upper", "gimbal", "arm", "foot"))
    for b in (gim, arm):
        assert np.allclose(m.body_quat[b], [1, 0, 0, 0]) and np.allclose(m.body_pos[b], 0), "gimbal/arm frames moved"
    a_act, r_act = m.actuator("arm_servo").id, m.actuator("roll_servo").id
    kp = float(m.actuator_gainprm[a_act, 0])
    kv = float(-m.actuator_biasprm[a_act, 2])
    i_eff = arm_flight_inertia(m)
    names = [m.body(i).name for i in range(m.nbody)]
    m_bows = sum(float(m.body_mass[i]) for i, nm in enumerate(names) if nm.startswith("bow_"))
    m_total = float(m.body_subtreemass[up])
    l_arm = float(-m.body_ipos[arm][2])  # arm hinge to arm CM (hangs along -z)
    m_armbody = float(m.body_mass[arm])
    I_arm_hinge = float(m.body_inertia[arm][1] + m_armbody * l_arm ** 2)
    table = json.load(open(LEG_TABLE_PATH))["rows"]
    sm = {k: [list(map(float, r)) for r in v] for k, v in P["stance_map"].items() if not k.endswith("note")}
    imu = dict(RECOMMENDED_IMU)
    C = dict(
        # --- robot (from the model) ---
        m_total=m_total,
        m_arm=float(m.body_subtreemass[gim]),  # gimbal + arm
        m_arm_body=m_armbody,
        l_arm=l_arm,
        leg_share=(0.5 * m_bows + float(m.body_mass[foot])) / m_total,
        site_b=list(map(float, m.site_pos[m.site("imu").id])),
        eps=float(np.mean(tail_effectiveness(m))),
        c_a=float(arm_cm_shift(m)),
        # gimbal servos, as in the model: PD (N*m/rad, N*m*s/rad), joint inertias (kg*m^2, armature included)
        servo_kp=kp, servo_kv=kv,
        servo_stall_nm=float(cfg.arm.servo_stall_nm),
        servo_no_load=float(np.radians(60.0) / cfg.arm.servo_s_per_60deg),
        servo_frame_s=float(cfg.arm.servo_frame_s), servo_delay_s=float(cfg.arm.servo_delay_s),
        I_arm=I_arm_hinge + float(m.dof_armature[m.joint("arm").dofadr[0]]),
        I_roll=I_arm_hinge + float(m.body_inertia[gim][0]) + float(m.dof_armature[m.joint("roll").dofadr[0]]),
        # the arm servo seen from the free body in flight (for the path's servo inverse)
        servo_wn=float(np.sqrt(kp / i_eff)), servo_zeta=float(kv / (2.0 * np.sqrt(kp * i_eff))),
        foot_radius=float(cfg.foot.radius_m),
        horn_speed=float(np.radians(60.0) / cfg.string.servo_s_per_60deg),
        max_horn=float(cfg.string.max_horn_rad),
        # leg shape: table against the string horn angle (flight), fitted stance model (from the IMU reading)
        t_horn=[float(np.radians(r["horn_deg"])) for r in table],
        t_foot=[list(map(float, r["foot_b"])) for r in table],
        t_rest=[list(map(float, r["rest_cm_b"])) for r in table],
        leg_z=list(map(float, _imu_default("leg_z"))), leg_x=list(map(float, _imu_default("leg_x"))),
        # --- estimator settings ---
        imu=imu,
        # --- controller (config/cm_placement_params.json) ---
        rate_hz=float(P["rate_hz"]), decision_delay_s=float(P["decision_delay_s"]), freeze_s=float(P["freeze_s"]),
        speed_change_m_s2=float(P["speed_change_m_s2"]), speed_integral_per_hop=float(P["speed_integral_per_hop"]),
        max_speed_m_s=list(map(float, P["max_speed_m_s"])),
        arm_yaw_per_circulation=float(P.get("arm_yaw_per_circulation", 0.0)),
        stance_c_gain=float(P["stance_c_gain"]), max_stance_sweep_deg=float(P["max_stance_sweep_deg"]),
        map_speed_gain=float(P["map_speed_gain"]), max_arm_touchdown_deg=float(P["max_arm_touchdown_deg"]),
        body_inertia_kg_m2=float(P["body_inertia_kg_m2"]),
        servo_lead_s=float(P.get("servo_lead_s", cfg.arm.servo_delay_s + 0.5 * cfg.arm.servo_frame_s)),
        stance_map=sm,
        # --- string pump (config/string_pump.json) ---
        hop_height_m=float(pump["hop_height_in"]) * 0.0254,
        start_horn=float(np.radians(pump["start_horn_deg"])),
        pump_ki=float(np.radians(pump["ki_deg_per_in"]) / 0.0254),
        pump_kp=float(np.radians(pump["kp_deg_per_in"]) / 0.0254),
    )
    return C


def main():
    C = build()
    with open(OUT, "w") as f:
        f.write('"""Robot numbers for hopctl.py, written by pico/export_const.py from the sim model and config files.\n'
                'Do not edit by hand: change the config and run the export again."""\n\n')
        f.write("C = ")
        f.write(pprint.pformat(C, width=110, sort_dicts=False))
        f.write("\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
