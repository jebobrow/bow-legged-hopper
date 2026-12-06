"""Model and controller checks for the 3D hopper."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import numpy as np
import pytest

from config.robot import INCH_TO_M, POUND_TO_KG, load_config
from model.builder import build_xml


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_config_matches_workbench_numbers(cfg):
    assert cfg.pogo_height_m == pytest.approx(20.5 * INCH_TO_M)  # design B4: 18 in bow span
    assert cfg.upper.mass_kg == pytest.approx(1.0 * POUND_TO_KG)
    assert cfg.upper.size_m == pytest.approx(np.array([3.0, 3.0, 2.0]) * INCH_TO_M)
    assert cfg.geometry.span_m == pytest.approx(18.0 * INCH_TO_M)
    assert cfg.geometry.bulge_m == pytest.approx(4.0 * INCH_TO_M)
    assert cfg.bows.strips_per_bow == 2 and cfg.bows.width_m == pytest.approx(0.75 * INCH_TO_M)  # 2 x 3/8 in (2026-11-04)
    assert cfg.geometry.top_spread_m == pytest.approx(3.0 * INCH_TO_M)
    assert cfg.string.layout == "inplane"  # ServoMachine: FlipMachine's in-plane outriggers
    assert cfg.string.strut_root(1) == pytest.approx([1.5 * INCH_TO_M, 0.0, 0.0])
    assert cfg.string.strut_tip(1) == pytest.approx([3.9 * INCH_TO_M, 0.0, -7.0 * INCH_TO_M])
    old = load_config(overrides={"string": {"layout": "struts"}}).string  # the old struts across the bows
    assert old.strut_tip(1) == pytest.approx([0.0, (1.0 + 8.2 * 0.5) * INCH_TO_M, -8.2 * np.cos(np.radians(30)) * INCH_TO_M])


@pytest.mark.parametrize("spread_in", [0.0, 3.0])
def test_bow_arc_hits_both_ends(spread_in):
    cfg = load_config(overrides={"bows": {"top_spread_in": spread_in}})
    g = cfg.geometry
    for side in (-1, 1):
        nodes = g.nodes(side, cfg.bows.segments)
        assert nodes[0] == pytest.approx([side * 0.5 * spread_in * INCH_TO_M, 0.0], abs=1e-12)
        assert nodes[-1] == pytest.approx([0.0, -g.span_m], abs=1e-12)
        mid = nodes[len(nodes) // 2]
        chord_mid = 0.5 * (nodes[0] + nodes[-1])
        assert np.linalg.norm(mid - chord_mid) == pytest.approx(g.bulge_m, rel=1e-6)


@pytest.mark.parametrize("string", [True, False])
def test_unloaded_pose_and_mass(cfg, string):
    model = mujoco.MjModel.from_xml_string(build_xml(cfg, string=string))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    foot = data.body("foot").xpos
    assert foot[2] == pytest.approx(cfg.foot.radius_m, abs=1e-9)
    top = data.body("upper").xpos[2] + cfg.upper.size_m[2]
    assert top == pytest.approx(cfg.pogo_height_m, abs=1e-9)
    last = data.body(f"bow_right_{cfg.bows.segments - 1}")
    seg_end = last.xpos + last.xmat.reshape(3, 3)[:, 0] * cfg.geometry.segment_length_m
    assert np.linalg.norm(seg_end - foot) < 1e-4
    assert float(np.sum(model.body_mass)) == pytest.approx(cfg.total_mass_kg(string), rel=1e-4)  # segments are chords of the arc
    if string:  # just taut with the leg unloaded
        assert data.ten_length[0] == pytest.approx(cfg.string_rest_length(), rel=1e-9)


def test_gimbal_axes(cfg):
    """Roll swings the tip toward +-y, the arm hinge toward -x for a positive angle."""
    model = mujoco.MjModel.from_xml_string(build_xml(cfg))
    data = mujoco.MjData(model)
    tip = model.geom("arm_tip").id
    for joint, expect in (("arm", (-1, 0)), ("roll", (0, 1))):
        mujoco.mj_resetData(model, data)
        data.qpos[model.joint(joint).qposadr[0]] = np.radians(10)
        mujoco.mj_forward(model, data)
        rel = data.geom_xpos[tip] - data.body("upper").xpos
        assert np.sign(np.round(rel[:2], 4)).tolist() == list(expect)


def test_gimbal_on_bottom_face(cfg):
    """The arm hangs from the middle of the upper mass's bottom face (2026-10-29)."""
    model = mujoco.MjModel.from_xml_string(build_xml(cfg))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.body("gimbal").xpos == pytest.approx(data.body("upper").xpos, abs=1e-9)
    assert data.geom("arm_tip").xpos[2] == pytest.approx(data.body("upper").xpos[2] - cfg.arm.length_m, abs=1e-9)


def test_foot_has_twist_friction(cfg):
    model = mujoco.MjModel.from_xml_string(build_xml(cfg))
    foot = model.geom("foot_contact").id
    assert model.geom_condim[foot] == 4
    assert model.geom_friction[foot][1] == pytest.approx(cfg.foot.torsion_m)


def test_effectiveness(cfg):
    from control.measure import tail_effectiveness

    eps = tail_effectiveness(mujoco.MjModel.from_xml_string(build_xml(cfg)))
    assert eps == pytest.approx([0.568, 0.577], abs=0.02)  # design B4 (first bottom-mount design 0.684, 0.692; top face 0.76, 0.78)


def _drop(cfg, string, drop_in, lean, duration, controlled=True, speed_in_s=(0.0, 0.0)):
    from control.cm_placement import CMPlacement
    from control.string_pump import StringPump, WithString
    from sim.drop_test import DropTest

    model = mujoco.MjModel.from_xml_string(build_xml(cfg, string=string))
    controller = pump = None
    if controlled:
        controller = CMPlacement(model, cfg)
        controller.v_des = np.asarray(speed_in_s) * INCH_TO_M
        pump = StringPump(model, cfg) if string else None
        controller = WithString(controller, pump)
    test = DropTest(model, cfg, controller)
    log = test.run(drop_in * INCH_TO_M, duration, lean).arrays()
    return test, log, pump


def test_servos_held_still_falls_over(cfg):
    test, _, _ = _drop(cfg, False, 6.0, (2.0, 1.0), 3.0, controlled=False)
    assert test.fall_time is not None


@pytest.mark.parametrize("lean", [(2.0, 1.0), (-3.0, 3.0)])
def test_keeps_it_upright_without_string(cfg, lean):
    test, log, _ = _drop(cfg, False, 6.0, lean, 3.0)
    assert test.fall_time is None
    assert np.degrees(np.abs(log["lean"][-2000:]).max()) < 3.0


def test_hop_string_keeps_hops_high(cfg):
    test, _, pump = _drop(cfg, True, 9.0, (2.0, 1.0), 4.0)
    assert test.fall_time is None
    late = [a for t, a, _ in pump.apexes if t > 2.5]
    assert late and min(late) > 7.5 * INCH_TO_M  # without the string the hops die away below this
    assert max(pump.log.torque) < 2.45  # N*m: the Savox SB-2267SG picked for it, at 7.4 V (the model's stall is 1.5)


@pytest.mark.parametrize("lean", [(3.0, 3.0), (0.0, -6.0)])
def test_cm_placement_hops_high_and_steady(cfg, lean):
    test, log, pump = _drop(cfg, True, 6.0, lean, 6.0)
    assert test.fall_time is None
    assert min(a for t, a, _ in pump.apexes if t > 4.0) > 7.0 * INCH_TO_M  # 2 x 3/8 in bows + in-plane outriggers: about 7.5-8 in after 4 s (was 7.5 for 5 x 0.166 in)
    assert np.degrees(np.abs(log["lean"][log["t"] > 4.0]).max()) < 3.0


def test_cm_placement_hops_along_the_bows(cfg):
    test, log, _ = _drop(cfg, True, 9.0, (2.0, 0.0), 20.0, speed_in_s=(10.0, 0.0))
    assert test.fall_time is None
    late = log["t"] > 10.0
    # stiff servo + stance map: about 8 in/s over 10-20 s; the heading drifts, and the 12 / 6 in/s along / across
    # limits then cut the target (the soft servo did about 9.1)
    v = [np.polyfit(log["t"][late], log["pos"][late][:, i], 1)[0] / INCH_TO_M for i in range(2)]
    assert 6.5 < v[0] < 11.0 and abs(v[1]) < 1.0  # about 7 in/s with 2 x 3/8 in bows (was 7.0 limit)


@pytest.mark.parametrize("drop_in, lean, speed_in_s, min_speed", [(6.0, (0.0, -6.0), (7.0, 7.0), 5.0),
                                                          (9.0, (5.0, -5.0), (-4.0, -3.0), 4.4)])
def test_cm_placement_steers_by_velocity(cfg, drop_in, lean, speed_in_s, min_speed):
    """Design B4 travels in any direction while its heading drifts: v_des alone steers it.  The 45 deg target
    (9.9 in/s) is cut by the 12 / 6 in/s along / across limits; the 5 in/s one is within them."""
    test, log, _ = _drop(cfg, True, drop_in, lean, 20.0, speed_in_s=speed_in_s)
    assert test.fall_time is None
    late = log["t"] > 10.0
    v = np.array([np.polyfit(log["t"][late], log["pos"][late][:, i], 1)[0] for i in range(2)]) / INCH_TO_M
    off = np.degrees(np.arctan2(v[1], v[0]) - np.arctan2(speed_in_s[1], speed_in_s[0]))
    assert abs((off + 180.0) % 360.0 - 180.0) < 5.0
    assert min_speed < np.linalg.norm(v) < np.hypot(*speed_in_s) + 0.5


def test_contact_debounce_ignores_a_landing_bounce():
    """A 10 ms tap, a 2 ms gap, then the real stance: one touchdown and one liftoff, not two hops."""
    from control.measure import ContactDebounce
    deb, dt = ContactDebounce(), 0.0005
    raw = [False] * 100 + [True] * 20 + [False] * 4 + [True] * 240 + [False] * 100
    events = [e for i, r in enumerate(raw) if (e := deb.update(r, i * dt))]
    assert events == ["touchdown", "liftoff", "resume", "liftoff"]


def test_motor_curve_limits_torque_with_speed():
    from control.servo import HPS3527SG, MotorCurve

    model = mujoco.MjModel.from_xml_string(build_xml(load_config(), string=False))
    data = mujoco.MjData(model)
    act = model.actuator("arm_servo").id
    curve = MotorCurve(model, [act], **HPS3527SG)
    dof = curve.dofs[0]
    for frac, hi, lo in ((0.0, 1.0, -1.0), (0.5, 0.5, -1.0), (1.2, 0.0, -1.0), (-0.5, 1.0, -0.5)):
        data.qvel[dof] = frac * curve.no_load
        curve(data)
        assert np.allclose(model.actuator_forcerange[act], (lo * curve.stall, hi * curve.stall))


def test_robot_estimator_hops_on_real_sensors_only(cfg):
    """IMU + servo commands only (control/robot_estimator.py): attitude from the gyro with the per-hop tilt filter,
    arm angles from the servo model, speeds from the two-point stance fit.  Its estimates stay close to the sim's."""
    from control.cm_placement import CMPlacement, load_cm_params
    from control.robot_estimator import RobotEstimator
    from control.string_pump import StringPump, WithString
    from sim.drop_test import DropTest

    model = mujoco.MjModel.from_xml_string(build_xml(cfg, dt=2e-4))
    params = load_cm_params()
    params["retraction_gain"] = 1.0
    k = CMPlacement(model, cfg, params)
    pump = StringPump(model, cfg)
    k.imu = pump.imu = est = RobotEstimator(model, motor=None, seed=3)
    test = DropTest(model, cfg, WithString(k, pump))
    test.reset(9.0 * INCH_TO_M, (2.0, 0.0))
    up, aq, rq = model.body("upper").id, model.joint("arm").qposadr[0], model.joint("roll").qposadr[0]
    tilt, arm = [], []
    while test.data.time < 6.0 and test.fall_time is None:
        test.step()
        d = test.data
        if d.time > 1.0 and est.R is not None:
            tilt.append(np.degrees(np.arccos(np.clip(est.R[:, 2] @ d.xmat[up].reshape(3, 3)[:, 2], -1.0, 1.0))))
            arm.append(np.degrees(np.abs(est.joints - [d.qpos[aq], d.qpos[rq]])).max())
    assert test.fall_time is None
    assert min(a for t, a, _ in pump.apexes if t > 4.0) > 7.0 * INCH_TO_M
    assert np.median(tilt) < 0.15  # deg
    assert np.median(arm) < 1.0  # deg


def test_hobby_servo_takes_commands_per_frame_with_delay(cfg):
    """The gimbal servos act on the command sampled at each 5 ms PWM frame, 2 ms after it is sampled."""
    from control.servo import HobbyServo

    assert cfg.arm.hobby
    model = mujoco.MjModel.from_xml_string(build_xml(cfg, string=False, dt=1e-4))
    data = mujoco.MjData(model)
    servo = HobbyServo(model, cfg.arm)
    act = model.actuator("arm_servo").id
    seen = []
    for i in range(200):  # 20 ms; the command jumps to 0.1 rad at 1 ms
        data.time = i * 1e-4
        data.ctrl[act] = 0.1 if data.time >= 1e-3 else 0.0
        servo(data)
        seen.append(data.ctrl[act])
    first = next(i for i, u in enumerate(seen) if u > 0.05) * 1e-4
    assert first == pytest.approx(5e-3 + cfg.arm.servo_delay_s, abs=2e-4)  # next frame at 5 ms, then the delay


def test_stance_map_sweep_cancels_the_predicted_spin(cfg):
    """With a stiff servo the stance spin comes from the touchdown state; the sweep the map picks takes most
    of the spin it predicts away (the rest is the share kept to bring the lean back)."""
    from control.cm_placement import CMPlacement, load_cm_params

    model = mujoco.MjModel.from_xml_string(build_xml(cfg))
    k = CMPlacement(model, cfg, load_cm_params())
    M = k.stance_map
    lean, a, v = np.radians([3.0, -2.0]), np.radians([-4.0, 3.0]), np.array([0.1, -0.05])
    D = np.degrees(k.stance_sweep(lean, a, v, np.zeros(2)))
    x = np.vstack([np.degrees(lean), np.degrees(a), v, np.ones(2)])
    S0 = np.sum(M["S"][:, :4].T * x, axis=0)
    S = S0 + M["S"][:, 4] * D
    assert np.all(np.abs(S) < 0.6 * np.abs(S0))
    assert np.all(np.abs(D) < 15.0)
