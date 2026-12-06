#!/usr/bin/env python3
"""Refit the stance map of the CM-placement controller (stiff hobby servo, config/cm_placement_params.json).

The stance map says what one stance does with the arm held by a stiff servo: from the touchdown lean, arm
deflection, horizontal speed and arm rate, plus a sweep D of the arm over the stance (half-cosine), it
predicts the liftoff angular momentum S, speed v, lean and arm deflection.  It is linear and fitted per axis
(along the bows, across them).  Redo it after any change to the leg, the arm, the block or the servo.

How (about 10-20 min on 4 cores):
  1. Run the controller with the present map on the standard, hard, push and travel drops and save the robot's
     full state at each touchdown (two thirds of the runs with exact sensing, one third with the real-sensor
     estimator, whose touchdown readings are then the map inputs).
  2. Replay each touchdown twice with a random sweep D (+-6 deg) and record the liftoff.
  3. Drop rows from falling runs (speed over 0.6 m/s, lean over 15 deg, arm over 40 deg), least squares.

    python -m scripts.fit_stance_map            # fit and print; the JSON is not changed
    python -m scripts.fit_stance_map --write    # also write the map into config/cm_placement_params.json
    python -m scripts.fit_stance_map --quick    # a few runs only, to check it works

If the leg changed a lot, the present map may be poor enough that the runs fall early; fit once, write, and
fit again (each round collects better touchdowns).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import numpy as np

from config.robot import INCH_TO_M, load_config
from control.cm_placement import CM_PARAMS_PATH as PARAMS_PATH, CMPlacement, load_cm_params
from control.measure import arm_deflection, foot_contact, foot_geoms
from control.robot_estimator import RobotEstimator
from control.servo import HobbyServo
from control.string_pump import StringPump, WithString
from model.builder import build_xml
from sim.drop_test import DropTest

DT = 2e-4
STD = [(d, l) for d in (6.0, 9.0) for l in ((2, 0), (0, 2), (3, 3), (-4, 2), (0, -6), (5, -5))]
HARD = [(d, l) for d in (3.0, 6.0, 9.0, 12.0) for l in ((8, 0), (-8, 0), (0, 8), (0, -8), (6, 6))]
SPEEDS = [(10, 0), (0, 10), (7, 7), (-7, 7), (-4, -3), (12, -8), (4, 0), (0, 4), (3, 3), (-3, 3), (-3, -2), (4, -3)]
TDROPS = [(9.0, (2, 0)), (6.0, (-3, 3)), (6.0, (0, -6)), (9.0, (5, -5))]
# running along the bows (m/s), with the speed cap lifted: the running stride, for the speed-scheduled terms
RUNS = [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, -0.5, -0.7, -0.8]
RUN_OVER = dict(max_speed_m_s=[3.0, 3.0], speed_change_m_s2=0.1)


def push_sequences(n=16, seed=1):
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        t, seq = 2.5, []
        for _ in range(rng.integers(3, 6)):
            ax = int(rng.integers(0, 2))
            seq.append((t, ax, (0.15 if ax == 0 else 0.10) * rng.choice([-1, 1]) * rng.uniform(0.6, 1.0)))
            t += rng.uniform(0.8, 2.0)
        out.append(seq)
    return out


def heading_frame(d, up):
    R = d.xmat[up].reshape(3, 3)
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return R, np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])


def collect(job):
    """One closed-loop run; the full state at each touchdown, with the controller's touchdown readings."""
    drop, lean, speed, dur, pushes, robot, seed = job[:7]
    cfg = load_config()
    m = mujoco.MjModel.from_xml_string(build_xml(cfg, dt=DT))
    P = load_cm_params()
    P["v_des_m_s"] = list(np.array(speed) * INCH_TO_M)
    P.update(job[7] if len(job) > 7 else {})
    k = CMPlacement(m, cfg, P)
    pump = StringPump(m, cfg)
    if robot:
        k.imu = pump.imu = RobotEstimator(m, seed=seed)
    ctl = WithString(k, pump)
    up, snaps, pushes = m.body("upper").id, [], list(pushes)

    class Rec:
        was = True

        def __call__(self, d):
            f = np.zeros(3)
            for t0, ax, J in pushes:
                if t0 <= d.time < t0 + 0.01:
                    f[ax] += J / 0.01
            d.xfrc_applied[up, :3] = f
            ctl(d)
            if k.stance and not self.was and d.time > 0.05:
                snaps.append(dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), horn=pump.horn, hold=k.hold.copy(),
                                  Ts=k.stance_time, time=d.time, lean=np.degrees(k.lean_td), a=np.degrees(k.a_td),
                                  v=k.v_td.copy(), ad=np.degrees(k.a_rate)))
            self.was = k.stance

        def reset(self):
            ctl.reset()

    test = DropTest(m, cfg, Rec(), log_every=50)
    test.run(drop * INCH_TO_M, dur, lean)
    return snaps[:-2] if test.fall_time is not None else snaps


def replay(args):
    """One stance from a saved touchdown with sweep D (deg); the liftoff state."""
    sn, D = args
    cfg = load_config()
    m = mujoco.MjModel.from_xml_string(build_xml(cfg, dt=DT))
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.time = sn["qpos"], sn["qvel"], sn["time"]
    hw, pump = HobbyServo(m, cfg.arm), StringPump(m, cfg)
    pump.reset()
    pump.contact.reset(True)
    pump.horn, pump.horn_cmd, pump.apexes = sn["horn"], 0.0, [(0, 0, 0)]
    fg, up, t_td = foot_geoms(m), m.body("upper").id, d.time
    aa, ra = m.actuator("arm_servo").id, m.actuator("roll_servo").id
    hold, Dr = sn["hold"], np.radians(D)
    while d.time < t_td + 0.4:
        s = min((d.time - t_td) / sn["Ts"], 1.0)
        r = 0.5 * (1 - np.cos(np.pi * s))
        d.ctrl[aa] = hold[0] + Dr[0] * r
        d.ctrl[ra] = hold[1] - Dr[1] * r
        pump(d)
        hw(d)
        mujoco.mj_step(m, d)
        if d.time - t_td > 0.03 and not foot_contact(d, fg):
            mujoco.mj_subtreeVel(m, d)
            R, W = heading_frame(d, up)
            L = W.T @ d.subtree_angmom[up][:2] * 1000
            lean = W.T @ np.degrees(np.arcsin(np.clip(R[:2, 2], -1, 1)))
            a = np.degrees(arm_deflection(d.qpos[m.joint("roll").qposadr[0]], d.qpos[m.joint("arm").qposadr[0]]))
            return np.concatenate([sn["lean"], sn["a"], sn["v"], D, sn["ad"], [L[1], -L[0]],
                                   W.T @ d.subtree_linvel[up][:2], lean, a])
    return None


def fit(R, speed_terms=False):
    """Least squares per axis.  Columns of R: lean, a, v, D, a rate (inputs); S, v, lean, a at liftoff.
    speed_terms: five more columns, each times the speed along the bows s: v, lean, a, D, 1 (the map is then
    scheduled by running speed; without them it is only good below about 0.6 m/s)."""
    vmax = 1.2 if speed_terms else 0.6
    ok = (np.abs(R[:, 4:6]).max(1) < vmax) & (np.abs(R[:, 0:2]).max(1) < 15) & (np.abs(R[:, 2:4]).max(1) < 40)
    R = R[ok]
    out, rms = {}, {}
    s = np.abs(R[:, 4])
    for name, col in (("S", 10), ("v", 12), ("lean", 14), ("a", 16)):
        rows, err = [], []
        for j in range(2):
            cols = [R[:, j], R[:, 2 + j], R[:, 4 + j], np.ones(len(R)), R[:, 6 + j], R[:, 8 + j]]
            if speed_terms:
                cols += [s * R[:, 4 + j], s * R[:, j], s * R[:, 2 + j], s * R[:, 6 + j], s]
            X = np.column_stack(cols)
            b = np.linalg.lstsq(X, R[:, col + j], rcond=None)[0]
            rows.append([round(float(x), 4) for x in b])
            err.append(float(np.sqrt(np.mean((X @ b - R[:, col + j]) ** 2))))
        out[name], rms[name] = rows, err
    return out, rms, int(ok.sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="write the new map into config/cm_placement_params.json")
    ap.add_argument("--quick", action="store_true", help="a few short runs, to check that it works")
    ap.add_argument("--speed-terms", action="store_true",
                    help="also collect running strides (0.3-0.9 m/s) and fit speed-scheduled terms (not better so far)")
    ap.add_argument("--save", help="also save the replayed stance rows (.npy)")
    args = ap.parse_args(argv)
    if not load_config().arm.hobby:
        sys.exit("robot.json arm.servo_model is not 'hobby': the stance map is only used with the stiff hobby servo")
    jobs = [(dr, l, (0, 0), 6.0, (), False, 0) for dr, l in STD + HARD]
    jobs += [(9.0, (0, 0), (0, 0), min(s[-1][0] + 3.0, 12.0), s, False, 0) for s in push_sequences()]
    jobs += [(dr, l, s, 8.0, (), False, 0) for s in SPEEDS for dr, l in TDROPS[::2]]
    if args.speed_terms:
        jobs += [(dr, l, (V / INCH_TO_M, 0.0), abs(V) / 0.1 + 6.0, (), False, 0, RUN_OVER) for V in RUNS for dr, l in TDROPS[::2]]
    jobs += [j[:5] + (True, i) + j[7:] for i, j in enumerate(jobs[::2])]  # real-sensor third
    if args.quick:
        jobs = [jobs[0], jobs[len(jobs) // 2], jobs[-1]]
        jobs = [(j[0], j[1], j[2], 3.0, (), j[5], j[6]) + j[7:] for j in jobs]
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        snaps = sum(pool.map(collect, jobs), [])
        print(f"{len(jobs)} runs, {len(snaps)} touchdowns", flush=True)
        rng = np.random.default_rng(0)
        rows = [r for r in pool.map(replay, [(sn, rng.uniform(-6, 6, 2)) for sn in snaps for _ in range(2)]) if r is not None]
    if args.save:
        np.save(args.save, np.array(rows))
    sm, rms, n = fit(np.array(rows), args.speed_terms)
    print(f"{n} stances fitted.  rms error [along, across]: S {rms['S'][0]:.2f} / {rms['S'][1]:.2f} (1e-3 N*m*s), "
          f"v {rms['v'][0]:.3f} / {rms['v'][1]:.3f} m/s")
    for name in ("S", "v", "lean", "a"):
        print(f"  {name:5s} along {sm[name][0]}\n        across {sm[name][1]}")
    if args.write:
        with open(PARAMS_PATH) as f:
            params = json.load(f)
        old = params.get("stance_map", {})
        sm["note"] = old.get("note", "Stance map for the stiff hobby servo; refit with python -m scripts.fit_stance_map.")
        params["stance_map"] = sm
        with open(PARAMS_PATH, "w") as f:
            json.dump(params, f, indent=2)
            f.write("\n")
        print(f"written to {PARAMS_PATH}")


if __name__ == "__main__":
    main()
