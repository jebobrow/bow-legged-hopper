#!/usr/bin/env python3
"""Fast running: the hopper runs along world X at a speed you set, and you change it with keys.

The robot is dropped from 9 in, then the speed target ramps up at 0.1 m/s per second to the speed asked
(the CM-placement controller with its stance map, stance sweep clipped at 22 deg; the 0.3 m/s travel cap
of the other scripts is lifted).  It starts with its bows along X, so it runs along the bows.

Run:
    python -m scripts.run_fast                  # viewer, 0.7 m/s
    python -m scripts.run_fast --v 0.8          # another speed (m/s); negative runs toward -X
    python -m scripts.run_fast --speed 1        # real time (default 0.5 is half speed)
    python -m scripts.run_fast --sensing exact  # the controller reads the sim's true state
    python -m scripts.run_fast --sweep 15       # the old 15 deg stance sweep limit, to compare (falls past ~0.6 m/s)
    python -m scripts.run_fast --no-view --duration 25   # no viewer: prints and saves the plot only

Sensing and servos as in scripts/perturb.py: by default only the IMU and the servo commands
(control/robot_estimator.py), and the gimbal servos are the stiff HPS-3527SG model.

Results (README, "Running fast"; 4 runs per speed, 15 s held): 0.6 and 0.7 m/s 4/4, 0.8 m/s 3/4,
0.9 m/s 2/4, 1.0 m/s 1/4; hops 7.3 in at 0.6 m/s down to about 6 in at 0.9 m/s.  The arm reaches
26-27 deg at 0.7-0.8 m/s; the arm tip still clears the bows by 29 mm and the string by 24 mm (0.8 m/s).

Viewer keys (click the MuJoCo window first):
    U        0.1 m/s faster
    J        0.1 m/s slower (below zero runs backward)
    R        drop again (at the speed asked on the command line)
    Space    pause (MuJoCo built-in)
The console prints the speed, hop height, lean and arm once a second.  If the robot falls over the sim
stops half a second later.  The run is plotted to viz/run_fast.png when the window is closed.
"""

from __future__ import annotations

import argparse
import os
import sys
import time as wall_time
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import mujoco.viewer
import numpy as np

from config.robot import INCH_TO_M, PROJECT_ROOT, load_config
from control.cm_placement import CMPlacement, load_cm_params
from control.measure import arm_deflection
from control.robot_estimator import RobotEstimator
from control.servo import HPS3527SG
from control.string_pump import StringPump, WithString
from model.builder import build_xml
from sim.drop_test import DropTest
from sim.viewer_keys import FlagPin

DROP_HEIGHT_IN = 9.0
DT_S = 0.0002
RAMP_M_S2 = 0.1  # how fast the speed target changes (m/s per s)
STEP_V = 0.1  # m/s per key press
FLOOR_HALF_M = 60.0  # the drawn floor (collision with a plane is unbounded anyway)
FALL_EXIT_S = 0.5
STEP_SHARE = 0.85
KEY_FASTER, KEY_SLOWER, KEY_RESTART = ord("U"), ord("J"), ord("R")
VIZ_DIRECTORY = PROJECT_ROOT / "viz"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run the hopper fast along X and watch it.")
    ap.add_argument("--v", type=float, default=0.7, help="running speed asked, m/s along world X (default 0.7)")
    ap.add_argument("--speed", type=float, default=0.5, help="viewer speed; 1.0 is real time")
    ap.add_argument("--duration", type=float, default=600.0, help="seconds of sim time")
    ap.add_argument("--dt", type=float, default=DT_S, help="physics step, s")
    ap.add_argument("--sweep", type=float, default=None, help="stance sweep limit, deg (default from config: 22)")
    ap.add_argument("--sensing", choices=["robot", "exact"], default="robot",
                    help="robot (default) = IMU + servo commands only; exact = the sim's true values")
    ap.add_argument("--no-view", action="store_true", help="run without the viewer")
    args = ap.parse_args(argv)
    if args.speed <= 0.0:
        ap.error("--speed must be positive")
    return args


class Runner:
    """Controller + string pump; prints once a second; keeps what the plot needs."""

    def __init__(self, model, cfg, args):
        self.model = model
        self.upper = model.body("upper").id
        params = load_cm_params()
        params.update(max_speed_m_s=[3.0, 3.0], speed_change_m_s2=RAMP_M_S2)
        if args.sweep is not None:
            params["max_stance_sweep_deg"] = args.sweep
        self.k = CMPlacement(model, cfg, params)
        self.pump = StringPump(model, cfg)
        if args.sensing == "robot":
            self.k.imu = self.pump.imu = RobotEstimator(model, motor=HPS3527SG,
                                                        horn_s_per_60deg=cfg.string.servo_s_per_60deg, seed=None)
        self.ctl = WithString(self.k, self.pump)
        self.v0 = args.v
        self.sweep = self.k.max_sweep
        self.reset()

    def reset(self):
        self.ctl.reset()
        self.set_speed(self.v0)
        self.next_print = 1.0
        self.last_xy = None
        self.rows = []  # t, x, vx, vy, clearance-free hop apex (in), lean, arm

    def set_speed(self, v):
        self.v = float(v)
        self.k.v_des = np.array([self.v, 0.0])

    def __call__(self, d):
        self.ctl(d)

    def tick(self, d):
        if d.time < self.next_print:
            return
        self.next_print += 1.0
        xy = d.subtree_com[1][:2].copy()
        v = np.zeros(2) if self.last_xy is None else xy - self.last_xy  # over the last second
        self.last_xy = xy
        R = d.xmat[self.upper].reshape(3, 3)
        lean = np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
        m = self.model
        a = np.degrees(np.linalg.norm(arm_deflection(d.qpos[m.joint("roll").qposadr[0]], d.qpos[m.joint("arm").qposadr[0]])))
        hops = [h / INCH_TO_M for t, h, _ in self.pump.apexes if t > d.time - 1.0]
        hop = f"{np.mean(hops):4.1f} in" if hops else "  -    "
        self.rows.append((d.time, d.subtree_com[1][0], v[0], v[1], np.mean(hops) if hops else np.nan, lean, a))
        print(f"t {d.time:5.1f} s  asked {self.v:+.2f} m/s (ramping target {self.k.v_ref[0]:+.2f})  "
              f"last second {v[0]:+.2f} / {v[1]:+.2f} m/s  hop {hop}  lean {lean:4.1f} deg  arm {a:4.1f} deg", flush=True)


def save_plot(r: Runner, test: DropTest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    VIZ_DIRECTORY.mkdir(exist_ok=True)
    L = test.log.arrays()
    t = L["t"]
    fig, ax = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    ax[0].plot(t, L["clearance"] / INCH_TO_M)
    ax[0].set_ylabel("foot clearance (in)")
    ax[0].set_title(f"Running, asked {r.v0:+.2f} m/s, stance sweep limit {np.degrees(r.sweep):.0f} deg")
    if len(t) > 50:
        dt = np.gradient(t)
        vx = np.gradient(L["pos"][:, 0]) / dt
        w = max(1, int(0.45 / np.median(dt)))  # about one stride
        ax[1].plot(t, np.convolve(vx, np.ones(w) / w, mode="same"), label="X speed (one-stride average)")
    ax[1].set_ylabel("speed (m/s)")
    ax[2].plot(t, np.degrees(L["lean"][:, 0]), label="toward body X (bows' plane)")
    ax[2].plot(t, np.degrees(L["lean"][:, 1]), label="toward body Y")
    ax[2].set_ylabel("lean (deg)")
    ax[3].plot(t, np.degrees(L["arm"][:, 0]), label="X")
    ax[3].plot(t, np.degrees(L["arm"][:, 1]), label="Y")
    ax[3].axhline(25, color="gray", ls=":", lw=0.8)
    ax[3].axhline(-25, color="gray", ls=":", lw=0.8)
    ax[3].set_ylabel("arm swing (deg)")
    ax[3].set_xlabel("time (s)")
    for a in ax:
        a.grid(True, alpha=0.3)
        if test.fall_time is not None:
            a.axvline(test.fall_time, color="k", ls="--", lw=0.8)
    for a in ax[1:]:
        a.legend(loc="upper right")
    fig.tight_layout()
    path = VIZ_DIRECTORY / "run_fast.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config()
    cfg = replace(cfg, string=replace(cfg.string, servo_s_per_60deg=HPS3527SG["s_per_60deg"],
                                              stall_torque_nm=HPS3527SG["stall_nm"]))
    model = mujoco.MjModel.from_xml_string(build_xml(cfg, dt=args.dt, string=True))
    floor = model.geom("floor").id
    model.geom_size[floor][:2] = FLOOR_HALF_M
    model.geom_rbound[floor] = 0.0  # planes: 0 = infinite for drawing and culling
    dt = model.opt.timestep
    print(cfg.summary(True))
    r = Runner(model, cfg, args)
    test = DropTest(model, cfg, r, log_every=max(1, round(0.001 / dt)))
    print(f"  Running along world X (the bows' plane at the start), asked {args.v:+.2f} m/s, target ramps at "
          f"{RAMP_M_S2:g} m/s per s; stance sweep limit {np.degrees(r.sweep):.0f} deg; sensing {args.sensing}")

    if args.no_view:
        dur = min(args.duration, 600.0) if args.duration != 600.0 else abs(args.v) / RAMP_M_S2 + 15.0
        test.reset(DROP_HEIGHT_IN * INCH_TO_M)
        while test.data.time < dur and (test.fall_time is None or test.data.time < test.fall_time + FALL_EXIT_S):
            test.step()
            r.tick(test.data)
        if test.fall_time is not None:
            print(f"Fell over at {test.fall_time:.2f} s")
        print(f"Saved {save_plot(r, test).relative_to(PROJECT_ROOT)}")
        return

    state = {"restart": True, "dv": 0.0}

    def key_callback(keycode: int) -> None:
        if keycode == KEY_FASTER:
            state["dv"] += STEP_V
        elif keycode == KEY_SLOWER:
            state["dv"] -= STEP_V
        elif keycode == KEY_RESTART:
            state["restart"] = True

    print()
    print("Keys (click the MuJoCo window first): U = 0.1 m/s faster, J = 0.1 m/s slower, R = drop again, Space = pause")
    print(f"Viewer speed {args.speed:g}x real time (--speed 1 is real time)")
    with mujoco.viewer.launch_passive(model, test.data, key_callback=key_callback,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.azimuth = 100.0  # from the side, a little behind
        viewer.cam.elevation = -10.0
        viewer.cam.distance = 2.0
        viewer.cam.lookat[:] = (0.0, 0.0, 0.3)
        pin = FlagPin(viewer, {KEY_FASTER, KEY_SLOWER, KEY_RESTART})
        frame = 1.0 / 60.0
        last_wall = wall_time.perf_counter()
        while viewer.is_running():
            frame_start = wall_time.perf_counter()
            elapsed = min(frame_start - last_wall, 0.1)
            last_wall = frame_start
            if state["restart"]:
                state["restart"], state["dv"] = False, 0.0
                with viewer.lock():
                    test.reset(DROP_HEIGHT_IN * INCH_TO_M)
                    r.reset()
                print(f"\nDropping from {DROP_HEIGHT_IN:g} in, running at {r.v:+.2f} m/s")
                elapsed = 0.0
            if state["dv"]:
                r.set_speed(round(r.v + state["dv"], 2))
                state["dv"] = 0.0
                print(f"Speed asked now {r.v:+.2f} m/s")
            if test.data.time < args.duration:
                target = min(test.data.time + args.speed * elapsed, args.duration)
                budget_end = frame_start + STEP_SHARE * frame
                while test.data.time < target - 0.5 * dt and wall_time.perf_counter() < budget_end:
                    with viewer.lock():
                        for _ in range(20):
                            if test.data.time >= target - 0.5 * dt:
                                break
                            test.step()
                            r.tick(test.data)
            if test.fall_time is not None and test.data.time >= test.fall_time + FALL_EXIT_S:
                print(f"Fell over at {test.fall_time:.2f} s; stopping.")
                break
            viewer.cam.lookat[:2] = test.data.subtree_com[1][:2]
            pin.restore()
            viewer.sync()
            wall_time.sleep(max(frame - (wall_time.perf_counter() - frame_start), 0.002))
    print(f"Saved {save_plot(r, test).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
