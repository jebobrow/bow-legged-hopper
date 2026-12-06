#!/usr/bin/env python3
"""Push test: the hopper hops in place and you push its upper mass sideways.

The robot is dropped from 9 in with no lean and no travel asked, with the
CM-placement controller, the hop string pumping to the target height and the
standard foot.  Each push is a short force on the upper mass (``PUSH_S`` long)
along world X (the bows' plane at the start) or world Y (across the bows).

Run:
    python -m scripts.perturb                  # viewer; press X or Y in the MuJoCo window
    python -m scripts.perturb --push-x 0.15    # a bigger X push (N*s); negative pushes toward -X
    python -m scripts.perturb --no-view --at 3x 6y 9x   # no viewer: push at 3 s in X, 6 s in Y, 9 s in X
    python -m scripts.perturb --speed 1        # real time (default 0.25 is slow motion)
    python -m scripts.perturb --dt 0.0001      # the 0.1 ms physics step of the other scripts (slower)
    python -m scripts.perturb --spin-gain 0.005         # one fixed spin gain for all flights (m per rad/s), to compare
    python -m scripts.perturb --servo ideal             # the old soft 3 Hz servo model
    python -m scripts.perturb --sensing exact           # the controller reads the sim's true state

Sensing: by default (--sensing robot) the controller and string pump get only what the real robot has, the
IMU (accelerometer + gyro, with noise and bias) and the servo commands; control/robot_estimator.py estimates
the attitude, arm angles (servo model run on the commands), leg shape, contact and speeds from them.
--sensing pot also reads the gimbal servos' potentiometers.  README: "Real sensors only".

Servos: all three are Hiwonder HPS-3527SG at 7.4 V (the parts list pick): 2.94 N*m stall, 0.13 s per
60 deg.  The two gimbal servos are modeled as stiff hobby servos (robot.json arm.servo_model "hobby"):
full stall torque at 4 deg of error, damping ratio 0.7 in the air, the motor's rotor inertia seen through
the gears, the command taken once per 5 ms PWM frame and acted on 2 ms later, and the motor's torque-speed
line (control/servo.py HobbyServo, MotorCurve).  They cannot change stiffness, so the controller uses its
fitted stance map (README, "Stiff hobby servo").  The string servo gets the same stall and speed.
--servo ideal gives the old soft model: 3 Hz PD gimbal servos held 4x stiffer in stance, 2 N*m at any
speed, a 1.5 N*m, 0.12 s string servo, and the old controller settings.

Default pushes, 0.07 N*s in X and 0.05 N*s in Y, give the robot (0.75 kg) about
3.7 and 2.6 in/s; it moves about 5 and 3 in and comes back to hopping in place,
with the arm within about 10 deg.  With the stiff servo it stays up after single
pushes up to 0.15 N*s in X and 0.1 N*s in Y and falls at 0.2 and 0.15 (the old
soft servo: 0.3 and 0.2); the model has no arm collisions, so bigger pushes
swing the arm through the bows or the string.  The spin gain turns negative on
short flights (config/cm_placement_params.json, k_spin_short_flight_m_per_rad_s),
which stops a rocking limit cycle after hard pushes; --spin-gain sets one fixed
spin gain instead, to compare.

Viewer keys:
    X        push the upper mass toward +X
    Y        push the upper mass toward +Y
    R        drop again
    Space    pause (MuJoCo built-in)
If the robot falls over (tilt past 45 deg), the sim stops half a second later,
closes the window, prints the report and saves the plot.
    Tab / Shift+Tab   show the left / right MuJoCo panels (hidden at start)

After each push the console prints the hop phase it hit, the speed it gave,
and, 3 s later, how far the robot went, its largest lean and its speed over
the last second.  The run, with the pushes marked, is plotted to viz/perturb.png
when the window is closed (or at the end of a --no-view run).
"""

from __future__ import annotations

import argparse
import os
import sys
import time as wall_time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import mujoco.viewer
import numpy as np

from config.robot import INCH_TO_M, PROJECT_ROOT, load_config
from dataclasses import replace

from control.cm_placement import CMPlacement, load_cm_params
from control.servo import HPS3527SG, MotorCurve
from control.string_pump import StringPump, WithString
from control.robot_estimator import RobotEstimator
from model.builder import build_xml
from sim.drop_test import DropTest
from sim.viewer_keys import FlagPin

DROP_HEIGHT_IN = 9.0
PUSH_S = 0.01  # how long each push lasts (s)
PUSH_X_NS = 0.07  # N*s
PUSH_Y_NS = 0.05
REPORT_AFTER_S = 3.0
ARROW_SHOW_S = 0.3  # how long the push arrow stays in the viewer (sim time)
DT_S = 0.0002  # physics step; the other scripts use 0.0001 (config/sim_params.json)
LOG_RATE_HZ = 1000.0  # the log keeps 1 kHz: logging every step cost about a quarter of the run time
STEP_SHARE = 0.85  # share of each viewer frame spent stepping the physics (the rest draws and reads keys)
FALL_EXIT_S = 0.5  # after a fall the sim runs this much longer (sim time), then the window closes and the script ends
VIZ_DIRECTORY = PROJECT_ROOT / "viz"
KEY_PUSH = {ord("X"): 0, ord("Y"): 1}
KEY_RESTART = {ord("R")}


class Pusher:
    """Runs the controller, and adds a push force on the upper mass while one is going on."""

    def __init__(self, model: mujoco.MjModel, controller, motor: MotorCurve | None = None):
        self.controller, self.motor = controller, motor
        self.upper = model.body("upper").id
        self.reset()

    def reset(self) -> None:
        self.controller.reset()
        if self.motor is not None:
            self.motor.reset()
        self.pending: list = []  # (axis, impulse N*s) asked for, started at the next step
        self.pushes: list = []  # dicts: t, axis, impulse, reported

    def push(self, axis: int, impulse: float) -> None:
        self.pending.append((axis, impulse))

    def __call__(self, data: mujoco.MjData) -> None:
        for axis, impulse in self.pending:
            self.pushes.append(dict(t=float(data.time), axis=axis, impulse=impulse, reported=False))
        self.pending = []
        force = np.zeros(3)
        for p in self.pushes:
            if p["t"] <= data.time < p["t"] + PUSH_S:
                force[p["axis"]] += p["impulse"] / PUSH_S
        data.xfrc_applied[self.upper, :3] = force
        self.controller(data)
        if self.motor is not None:
            self.motor(data)


def robot_velocity(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Velocity of the whole robot's CM, world X and Y (m/s)."""
    mujoco.mj_subtreeVel(model, data)
    return data.subtree_linvel[1][:2].copy()


def response(test: DropTest, push: dict, until: float) -> str:
    L = test.log
    t = np.asarray(L.t)
    i0, i1 = np.searchsorted(t, push["t"]), np.searchsorted(t, until)
    pos = np.asarray(L.pos[i0:i1])[:, :2] / INCH_TO_M
    d = pos - pos[0]
    lean = np.degrees(np.abs(np.asarray(L.lean[i0:i1])).max())
    far = np.abs(d).max(axis=0)
    tail = t[i0:i1] > until - 1.0  # drift over the last second
    drift = 0.0
    if tail.sum() > 2:
        drift = float(np.hypot(*[np.polyfit(t[i0:i1][tail], pos[tail][:, k], 1)[0] for k in range(2)]))
    name = "XY"[push["axis"]]
    state = "fell" if test.fall_time is not None else f"moving {drift:.1f} in/s over the last second"
    return (f"  {until - push['t']:.1f} s after the {name} push: went up to {far[0]:.1f} in in X and {far[1]:.1f} in in Y, "
            f"now {d[-1, 0]:+.1f} / {d[-1, 1]:+.1f} in from where it was pushed, lean up to {lean:.0f} deg, {state}")


def report_pushes(test: DropTest, pusher: Pusher, final: bool = False) -> None:
    for p in pusher.pushes:
        if not p["reported"] and (final or test.data.time >= p["t"] + REPORT_AFTER_S):
            p["reported"] = True
            print(response(test, p, min(p["t"] + REPORT_AFTER_S, test.data.time)))


def report_servos(pusher: Pusher) -> None:
    m = getattr(pusher, "report_motor", pusher.motor)
    if m is not None and m.steps:
        print(f"  Gimbal servos: fastest {np.degrees(m.peak_speed):.0f} deg/s (no-load {np.degrees(m.no_load):.0f}), "
              f"torque up to {m.peak_torque:.2f} N*m, up to {100.0 * m.peak_use:.0f}% of what the motor gives at that speed, "
              f"on the limit {100.0 * m.limited_steps / m.steps:.1f}% of the time")


def save_plot(test: DropTest, pusher: Pusher, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    VIZ_DIRECTORY.mkdir(exist_ok=True)
    L = test.log.arrays()
    t = L["t"]
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    axes[0].plot(t, L["clearance"] / INCH_TO_M, color="tab:blue")
    axes[0].set_ylabel("foot clearance (in)")
    axes[0].set_title(title)
    axes[1].plot(t, L["pos"][:, 0] / INCH_TO_M, label="X")
    axes[1].plot(t, L["pos"][:, 1] / INCH_TO_M, label="Y")
    axes[1].set_ylabel("position (in)")
    axes[2].plot(t, np.degrees(L["lean"][:, 0]), label="toward body X (bows' plane)")
    axes[2].plot(t, np.degrees(L["lean"][:, 1]), label="toward body Y")
    axes[2].set_ylabel("lean (deg)")
    axes[3].plot(t, np.degrees(L["arm"][:, 0]), label="X")
    axes[3].plot(t, np.degrees(L["arm"][:, 1]), label="Y")
    axes[3].set_ylabel("arm swing (deg)")
    axes[3].set_xlabel("time (s)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        for p in pusher.pushes:
            ax.axvline(p["t"], color="tab:red" if p["axis"] == 0 else "tab:green", ls="--", lw=0.8)
        if test.fall_time is not None:
            ax.axvline(test.fall_time, color="k", ls="--", lw=0.8)
    for ax in axes[1:]:
        ax.legend(loc="upper right")
    fig.tight_layout()
    path = VIZ_DIRECTORY / "perturb.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    np.savez(VIZ_DIRECTORY / "perturb.npz", **L)
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Push the hopping robot sideways and watch it recover.")
    parser.add_argument("--push-x", type=float, default=PUSH_X_NS, help="X push, N*s (negative: toward -X)")
    parser.add_argument("--push-y", type=float, default=PUSH_Y_NS, help="Y push, N*s (negative: toward -Y)")
    parser.add_argument("--duration", type=float, default=600.0, help="seconds of sim time (viewer)")
    parser.add_argument("--speed", type=float, default=0.25, help="viewer speed; 1.0 is real time")
    parser.add_argument("--dt", type=float, default=DT_S,
                        help="physics step, s (0.0002; 0.0001 as in the other scripts is slower and a bit more exact)")
    parser.add_argument("--spin-gain", type=float, default=None,
                        help="one fixed spin gain, m per rad/s, for all flights (default: config/cm_placement_params.json)")
    parser.add_argument("--servo", choices=["hps3527sg", "ideal"], default="hps3527sg",
                        help="servo model: Hiwonder HPS-3527SG as a stiff hobby servo (default) or the old soft 3 Hz PD servo")
    parser.add_argument("--sensing", choices=["robot", "pot", "exact"], default="robot",
                        help="what the controller knows: robot (default) = only the IMU and the servo commands "
                             "(control/robot_estimator.py); pot = the same plus servo angles from the servos' "
                             "potentiometers; exact = the sim's true values")
    parser.add_argument("--no-view", action="store_true", help="run without the viewer (use --at for the pushes)")
    parser.add_argument("--at", nargs="*", default=["3x", "7y"], metavar="TIMEx|TIMEy",
                        help="with --no-view: push times and directions, e.g. 3x 7y")
    args = parser.parse_args(argv)
    if args.speed <= 0.0:
        parser.error("--speed must be positive")
    return args


def perturb(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    if args.servo == "hps3527sg":
        cfg = replace(cfg, string=replace(cfg.string, servo_s_per_60deg=HPS3527SG["s_per_60deg"],
                                                  stall_torque_nm=HPS3527SG["stall_nm"]))
    else:  # the old soft 3 Hz PD gimbal servos (and the old CM-placement settings with them)
        cfg = replace(cfg, arm=replace(cfg.arm, servo_model="pd", servo_armature_kg_m2=0.0, servo_frame_s=0.0, servo_delay_s=0.0))
    model = mujoco.MjModel.from_xml_string(build_xml(cfg, dt=args.dt, string=True))
    dt = model.opt.timestep
    print(cfg.summary(True))
    pump = StringPump(model, cfg)
    params = load_cm_params()
    if args.spin_gain is not None:  # one fixed gain for all flights
        params["k_spin_m_per_rad_s"] = params["k_spin_short_flight_m_per_rad_s"] = args.spin_gain
    motor = None
    if args.servo == "hps3527sg" and not cfg.arm.hobby:
        motor = MotorCurve(model, [model.actuator("arm_servo").id, model.actuator("roll_servo").id], **HPS3527SG)
    if args.sensing != "exact" and not cfg.arm.hobby:
        params["retraction_gain"] = 1.0  # no ground sensing: keep the arm moving past the predicted touchdown (soft servo)
    balance = CMPlacement(model, cfg, params)
    if balance.hw is not None:  # the hobby servo's own motor curve (control/servo.py HobbyServo)
        motor = balance.hw.motor
        pusher_owns_motor = False
    else:
        pusher_owns_motor = True
    if args.sensing != "exact":
        balance.imu = pump.imu = RobotEstimator(model, servo_angles="pot" if args.sensing == "pot" else "model",
                                                motor=HPS3527SG if args.servo == "hps3527sg" else None,
                                                horn_s_per_60deg=cfg.string.servo_s_per_60deg, seed=None)
    pusher = Pusher(model, WithString(balance, pump), motor if pusher_owns_motor else None)
    pusher.report_motor = motor
    test = DropTest(model, cfg, pusher, log_every=max(1, round(1.0 / (LOG_RATE_HZ * args.dt))))
    impulse = (args.push_x, args.push_y)
    mass = float(model.body_subtreemass[1])
    print(f"  Spin gain in the foot target: {params['k_spin_m_per_rad_s']:g} m per rad/s "
          f"({params['k_spin_short_flight_m_per_rad_s']:g} on short flights)")
    if cfg.arm.hobby:
        print(f"  Servos: {HPS3527SG['name']} as a stiff hobby servo: full {cfg.arm.servo_stall_nm:.2f} N*m at "
              f"{cfg.arm.servo_full_torque_error_deg:g} deg of error, no-load {np.degrees(motor.no_load):.0f} deg/s, "
              f"{1000 * cfg.arm.servo_frame_s:.0f} ms frame + {1000 * cfg.arm.servo_delay_s:.0f} ms delay; stance map control "
              f"(--servo ideal for the old soft 3 Hz servo)")
    elif motor is not None:
        print(f"  Servos: {HPS3527SG['name']}, {motor.stall:.2f} N*m stall, no-load {np.degrees(motor.no_load):.0f} deg/s "
              f"(gimbal torque falls with speed)")
    else:
        print("  Servos: old soft model (gimbal 3 Hz PD, 4x in stance, 2 N*m at any speed; string 1.5 N*m / 0.12 s per 60 deg)")
    print({"robot": "  Sensing: IMU + servo commands only (attitude from the gyro, arm angles from a servo model, "
                    "speeds from the accelerometer; --sensing exact for the sim's true values)",
           "pot": "  Sensing: IMU + servo commands + servo pot angles (--sensing exact for the sim's true values)",
           "exact": "  Sensing: the sim's true values (attitude, arm angles, speeds, foot height)"}[args.sensing])
    print(f"  CM placement, hop string pumping to {pump.target / INCH_TO_M:g} in hops, drop {DROP_HEIGHT_IN:g} in, no lean")
    print(f"  Pushes: X {impulse[0]:+.2f} N*s, Y {impulse[1]:+.2f} N*s over {PUSH_S * 1000:.0f} ms "
          f"(about {impulse[0] / mass / INCH_TO_M:+.0f} / {impulse[1] / mass / INCH_TO_M:+.0f} in/s on the {mass:.2f} kg robot)")

    def start_push(axis: int) -> None:
        if test.fall_time is not None:
            return
        v = robot_velocity(model, test.data) / INCH_TO_M
        pusher.push(axis, impulse[axis])
        phase = "stance" if pusher.controller.balance.stance else "flight"
        print(f"t {test.data.time:6.2f} s: push {'XY'[axis]} {impulse[axis]:+.2f} N*s in {phase} "
              f"(robot was moving {v[0]:+.1f} / {v[1]:+.1f} in/s)")

    title = f"Push test: drop {DROP_HEIGHT_IN:g} in, pushes X {impulse[0]:+.2f} / Y {impulse[1]:+.2f} N*s"

    if args.no_view:
        plan = sorted((float(s[:-1]), "xy".index(s[-1].lower())) for s in args.at)
        end = (plan[-1][0] if plan else 0.0) + REPORT_AFTER_S + 1.0
        test.reset(DROP_HEIGHT_IN * INCH_TO_M)
        while test.data.time < end - 0.5 * dt and (test.fall_time is None or test.data.time < test.fall_time + FALL_EXIT_S):
            while plan and test.data.time >= plan[0][0] - 0.5 * dt:
                start_push(plan.pop(0)[1])
            test.step()
            report_pushes(test, pusher)
        report_pushes(test, pusher, final=True)
        report_servos(pusher)
        if test.fall_time is not None:
            print(f"Fell over at {test.fall_time:.2f} s")
        print(f"Saved {save_plot(test, pusher, title).relative_to(PROJECT_ROOT)} and viz/perturb.npz")
        return

    state = {"restart": True}

    def key_callback(keycode: int) -> None:
        if keycode in KEY_PUSH:
            state.setdefault("push", []).append(KEY_PUSH[keycode])
        elif keycode in KEY_RESTART:
            state["restart"] = True

    print()
    print("Keys (click the MuJoCo window first; keys typed here are ignored):")
    print("      X = push toward +X, Y = push toward +Y, R = drop again, Space = pause, Tab / Shift+Tab = panels")
    print(f"Viewer speed {args.speed:g}x real time (change with --speed; --speed 1 is real time), physics step {args.dt * 1000:g} ms")

    with mujoco.viewer.launch_passive(model, test.data, key_callback=key_callback,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.azimuth = 120.0
        viewer.cam.elevation = -12.0
        viewer.cam.distance = 1.6
        viewer.cam.lookat[:] = (0.0, 0.0, 0.3)
        upper_id = model.body("upper").id
        pin = FlagPin(viewer, set(KEY_PUSH) | KEY_RESTART)  # X, Y, R are also MuJoCo viewer shortcuts
        frame = 1.0 / 60.0
        last_wall = wall_time.perf_counter()
        while viewer.is_running():
            frame_start = wall_time.perf_counter()
            elapsed = min(frame_start - last_wall, 0.1)
            last_wall = frame_start
            if state["restart"]:
                state["restart"] = False
                state["push"] = []
                with viewer.lock():
                    test.reset(DROP_HEIGHT_IN * INCH_TO_M)
                print(f"\nDropping from {DROP_HEIGHT_IN:g} in, no lean")
                elapsed = 0.0
                state["wall0"], state["speed_told"] = frame_start, False
            for axis in state.pop("push", []):
                with viewer.lock():
                    start_push(axis)

            if test.data.time < args.duration - 0.5 * dt:
                target = min(test.data.time + args.speed * elapsed, args.duration)
                budget_end = frame_start + STEP_SHARE * frame
                while test.data.time < target - 0.5 * dt and wall_time.perf_counter() < budget_end:
                    with viewer.lock():
                        for _ in range(20):
                            if test.data.time >= target - 0.5 * dt:
                                break
                            test.step()
                report_pushes(test, pusher)
                ran = frame_start - state["wall0"]
                if ran > 3.0 and not state["speed_told"]:  # once per drop: is this PC keeping up?
                    state["speed_told"] = True
                    got = test.data.time / ran
                    note = "" if got > 0.9 * args.speed else " (this PC can't keep up; try --dt 0.00025 or a lower --speed)"
                    print(f"Running at {got:.2f}x real time, asked {args.speed:g}x{note}")
            if test.fall_time is not None and test.data.time >= test.fall_time + FALL_EXIT_S:
                print(f"Fell over at {test.fall_time:.2f} s; stopping.")
                break

            # Arrow on the upper mass for a moment after each push.
            viewer.user_scn.ngeom = 0
            for p in pusher.pushes:
                if p["t"] <= test.data.time < p["t"] + ARROW_SHOW_S and viewer.user_scn.ngeom < viewer.user_scn.maxgeom:
                    tip = test.data.xpos[upper_id].copy()
                    tail = tip.copy()
                    tail[p["axis"]] -= 0.15 * np.sign(p["impulse"])
                    g = viewer.user_scn.geoms[viewer.user_scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                                        np.array([0.9, 0.1, 0.1, 1.0] if p["axis"] == 0 else [0.1, 0.7, 0.1, 1.0],
                                                 dtype=np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.01, tail, tip)
                    viewer.user_scn.ngeom += 1

            viewer.cam.lookat[:2] = test.data.subtree_com[upper_id][:2]
            pin.restore()
            viewer.sync()
            remaining = frame - (wall_time.perf_counter() - frame_start)
            wall_time.sleep(max(remaining, 0.002))

    report_pushes(test, pusher, final=True)
    report_servos(pusher)
    print(f"Saved {save_plot(test, pusher, title).relative_to(PROJECT_ROOT)} and viz/perturb.npz")


if __name__ == "__main__":
    perturb()
