#!/usr/bin/env python3
"""3D drop test of the hopper: it can tip, move and turn in any direction.

Run:
    python -m scripts.drop_test                  # gimbal arm, CM-placement controller, hop string pumping to 10 in
    python -m scripts.drop_test --no-string      # no string: the hops die away
    python -m scripts.drop_test --target-speed 6 -4 --lean 2 0  # hop toward +X and -Y at 6 / 4 in/s

The model is model/builder.py.  The controller is control/cm_placement.py (put
the foot where it should be under the CM at touchdown).  The string pump is
control/string_pump.py.  The
console prints each hop's apex, lean and chosen touchdown lean; a plot and the
raw log are saved in ``viz/``.

Viewer keys:
    Up / Page Up / U / +     drop from 1 in higher and restart
    Down / Page Down / D / - drop from 1 in lower and restart
    Right / Left             lean 1 deg more toward +X / -X (in the bows' plane) and restart
    I / K                    lean 1 deg more toward +Y / -Y (across the bows) and restart
    ] / [                    target speed 2 in/s more toward +X / -X (no restart)
    . / ,                    target speed 2 in/s more toward +Y / -Y (no restart)
    0                        target speed 0: hop in place
    R                        restart the same drop
    Space                    pause (MuJoCo built-in)
    Tab / Shift+Tab          show the left / right MuJoCo panels (hidden at start)

Options:
    --drop-height 9      drop height in inches (foot clearance)
    --lean 2 1           initial lean in degrees toward +X and +Y
    --target-speed 6 0   hopping velocity toward world +X and +Y, in/s.  It goes
                         in that direction whichever way it faces (its heading drifts); the
                         speed is capped at 12 in/s along the bows and 6 in/s across them
                         (max_speed_m_s in config/cm_placement_params.json)
    --duration 8         seconds
    --speed 0.1          viewer speed; 1.0 is real time
    --no-control         hold the servos still (and no string pumping)
    --no-string          leave off the struts and the hop string
    --hop-height 10      target hop height (foot clearance at the top, inches)
    --no-view            run, print and plot without opening the viewer
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time as wall_time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import mujoco.viewer
import numpy as np

from config.robot import INCH_TO_M, PROJECT_ROOT, load_config
from control.cm_placement import CMPlacement
from control.string_pump import StringPump, WithString
from model.builder import build_xml
from sim.drop_test import DropTest
from sim.viewer_keys import FlagPin

SIM_PARAMS_PATH = PROJECT_ROOT / "config" / "sim_params.json"
VIZ_DIRECTORY = PROJECT_ROOT / "viz"

KEY_UP = {265, 266, ord("U"), ord("="), ord("+"), 334}      # Up, Page Up, U, +, keypad +
KEY_DOWN = {264, 267, ord("D"), ord("-"), 333}              # Down, Page Down, D, -, keypad -
KEY_RESTART = {ord("R")}
KEY_RIGHT = {262}
KEY_LEFT = {263}
KEY_PLUS_Y = {ord("I")}
KEY_MINUS_Y = {ord("K")}
KEY_SPEED = {ord("]"): (1, 0), ord("["): (-1, 0), ord("."): (0, 1), ord(","): (0, -1)}
KEY_STOP = {ord("0"), 320}  # 0, keypad 0
SPEED_STEP_IN_S = 2.0


def load_sim_params() -> dict:
    return json.loads(SIM_PARAMS_PATH.read_text(encoding="utf-8"))


def parse_args(argv=None):
    params = load_sim_params()
    parser = argparse.ArgumentParser(description="3D drop test of the hopper.")
    parser.add_argument("--drop-height", type=float, default=params["drop_height_in"], help="inches")
    parser.add_argument("--lean", type=float, nargs=2, default=tuple(params["initial_lean_deg"]), metavar=("X", "Y"),
                        help="initial lean in degrees toward +X (bows' plane) and +Y")
    parser.add_argument("--target-speed", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y"),
                        help="hopping speed to hold toward +X and +Y, in/s")
    parser.add_argument("--duration", type=float, default=params["duration_s"], help="seconds")
    parser.add_argument("--speed", type=float, default=params["viewer_speed"], help="1.0 is real time")
    parser.add_argument("--no-control", action="store_true", help="hold the servos still")
    parser.add_argument("--no-string", action="store_true", help="no struts and no hop string")
    parser.add_argument("--hop-height", type=float, default=None, help="inches (default from config/string_pump.json)")
    parser.add_argument("--no-view", action="store_true")
    args = parser.parse_args(argv)
    if args.speed <= 0.0:
        parser.error("--speed must be positive")
    if args.drop_height < 0.0:
        parser.error("--drop-height must be zero or more")
    return args, params


def save_results(test: DropTest, tag: str, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    VIZ_DIRECTORY.mkdir(exist_ok=True)
    L = test.log.arrays()
    np.savez(VIZ_DIRECTORY / f"drop_test_{tag}.npz", **L)
    t = L["t"]
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    axes[0].plot(t, L["clearance"] / INCH_TO_M, color="tab:blue")
    axes[0].set_ylabel("foot clearance (in)")
    axes[0].set_title(title)
    axes[1].plot(t, np.degrees(L["lean"][:, 0]), label="toward X (bows' plane)")
    axes[1].plot(t, np.degrees(L["lean"][:, 1]), label="toward Y")
    axes[1].set_ylabel("lean (deg)")
    axes[2].plot(t, np.degrees(L["arm"][:, 0]), label="X")
    axes[2].plot(t, np.degrees(L["arm"][:, 1]), label="Y")
    axes[2].set_ylabel("arm swing (deg)")
    axes[3].plot(t, L["pos"][:, 0] / INCH_TO_M, label="X")
    axes[3].plot(t, L["pos"][:, 1] / INCH_TO_M, label="Y")
    axes[3].plot(t, np.degrees(L["yaw"]) / 10, label="heading / 10 (deg)", ls=":")
    axes[3].set_ylabel("position (in)")
    axes[3].set_xlabel("time (s)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        if test.fall_time is not None:
            ax.axvline(test.fall_time, color="k", ls="--", lw=0.8)
    for ax in axes[1:]:
        ax.legend(loc="upper right")
    fig.tight_layout()
    path = VIZ_DIRECTORY / f"drop_test_{tag}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def report(test: DropTest, controller, tag: str, title: str) -> None:
    print()
    pump = getattr(controller, "pump", None)
    if pump is not None and pump.apexes:
        heights = ", ".join(f"{a / INCH_TO_M:.1f}" for _, a, _ in pump.apexes[1:])
        print(f"Hop heights (foot clearance, in): {heights}")
        P = pump.log.arrays()
        print(f"Winding servo: wind up to {np.degrees(P['horn'].max()):.0f} deg, "
              f"peak torque {P['torque'].max():.2f} N*m (stall {pump.stall:g}); "
              f"peak string tension {P['tension'].max():.1f} N")
    balance = getattr(controller, "balance", controller)
    if isinstance(balance, CMPlacement) and balance.history:
        print("Per hop, in the body heading frame (X along the bows, Y across):")
        print(" hop  v X / Y (in/s)   lean X / Y (deg)   arm X / Y (deg)   foot target f* X / Y (in)   touchdown arm X / Y (deg)")
        for n, (_t, v, lean, _spin, a, f_star, a_td) in enumerate(balance.history, 1):
            vx, vy = v / INCH_TO_M
            lx, ly = np.degrees(lean)
            ax, ay = np.degrees(a)
            fx, fy = f_star / INCH_TO_M
            tx, ty = np.degrees(a_td)
            print(f" {n:3d}  {vx:+6.1f} {vy:+6.1f}    {lx:+6.1f} {ly:+6.1f}    {ax:+6.1f} {ay:+6.1f}      "
                  f"{fx:+6.2f} {fy:+6.2f}               {tx:+6.1f} {ty:+6.1f}")
    elif controller is not None and controller.history:
        print(" hop  apex(in)  lean X / Y (deg)   touchdown lean X / Y (deg)")
        for n, (apex, _v, lean, _spin, _a, target) in enumerate(controller.history, 1):
            lx, ly = np.degrees(lean)
            tx, ty = np.degrees(target)
            print(f" {n:3d}  {apex / INCH_TO_M:7.1f}  {lx:+7.1f} {ly:+7.1f}      {tx:+7.1f} {ty:+7.1f}")
    pos = test.data.xpos[test.upper] / INCH_TO_M
    if test.fall_time is None:
        print(f"Stayed up for {test.data.time:.1f} s; ended {pos[0]:+.1f} in X, {pos[1]:+.1f} in Y from the start")
        L = test.log.arrays()
        late = L["t"] > test.data.time / 2
        if late.sum() > 2:
            v = [np.polyfit(L["t"][late], L["pos"][late][:, i], 1)[0] / INCH_TO_M for i in range(2)]
            print(f"Speed over the second half: {v[0]:+.1f} in/s X, {v[1]:+.1f} in/s Y; "
                  f"heading turned {np.degrees(L['yaw'][-1] - L['yaw'][0]):+.0f} deg")
    else:
        print(f"Fell over at {test.fall_time:.2f} s")
    path = save_results(test, tag, title)
    print(f"Saved {path.relative_to(PROJECT_ROOT)} and the matching .npz log")


def drop_test(argv=None) -> None:
    args, params = parse_args(argv)
    cfg = load_config()
    dt = float(params["timestep_s"])
    string = not args.no_string
    model = mujoco.MjModel.from_xml_string(build_xml(cfg, dt=dt, string=string))
    print(cfg.summary(string))
    controller = None
    if not args.no_control:
        controller = CMPlacement(model, cfg)
        controller.v_des = np.asarray(args.target_speed, dtype=float) * INCH_TO_M
        print(f"  Balance control on: CM placement (arm swing turns the body {controller.eps:.2f}x as far in the air)")
        if string:
            pump = StringPump(model, cfg, hop_height_in=args.hop_height)
            controller = WithString(controller, pump)
            print(f"  Hop string pumping to {pump.target / INCH_TO_M:g} in hops")
    else:
        print("  Control off: servos held")
    test = DropTest(model, cfg, controller)
    tag = "3d" + ("" if string else "_no_string") + ("_held" if args.no_control else "_cm")
    balance = getattr(controller, "balance", controller)
    cm = balance if isinstance(balance, CMPlacement) else None  # its v_des is the target speed

    def title(state):
        speed = ""
        if cm is not None and np.any(cm.v_des):
            speed = f", target {cm.v_des[0] / INCH_TO_M:+.0f} / {cm.v_des[1] / INCH_TO_M:+.0f} in/s"
        name = "no control" if args.no_control else "CM placement"
        return f"{name}: drop from {state['height']:.1f} in, lean {state['lean'][0]:+.0f} / {state['lean'][1]:+.0f} deg{speed}"

    if args.no_view:
        state = {"height": args.drop_height, "lean": list(args.lean)}
        test.run(args.drop_height * INCH_TO_M, args.duration, tuple(args.lean), stop_on_fall=False)
        report(test, controller, tag, title(state))
        return

    state = {"height": args.drop_height, "lean": list(args.lean), "restart": True}

    def key_callback(keycode: int) -> None:
        if keycode in KEY_UP:
            state["height"] += 1.0
        elif keycode in KEY_DOWN:
            state["height"] = max(0.0, state["height"] - 1.0)
        elif keycode in KEY_RIGHT:
            state["lean"][0] += 1.0
        elif keycode in KEY_LEFT:
            state["lean"][0] -= 1.0
        elif keycode in KEY_PLUS_Y:
            state["lean"][1] += 1.0
        elif keycode in KEY_MINUS_Y:
            state["lean"][1] -= 1.0
        elif keycode in KEY_SPEED or keycode in KEY_STOP:
            if cm is not None:  # no restart: the speed target ramps to the new value
                if keycode in KEY_STOP:
                    cm.v_des = np.zeros(2)
                else:
                    cm.v_des = cm.v_des + np.asarray(KEY_SPEED[keycode]) * SPEED_STEP_IN_S * INCH_TO_M
                print(f"Target speed {cm.v_des[0] / INCH_TO_M:+.0f} in/s X, {cm.v_des[1] / INCH_TO_M:+.0f} in/s Y")
            return
        elif keycode not in KEY_RESTART:
            return
        state["restart"] = True

    print()
    print("Keys (click the MuJoCo window first; keys typed here are ignored):")
    print("      Up/PgUp/U/+ = 1 in higher, Down/PgDn/D/- = 1 in lower, R = restart, Space = pause,")
    print("      Right/Left = lean 1 deg more toward +X/-X, I/K = toward +Y/-Y")
    if cm is not None:
        print(f"      ] / [ and . / , = target speed {SPEED_STEP_IN_S:g} in/s more toward +X/-X and +Y/-Y, 0 = in place")
    print("      Tab / Shift+Tab = show the left / right panels")
    print(f"Viewer speed {args.speed:g}x real time (change with --speed)")

    with mujoco.viewer.launch_passive(model, test.data, key_callback=key_callback,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        # View from a corner, following the robot (mouse zoom and rotate still work).
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.azimuth = 120.0
        viewer.cam.elevation = -12.0
        viewer.cam.distance = 1.6
        viewer.cam.lookat[:] = (0.0, 0.0, 0.3)
        upper_id = model.body("upper").id
        # Our keys are also MuJoCo viewer shortcuts (U, D, I, K, R, 0, ...): keep their flags as they were.
        pin = FlagPin(viewer, KEY_UP | KEY_DOWN | KEY_RESTART | KEY_PLUS_Y | KEY_MINUS_Y | set(KEY_SPEED) | KEY_STOP)
        frame = 1.0 / 60.0
        reported = False
        last_wall = wall_time.perf_counter()
        while viewer.is_running():
            frame_start = wall_time.perf_counter()
            elapsed = min(frame_start - last_wall, 0.1)
            last_wall = frame_start
            if state["restart"]:
                state["restart"] = False
                with viewer.lock():
                    test.reset(state["height"] * INCH_TO_M, tuple(state["lean"]))
                print(f"\nDropping from {state['height']:.1f} in, lean {state['lean'][0]:+.0f} deg X, "
                      f"{state['lean'][1]:+.0f} deg Y")
                reported = False
                elapsed = 0.0

            if test.data.time < args.duration - 0.5 * dt:
                target = min(test.data.time + args.speed * elapsed, args.duration)
                # Step in small batches and stop when half the frame is used, so
                # the viewer thread always gets the lock to draw and read keys.
                budget_end = frame_start + 0.5 * frame
                while test.data.time < target - 0.5 * dt and wall_time.perf_counter() < budget_end:
                    with viewer.lock():
                        for _ in range(20):
                            if test.data.time >= target - 0.5 * dt:
                                break
                            test.step()
            elif not reported:
                report(test, controller, tag, title(state))
                print("In the MuJoCo window: R to drop again, arrows / I / K to change the lean, or close it.")
                reported = True

            viewer.cam.lookat[:2] = test.data.subtree_com[upper_id][:2]
            pin.restore()
            viewer.sync()
            remaining = frame - (wall_time.perf_counter() - frame_start)
            wall_time.sleep(max(remaining, 0.002))


if __name__ == "__main__":
    drop_test()
