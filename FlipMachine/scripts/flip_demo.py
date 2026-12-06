"""Watch a design E flip in the MuJoCo viewer.

    python -m scripts.flip_demo                      # hop in place, flip at ~2 s, land, keep hopping (1/4 speed)
    python -m scripts.flip_demo --speed 1            # real time
    python -m scripts.flip_demo --hop-height 9.5 --pre 2.4 --torque 0.88 --motor-speed 1.12

The run is computed first (a few seconds), then replayed in a loop until you close the window.
--torque / --motor-speed scale the pitch drive curve (MN4004 by default) to try a motor that is off spec.
"""
import argparse, os, sys, time, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "flip"))
import config.flip_defaults  # noqa: F401
import numpy as np, mujoco
import mujoco.viewer

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pre", type=float, default=2.0, help="hop this long (s) before starting the flip program")
    ap.add_argument("--hop-height", type=float, default=10.0, help="hop height target before the flip (in)")
    ap.add_argument("--after", type=float, default=4.0, help="seconds of hopping after the flip")
    ap.add_argument("--speed", type=float, default=0.25, help="replay speed (1 = real time)")
    ap.add_argument("--torque", type=float, default=1.0, help="scale the pitch drive torque")
    ap.add_argument("--motor-speed", type=float, default=1.0, help="scale the pitch drive speed")
    ap.add_argument("--ui", action="store_true", help="show the viewer's side panels (hidden by default; Tab / Shift+Tab toggle them)")
    a = ap.parse_args()
    os.chdir(os.path.join(ROOT, "flip"))
    rec = []; step0 = mujoco.mj_step; nxt = [0.0]
    def step(m, d):
        step0(m, d)
        if d.time >= nxt[0]: rec.append((d.time, d.qpos.copy())); nxt[0] = d.time + 1 / 240
    mujoco.mj_step = step
    from seq import Seq, NOMINAL, set_motor
    from seqctl import Policy
    set_motor(a.torque, a.motor_speed)
    T = json.load(open("seq_nominalC.json"))["target"]
    S = Seq(dict(NOMINAL, axis="pitch", pre_hop_in=a.hop_height))
    r = S.go(Policy(json.load(open("seqmapsC_hop.json")), T, active=("D1", "D2")), a.after, pre=a.pre, hand="td3")
    mujoco.mj_step = step0
    print(f"flip {r.get('flip_deg', float('nan')):.1f} deg, " + ("kept hopping" if r.get("fail") is None else f"fell ({r['fail']})"),
          "| hops after (in):", r.get("hops", [])[-6:])
    m = S.m; d = mujoco.MjData(m)
    with mujoco.viewer.launch_passive(m, d, show_left_ui=a.ui, show_right_ui=a.ui) as v:
        v.cam.distance = 1.5; v.cam.elevation = -8; v.cam.azimuth = 90
        while v.is_running():
            t0 = time.perf_counter(); tr0 = rec[0][0]
            for t, q in rec:
                if not v.is_running(): break
                while time.perf_counter() - t0 < (t - tr0) / a.speed: time.sleep(0.001)
                d.qpos[:] = q; mujoco.mj_forward(m, d)
                v.cam.lookat[:] = [d.xpos[S.up][0], d.xpos[S.up][1], 0.3]; v.sync()
            time.sleep(1.0)

if __name__ == "__main__":
    main()
