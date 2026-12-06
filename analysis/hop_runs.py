"""The two ServoMachine runs plotted in the paper: hop in place after a tilted 9 in drop, and travel at 0.25 m/s.

    python analysis/hop_runs.py place      ->  runs/hop_place.npz   (8 s)
    python analysis/hop_runs.py travel     ->  runs/hop_travel.npz  (15 s)
"""
import os, sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SM = os.path.join(ROOT, "ServoMachine"); RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, SM); os.chdir(SM)
import mujoco
from config.robot import INCH_TO_M, load_config
from control.cm_placement import CMPlacement
from control.string_pump import StringPump, WithString
from model.builder import build_xml
from sim.drop_test import DropTest

def run(v_des, T, drop_in=9.0, lean=(5, -5)):
    cfg = load_config(); model = mujoco.MjModel.from_xml_string(build_xml(cfg, string=True))
    bal = CMPlacement(model, cfg); bal.v_des = np.asarray(v_des, float); pump = StringPump(model, cfg)
    test = DropTest(model, cfg, WithString(bal, pump), log_every=10)
    log = test.run(drop_in * INCH_TO_M, T, lean).arrays(); log["fall"] = test.fall_time
    log["apex_t"] = np.array([a[0] for a in pump.apexes]); log["apex"] = np.array([a[1] for a in pump.apexes])
    print(v_des, "fall", test.fall_time, "dt", model.opt.timestep,
          "last 5 hop heights (in)", np.round(log["apex"][-5:] / INCH_TO_M, 2))
    return log

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "place"
    L = run((0.0, 0.0), 8.0) if which == "place" else run((0.25, 0.0), 15.0, lean=(2, 0))
    os.makedirs(RUNS, exist_ok=True)
    out = os.path.join(RUNS, f"hop_{which}.npz")
    np.savez(out, **{k: v for k, v in L.items() if v is not None}); print("wrote", out)
