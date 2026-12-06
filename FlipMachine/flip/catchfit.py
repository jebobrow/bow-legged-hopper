"""Catch map for the CM controller: what one stance does after a flip landing (big touchdown spin).
Collects flip touchdowns (program C, closed-loop build-up and flip, random start errors and flip targets),
replays each stance with random arm sweeps D, and fits per axis
  [S, v, lean, a] at liftoff = W @ [lean, a, v, 1, D, a_rate, S_td]   (deg, deg, m/s, 1, deg, deg/s, 1e-3 N*m*s)
python catchfit.py N_SNAPS N_REPLAYS"""
import os, sys, json, pickle, numpy as np, mujoco
os.environ["PROG"] = "C"; os.environ.setdefault("S60", "0.05")
from multiprocessing import Pool
from seq import Seq, NOMINAL, motor_rng, set_motor
from seqctl import Policy
from flip2 import build
from control.measure import arm_deflection, foot_contact, foot_geoms
from control.servo import HobbyServo
from control.string_pump import StringPump
MAPS = json.load(open("seqmapsC.json")); TGT = json.load(open("seq_nominalC.json"))["target"]

def heading(d, up):
    R = d.xmat[up].reshape(3, 3); yaw = np.arctan2(R[1, 0], R[0, 0])
    return R, np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])

def readings(m, d):
    """What the controller reads at touchdown (heading frame): lean, a (deg), v (m/s), a rate (deg/s), S_td (1e-3)."""
    up = m.body("upper").id; R, W = heading(d, up); mujoco.mj_subtreeVel(m, d)
    lean = W.T @ np.degrees(np.arcsin(np.clip(R[:2, 2], -1, 1)))
    qa, qr = m.joint("arm").qposadr[0], m.joint("roll").qposadr[0]; va, vr = m.joint("arm").dofadr[0], m.joint("roll").dofadr[0]
    a = (np.degrees(arm_deflection(d.qpos[qr], d.qpos[qa])) + 180.0) % 360.0 - 180.0; ad = np.degrees(arm_deflection(d.qvel[vr], d.qvel[va]))
    L = W.T @ d.subtree_angmom[up][:2] * 1000; v = W.T @ d.subtree_linvel[up][:2]
    return lean, a, v, ad, np.array([L[1], -L[0]])

def snap(seed):
    rng = np.random.default_rng(seed); s = rng.uniform(0, 1)
    s60 = 0.05; mot = motor_rng(np.random.default_rng(seed + 99555))
    pre = 2.0 + rng.uniform(-0.4, 0.4) if rng.uniform() < float(os.environ.get("PRE_P", "0.2")) else None
    v = dict(NOMINAL); v.update(th0=v["th0"] + s * rng.uniform(-1, 1), w0=v["w0"] + s * rng.uniform(-10, 10), vz0=v["vz0"] + s * rng.uniform(-0.05, 0.05),
                                vh0=v["vh0"] + s * rng.uniform(-0.05, 0.05), axis="pitch")
    T = dict(TGT, D2=[TGT["D2"][0] + rng.uniform(-4, 8)])
    maps = json.load(open("seqmapsC_hop.json")) if pre else MAPS
    r0 = Seq(v); r = r0.go(Policy(maps, T, active=("D1", "D2") if pre else ("D0", "D1", "D2")), 0.0, hand="td3", pre=pre)
    if "td3" not in r: return None
    sn = r0.snap; m, d = r0.m, r0.d
    sn["read"] = readings(m, d); sn["s60"] = s60; sn["motor"] = mot; sn["T"] = d.time - r0.t_lo; sn["arm_q"] = (float(d.qpos[m.joint("arm").qposadr[0]]), float(d.qpos[m.joint("roll").qposadr[0]]))
    return sn

_M = {}
def replay(args):
    """One stance from the touchdown with sweep D (deg, half-cosine over Ts); the liftoff state, or None."""
    sn, D, Ts = args
    key = round(sn.get("s60", 0.05), 5)
    if key not in _M: os.environ["S60"] = str(key); _M[key] = build({})
    cfg, m = _M[key]; d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.time = sn["qpos"], sn["qvel"], sn["time"]; mujoco.mj_forward(m, d)
    set_motor(*sn.get("motor", (1.0, 1.0)))
    hw, pump = HobbyServo(m, cfg.arm), StringPump(m, cfg); pump.reset(); pump.contact.reset(True)
    pump.horn, pump.horn_cmd, pump.apexes = sn["horn"], 0.0, [(0, 0, 0)]
    fg, t_td = foot_geoms(m), d.time; aa, ra = m.actuator("arm_servo").id, m.actuator("roll_servo").id
    hold = np.array(sn["arm_q"]); Dr = np.radians(D)
    d.ctrl[aa], d.ctrl[ra] = hold
    while d.time < t_td + 0.4:
        s = min((d.time - t_td) / Ts, 1.0); rr = 0.5 * (1 - np.cos(np.pi * s))
        d.ctrl[aa] = hold[0] + Dr[0] * rr; d.ctrl[ra] = hold[1] - Dr[1] * rr
        pump(d); hw(d); mujoco.mj_step(m, d)
        n = d.ncon
        if d.time - t_td > 0.03 and not foot_contact(d, fg):
            lean, a, v, ad, S = readings(m, d)
            return np.concatenate([D, S, v, lean, a])
    return None

_K = None
def policy_D(sn):
    """The along-bows catch sweep (deg) the present catch map picks for this touchdown."""
    global _K
    from control.cm_placement import CMPlacement
    if _K is None: cfg, m = build({}); _K = CMPlacement(m, cfg); _K.catch_max = 75.0; _K.catch_c_gain = 1.0  # as tested (CATCH_OVR)
    lean, a, v, ad, S = sn["read"]; _K.flight_time_est = sn.get("T", 0.44)
    return float(np.degrees(_K.catch_sweep(np.radians(lean), np.radians(a), v, np.radians(ad), S))[0])

if __name__ == "__main__":
    n, k = int(sys.argv[1]), int(sys.argv[2])
    with Pool(4) as p:
        S = [s for s in p.map(snap, range(int(os.environ.get("SEED0", "0")), int(os.environ.get("SEED0", "0")) + n)) if s is not None]
        print("snaps", len(S), flush=True)
        rng = np.random.default_rng(7)
        if os.environ.get("ONPOLICY"):  # sweeps around what the present catch map picks (+-15 deg)
            jobs = [(s, np.array([np.clip(policy_D(s) + rng.uniform(-15, 15), -75, 75), rng.uniform(-6, 6)]), 0.13) for s in S for _ in range(k)]
        else:
            jobs = [(s, np.array([rng.uniform(-45, 45), rng.uniform(-6, 6)]), 0.13) for s in S for _ in range(k)]
        out = p.map(replay, jobs)
    rows = [(j[0]["read"], o) for j, o in zip(jobs, out) if o is not None]
    out_f = os.environ.get("OUT", "catch_rows.pkl")
    old = pickle.load(open(out_f, "rb")) if os.environ.get("APPEND") and os.path.exists(out_f) else []
    pickle.dump(old + rows, open(out_f, "wb")); print("rows", len(rows), "total", len(old) + len(rows))
