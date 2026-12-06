"""Closed-loop flip: flip3's three hops + land.py's two landing hops, run as phases, with a policy that may
change each phase's settings at decision points from the measured state.  Then the normal CM controller
from touchdown 5.

Phases F0 S1 F1 S2 F2 S3 F3 S4 F4 (F = flight, S = stance).  Settings (deg, s):
  b0 b1 b3 b4: arm at the end of flights 0, 1, 3, 4 (reached at f0/f1/f3/f4 of the flight)
  c1 c2 c3 c4: arm thrown in stances 1-4 (after d_i s, over r_i s)
  e, f2_s: arm turn in the flip flight 2;  wind0 wind1 wind3 wind4: string wind in flights 0 1 3 4
Decisions (policy(name, x, run) -> dict of new settings):
  D0 in F0 (0.05 s after liftoff): b0 c1 wind0      -> liftoff 1
  D1 in F1: b1 c2 wind1                             -> liftoff 2 (the flip liftoff)
  D2 in F2, every step after 0.05 s: e              -> touchdown 3
  D3 at touchdown 3: c3 wind3                       -> liftoff 3
  D4 in F3: b3 c4 wind4                             -> liftoff 4
State x = [tilt (deg, unwrapped), L (N*m*s, flip axis), v along (m/s), vz (m/s), arm (deg), t_r (s)]."""
import os, json, numpy as np, mujoco
from flip3 import Run3, G
from control.cm_placement import CMPlacement
from control.string_pump import StringPump, WithString

FLIP_A = {"th0": -4.123, "w0": 15.927, "b0": 1.096, "c1": -11.499, "b1": -13.897, "c2": 26.096, "e": -241.541, "d1": 0.041, "r1": 0.092, "d2": 0.01, "r2": 0.043, "f0": 0.321, "f1": 0.357, "wind0": 76.434, "wind1": 77.884, "hold": 4.556, "f2_s": 0.209, "vz0": 2.2, "vh0": 0.0}
FLIP_B = {"th0": -0.266, "w0": 1.23, "b0": -0.777, "c1": -8.708, "b1": -10.738, "c2": 12.487, "e": -399.138, "d1": 0.069, "r1": 0.086, "d2": 0.012, "r2": 0.022, "f0": 0.338, "f1": 0.311, "wind0": 56.993, "wind1": 62.415, "hold": 4.377, "f2_s": 0.184, "vz0": 2.0, "vh0": 0.0}  # 1200 deg/s motor (S60 0.05), from a level 2.0 m/s hop: L 0.061 at the flip liftoff, arm ends near hanging down
FLIP_C = {"th0": -0.242, "w0": 1.535, "b0": -2.395, "c1": -19.395, "b1": -12.416, "c2": 23.917, "e": -355.788, "d1": 0.063, "r1": 0.082, "d2": 0.001, "r2": 0.023, "f0": 0.511, "f1": 0.351, "wind0": 48.762, "wind1": 64.388, "hold": 3.875, "f2_s": 0.266, "vz0": 1.99, "vh0": 0.0}  # FlipMachine program (MN4004 curve, search3 soft+ARMDONE, 2026-11-04): from a level 1.99 m/s hop, 358 deg on the foot, arm done by landing
LAND_A = {"c3": -18.414, "d3": 0.032, "r3": 0.088, "b3": 16.893, "f3": 0.695, "c4": -23.903, "d4": 0.033, "r4": 0.028, "b4": -3.209, "f4": 0.442, "wind3": 28.435, "wind4": 65.748}
LAND_C = {"c3": 2.445, "d3": 0.054, "r3": 0.07, "b3": -15.102, "f3": 0.777, "c4": -15.271, "d4": 0.054, "r4": 0.073, "b4": 3.27, "f4": 0.853, "wind3": 12.748, "wind4": 54.48}  # catch for FLIP_C (landseq.py)
NOMINAL = dict(FLIP_A, **LAND_A)
PROG = os.environ.get("PROG", "C")  # A: 750 deg/s flip (S60 0.08); C: 1200 deg/s flip from a level hop (S60 0.05)
if PROG == "C": NOMINAL = {**NOMINAL, **FLIP_C, **LAND_C}
SUF = "" if PROG == "A" else PROG  # file suffix for the maps / data / targets of this program
PHASES = ["F0", "S1", "F1", "S2", "F2", "S3", "F3", "S4", "F4"]
DEC_T = 0.05

MN_BASE = [[0, 2.3], [500, 2.3], [750, 1.8], [1000, 0.9], [1260, 0]]  # MN4004 2S 10:1 8 A output curve (deg/s, N*m)
def set_motor(st=1.0, ss=1.0):
    """Pitch drive curve for the next model build: torque x st, speed x ss (control/servo.py MotorCurve reads MOTOR_CURVE)."""
    os.environ["MOTOR_CURVE"] = json.dumps([[w * ss, t * st] for w, t in MN_BASE])
def motor_rng(rng):
    """Random motor (torque and speed each within +-MOTOR_VAR) for the training runs; returns (st, ss)."""
    sp = float(os.environ.get("MOTOR_VAR", "0")); st, ss = 1 + sp * rng.uniform(-1, 1), 1 + sp * rng.uniform(-1, 1)
    set_motor(st, ss); return st, ss

def wrapq(x): return (x + np.pi) % (2 * np.pi) - np.pi

class Seq(Run3):
    def state(self, ang, tr=0.0):
        m, d = self.m, self.d
        mujoco.mj_subtreeVel(m, d); v = d.subtree_linvel[self.up]
        return np.array([np.degrees(ang), float(d.subtree_angmom[self.up] @ self.axis), float(v @ self.hdir), float(v[2]),
                         np.degrees(d.qpos[self.q]), tr, np.degrees(d.qvel[m.joint(self.jname).dofadr[0]]) * float(os.environ.get("ARMRATE", "1"))])  # arm rate: measured by the encoder, tells the map how the motor is doing

    def tilt(self):  # about the flip axis, which follows the body's heading when the flip starts from hopping
        z = self.d.xmat[self.up].reshape(3, 3)[:, 2]
        return np.arctan2(z @ self.hdir, z[2])

    def hop_in(self, pre, drop_m=0.23, hop_in=None):
        """Normal CM-controller hopping from a drop for pre seconds; returns at the next liftoff with the flip
        axis set from the body heading (the program then starts at flight 0 from the measured state)."""
        v = dict(self.v); self.v = dict(v, th1=0.0, w1=0.0, vh=0.0, vz=0.0, a1=0.0, wind=0.0); self.setup(); self.v = v
        m, d = self.m, self.d; rq = m.joint("root").qposadr[0]; d.qpos[rq + 2] += drop_m; mujoco.mj_forward(m, d)
        ctl_k = CMPlacement(m, self.cfg); pump = StringPump(m, self.cfg, **({"hop_height_in": hop_in} if hop_in else {}))
        ctl = WithString(ctl_k, pump); ctl.reset(); stance = False
        while True:
            foot, crash = self.contacts()
            if crash or d.time > pre + 3.0: return False
            if foot: stance = True
            elif stance and d.xpos[self.foot][2] - self.cfg.foot.radius_m > 0.001:
                stance = False
                if d.time >= pre:
                    if self.v.get("trim_cm") and not getattr(self, "_trimmed", False):  # one more CM hop, string wind set to hit trim_vz at its liftoff
                        self._trimmed = True; mujoco.mj_subtreeVel(m, d); vz_in = float(d.subtree_linvel[self.up][2])
                        wT = float(np.clip(self.v["trim_w"] + self.v["trim_k"] * (self.v["trim_vz"] - vz_in), 0.0, 80.0))
                        pump.wind = pump.horn_cmd = np.radians(wT); self.trim_log = (vz_in, wT)
                    else: break
            ctl(d); mujoco.mj_step(m, d)
        self.motor = ctl_k.hw; self.pump = pump; d.ctrl[self.other_act] = d.ctrl[self.other_act]
        y = d.xmat[self.up].reshape(3, 3)[:, 1].copy(); y[2] = 0; self.axis = y / np.linalg.norm(y)
        self.hdir = np.cross(self.axis, [0.0, 0.0, 1.0])
        self.z_lo = float(d.subtree_com[self.up][2]); self.t_lo = d.time
        return True

    def _unwrap(self):
        """Flip done: arm joint back near 0 (it turned a full turn), with the servo's queued commands."""
        m, d = self.m, self.d
        shift = d.qpos[self.q] - wrapq(d.qpos[self.q]); d.qpos[self.q] -= shift
        i0 = self.motor.acts.index(self.act)
        if self.motor.applied is not None: self.motor.applied[i0] -= shift
        for _, c in self.motor.queue: c[i0] -= shift
        d.ctrl[self.act] -= shift
        mujoco.mj_forward(m, d)

    def t_r(self, cm_ref=None):
        d = self.d; mujoco.mj_subtreeVel(self.m, d); vz = d.subtree_linvel[self.up][2]
        if cm_ref is not None:  # back to this CM height (the flip flight: the foot is not below the body)
            h = d.subtree_com[self.up][2] - cm_ref
            return (vz + np.sqrt(max(vz * vz + 2 * G * h, 0.0))) / G
        h = max(d.xpos[self.foot][2] - self.cfg.foot.radius_m, 0.0)
        return (vz + np.sqrt(max(vz * vz + 2 * G * h, 0.0))) / G

    def go(self, policy=None, T_after=3.0, record=None, hand="td5", pre=None):
        v = self.v = dict(self.v)
        out = dict(dec={}, fail=None); decided = set()
        if pre is not None:  # start from normal hopping: the program's flight 0 begins at a liftoff
            if pre != "ready" and not self.hop_in(pre, hop_in=self.v.get("pre_hop_in")): out["fail"] = "hop_in"; return out
            m, d = self.m, self.d; mujoco.mj_subtreeVel(m, d)
            out["start"] = self.state(self.tilt()); Tf = 2 * max(out["start"][3], 0.3) / G; A0 = float(d.qpos[self.q])
        else:
            base = dict(v); base.update(th1=v["th0"], w1=v["w0"], vh=v["vh0"], vz=v["vz0"], a1=0.0, wind=v["wind0"])
            self.v = base; self.setup(); self.v = v
            m, d = self.m, self.d; Tf = 2 * v["vz0"] / G; A0 = 0.0
        prev = self.tilt(); ang = prev
        if v.get("trim"):  # one extra "trim" hop first: arm held, string wind chosen from the liftoff vz to hit trim_vz at the next liftoff
            mujoco.mj_subtreeVel(m, d); vz_in = float(d.subtree_linvel[self.up][2]); out["trim_in"] = self.state(ang)
            wT = float(np.clip(v["trim_w"] + v["trim_k"] * (v["trim_vz"] - vz_in) + v.get("trim_kt", 0.0) * 0.0, 0.0, 80.0)); out["trim_wind"] = wT
            st = False; t0 = d.time; self.pump.wind = self.pump.horn_cmd = np.radians(wT)
            while True:
                foot, crash = self.contacts(); el = d.time - t0
                if crash: out["fail"] = "crash_T"; return out
                if el > 1.5: out["fail"] = "stuck_T"; return out
                if foot and el > 0.02: st = True
                if st and not foot and d.xpos[self.foot][2] - self.cfg.foot.radius_m > 0.001:
                    self.z_lo = float(d.subtree_com[self.up][2]); self.t_lo = d.time; out["lo0"] = self.state(ang)
                    Tf = 2 * max(out["lo0"][3], 0.3) / G; break
                d.ctrl[self.act] = A0 + np.radians(v.get("trim_a", 0.0)); self.pump(d)
                self.motor(d); mujoco.mj_step(m, d)
                if record is not None and int(round(d.time / m.opt.timestep)) % 50 == 0: record.append((d.time, d.qpos.copy()))
                a = self.tilt(); ang += (a - prev + np.pi) % (2 * np.pi) - np.pi; prev = a
        k = 0; t0 = d.time
        while True:
            ph = PHASES[k]; el = d.time - t0
            foot, crash = self.contacts()
            if crash: out["fail"] = "crash_" + ph; return out
            if el > 1.5: out["fail"] = "stuck_" + ph; return out
            # decisions
            if policy is not None:
                if ph in ("F0", "F1", "F3") and el >= DEC_T and ph not in decided:
                    name = {"F0": "D0", "F1": "D1", "F3": "D4"}[ph]; x = self.state(ang, self.t_r())
                    upd = policy(name, x, self) or {}; v.update(upd); out["dec"][name] = (x, {kk: v[kk] for kk in upd}); decided.add(ph)
                if ph == "F2" and el >= DEC_T and ph in decided and hasattr(policy, "flip_law"):
                    upd = policy.flip_law(self.state(ang, self.t_r(self.z_lo)), self) or {}; v.update(upd)
                if ph == "F2" and el >= DEC_T and ph not in decided:
                    x = self.state(ang, self.t_r(self.z_lo)); upd = policy("D2", x, self) or {}; v.update(upd)
                    out["dec"]["D2"] = (x, {kk: v[kk] for kk in ["e"]}); decided.add(ph)
                if ph == "S3" and ph not in decided:
                    x = self.state(ang); upd = policy("D3", x, self) or {}; v.update(upd); out["dec"]["D3"] = (x, {kk: v[kk] for kk in upd}); decided.add(ph)
            # arm command
            if ph[0] == "F":
                i = ph[1]
                if ph == "F2": target, dur = np.radians(v["e"]), v["f2_s"]
                else: target, dur = np.radians(v["b" + i]), v["f" + i] * Tf
                fr = min(el / max(dur, 1e-3), 1.0)
            else:
                i = ph[1]; target = np.radians(v["c" + i])
                fr = min(max(el - v["d" + i], 0.0) / v["r" + i], 1.0)
            cmd = A0 + (target - A0) * 0.5 * (1 - np.cos(np.pi * fr))
            nxt = False
            if ph[0] == "F" and foot and el > 0.02:
                out["td" + str(int(ph[1]) + 1)] = self.state(ang); nxt = True
                Rb = d.xmat[self.up].reshape(3, 3); out["w_td" + str(int(ph[1]) + 1)] = float(np.degrees((Rb @ d.qvel[m.joint("root").dofadr[0] + 3:m.joint("root").dofadr[0] + 6]) @ self.axis))
                if ph == "F4" or hand == "td" + str(int(ph[1]) + 1):
                    if ph == "F2": self._unwrap(); out["flip_deg"] = float(np.degrees(ang))
                    break
            elif ph[0] == "S":
                if not foot and el > 0.03 and d.xpos[self.foot][2] - self.cfg.foot.radius_m > 0.001:
                    self.z_lo = float(d.subtree_com[self.up][2]); self.t_lo = d.time; out["lo" + ph[1]] = self.state(ang); Tf = 2 * max(out["lo" + ph[1]][3], 0.3) / G; nxt = True
                    if hand == "lo" + ph[1]: break
            d.ctrl[self.act] = cmd
            self.pump(d)
            if ph == "S1": self.pump.wind = np.radians(v["wind1"])
            elif ph == "S2": self.pump.wind = 0.0
            elif ph == "S3": self.pump.wind = np.radians(v["wind3"])
            elif ph == "S4": self.pump.wind = np.radians(v["wind4"])
            elif ph == "F0": self.pump.wind = np.radians(v["wind0"])
            self.motor(d); mujoco.mj_step(m, d)
            if record is not None and int(round(d.time / m.opt.timestep)) % 50 == 0: record.append((d.time, d.qpos.copy()))
            a = self.tilt(); ang += (a - prev + np.pi) % (2 * np.pi) - np.pi; prev = a
            if nxt:
                k += 1; t0 = d.time; A0 = float(target)  # the path starts from the last target (as flip3 / land.py)
                if ph == "F2":  # flip done: count the tilt from upright again, joint angle back near 0
                    self._unwrap(); A0 = float(d.qpos[self.q])
                    out["flip_deg"] = float(np.degrees(ang)); ang -= 2 * np.pi * np.round(ang / (2 * np.pi))
                    for key in ("c3", "b3", "c4", "b4"): pass
        # hand over
        self.snap = dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), time=d.time, horn=getattr(self.pump, "horn", 0.0))
        up = self.up; ctl_k = CMPlacement(m, self.cfg); pump = StringPump(m, self.cfg); ctl = WithString(ctl_k, pump); ctl.reset()
        ctl_k.next_time = d.time; ctl_k.liftoff_time = getattr(self, "t_lo", d.time); ctl_k.touchdown_time = d.time
        ctl_k.stance_time = float(os.environ.get("CATCH_TS", "0.13"))
        for kk, vv in json.loads(os.environ.get("CATCH_OVR", "{}")).items(): setattr(ctl_k, kk, vv)  # e.g. catch_c_gain
        va, vr = m.joint("arm").dofadr[0], m.joint("roll").dofadr[0]
        ctl_k.a_rate = np.array([d.qvel[va], -d.qvel[vr]])  # the arm is moving at the flip landing
        if os.environ.get("VREF", "0") == "1":  # start the speed target at the robot's speed and let it ramp down to v_des
            mujoco.mj_subtreeVel(m, d); ctl_k.v_ref = d.subtree_linvel[up][:2].copy()
        t1 = d.time; tilts = []
        while d.time < t1 + T_after:
            ctl(d); mujoco.mj_step(m, d)  # CMPlacement drives its own hobby servo model
            if ctl_k.touchdown_time != getattr(self, "_last_td", None):
                self._last_td = ctl_k.touchdown_time; mujoco.mj_subtreeVel(m, d)
                out.setdefault("tds", []).append((round(d.time - t1, 3), np.round(np.degrees(ctl_k.lean_td), 1).tolist(), np.round(getattr(ctl_k, "S_td", [0, 0]), 1).tolist(),
                                                  bool(ctl_k.catching), np.round(np.degrees(ctl_k.sweep), 1).tolist(), np.round(np.degrees(ctl_k.a_td), 1).tolist(), np.round(ctl_k.v_td, 2).tolist()))
            Rm = d.xmat[up].reshape(3, 3); tilts.append(np.degrees(np.arccos(np.clip(Rm[2, 2], -1, 1))))
            if record is not None and len(tilts) % 50 == 0: record.append((d.time, d.qpos.copy()))
            if Rm[2, 2] < np.cos(np.radians(60)): out["fail"] = "after"; out["survived"] = d.time - t1; return out
        out["survived"] = T_after; out["tilt_late"] = float(max(tilts[len(tilts) // 2:])) if tilts else None
        out["hops"] = [round(a / 0.0254, 1) for _, a, _ in pump.apexes]
        return out

def run(v=None, policy=None, T_after=3.0, **kw):  # kw: record, hand (touchdown number for the CM controller)
    return Seq(dict(NOMINAL, **(v or {}), axis="pitch")).go(policy, T_after, **kw)

if __name__ == "__main__":
    os.environ.setdefault("S60", "0.08")
    r = run()
    print({k: (np.round(x, 3).tolist() if isinstance(x, np.ndarray) else x) for k, x in r.items() if k != "dec"})
