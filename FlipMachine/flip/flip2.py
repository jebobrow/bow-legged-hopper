"""Two-hop flip: start the sim at the END of a first stance (liftoff) with a chosen state, then fly, land, run a
second stance with the string pump, and fly again.  Reports how far the body has turned about the flip axis
when the CM is back down at its second-liftoff height (a flip that lands upright needs about 360 deg).

State at liftoff 1 (all about / along the flip axis):
  th1   body tilt, deg (positive = the flip direction)
  w1    body spin, deg/s (positive = the flip direction)
  vh    CM horizontal speed, m/s (positive = the way that tips the body in the flip direction)
  vz    CM vertical speed, m/s
  a1..a4 arm angle (deg, the gimbal joint for that axis) at liftoff 1, touchdown 2, liftoff 2, late in flight 2
  wind  string wind in flight 1, deg (unwinds in stance 2)
axis "pitch": flip about body/world y (motion along the bows, x).  axis "roll": about x (across the bows, y).
"""
import sys, json; import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataclasses import replace
import numpy as np, mujoco
from config.robot import INCH_TO_M, load_config
from control.string_pump import StringPump
from control.servo import HPS3527SG, MotorCurve, ServoGains
from control.measure import foot_geoms
from model.builder import build_xml
G = 9.81
DT = 2e-4


def build(v):
    cfg = load_config(); s = cfg.string
    s = replace(s, servo_s_per_60deg=v.get("s60", HPS3527SG["s_per_60deg"]), stall_torque_nm=v.get("stall", HPS3527SG["stall_nm"]),
                max_horn_rad=np.radians(v.get("cap", 80.0)), horn_radius_m=v.get("r_cm", 2.0) / 100)
    cfg = replace(cfg, string=s)
    if os.environ.get("S60"): cfg = replace(cfg, arm=replace(cfg.arm, servo_s_per_60deg=float(os.environ["S60"])))
    if os.environ.get("STALL"): cfg = replace(cfg, arm=replace(cfg.arm, servo_stall_nm=float(os.environ["STALL"]), max_torque_nm=float(os.environ["STALL"])))
    m = mujoco.MjModel.from_xml_string(build_xml(cfg, dt=DT, string=True))
    return cfg, m


class Run:
    def __init__(self, v, cfg=None, m=None):
        self.v = v
        if m is None:
            cfg, m = build(v)
        self.cfg, self.m = cfg, m
        self.d = mujoco.MjData(m)
        self.up = m.body("upper").id; self.foot = m.body("foot").id
        self.fg = foot_geoms(m)
        self.floor = m.geom("floor").id
        pitch = v.get("axis", "pitch") == "pitch"
        self.pitch = pitch
        self.axis = np.array([0.0, 1.0, 0.0]) if pitch else np.array([1.0, 0.0, 0.0])
        self.hdir = np.array([1.0, 0.0, 0.0]) if pitch else np.array([0.0, -1.0, 0.0])  # tipping this way turns +axis
        self.jname = "arm" if pitch else "roll"
        self.act = m.actuator(self.jname + "_servo").id
        self.other_act = m.actuator(("roll" if pitch else "arm") + "_servo").id
        self.q = m.joint(self.jname).qposadr[0]
        if v.get("servo_hz"):  # stiffer gimbal servos: PD tuned to servo_hz / servo_zeta with the body free (flight)
            ref = m.actuator("arm_servo").id
            kp0 = float(m.actuator_gainprm[ref, 0]); I = kp0 / (2 * np.pi * 3.0) ** 2  # sim default is 3 Hz in flight
            kp = I * (2 * np.pi * v["servo_hz"]) ** 2; kv = 2 * v.get("servo_zeta", 0.7) * np.sqrt(kp * I)
            for a in (m.actuator("arm_servo").id, m.actuator("roll_servo").id):
                m.actuator_gainprm[a, 0] = kp; m.actuator_biasprm[a, 1] = -kp; m.actuator_biasprm[a, 2] = -kv
        self.servos = [ServoGains(m, m.actuator("arm_servo").id), ServoGains(m, m.actuator("roll_servo").id)]
        self.motor = MotorCurve(m, [m.actuator("arm_servo").id, m.actuator("roll_servo").id], **HPS3527SG)
        if cfg.arm.hobby:  # stiff hobby servo (robot.json default): frame, delay and motor curve; it cannot change stiffness
            from control.servo import HobbyServo
            self.servos = []
            self.motor = HobbyServo(m, cfg.arm)
        self.pump = StringPump(m, cfg, hop_height_in=10.0)

    def tilt(self):
        z = self.d.xmat[self.up].reshape(3, 3)[:, 2]
        return np.arctan2(z[0], z[2]) if self.pitch else np.arctan2(-z[1], z[2])

    def contacts(self):
        d = self.d; n = d.ncon
        if n == 0: return False, False
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
        other = np.where(g1 == self.floor, g2, np.where(g2 == self.floor, g1, -1))
        other = other[other >= 0]
        foot = bool(self.fg[other].any()) if other.size else False
        crash = bool((~self.fg[other]).any()) if other.size else False
        return foot, crash

    def setup(self):
        v, m, d = self.v, self.m, self.d
        mujoco.mj_resetData(m, d)
        self.pump.reset()
        self.motor.reset()
        rq = m.joint("root").qposadr[0]; rv = m.joint("root").dofadr[0]
        th = np.radians(v.get("th1", 0.0))
        quat = np.zeros(4); mujoco.mju_axisAngle2Quat(quat, self.axis, th)
        d.qpos[rq + 3:rq + 7] = quat
        a1 = np.radians(v.get("a1", 0.0))
        d.qpos[self.q] = a1
        d.ctrl[self.act] = a1; d.ctrl[self.other_act] = 0.0
        mujoco.mj_forward(m, d)
        lowest = d.xpos[self.foot][2] - self.cfg.foot.radius_m
        d.qpos[rq + 2] += 0.002 - lowest
        mujoco.mj_forward(m, d)
        # velocities: CM velocity and body spin as asked
        w = np.radians(v.get("w1", 0.0)) * self.axis
        R = d.xmat[self.up].reshape(3, 3)
        d.qvel[rv + 3:rv + 6] = R.T @ w
        vcm = v.get("vh", 0.0) * self.hdir + np.array([0, 0, v.get("vz", 2.0)])
        d.qvel[rv:rv + 3] = 0.0
        mujoco.mj_forward(m, d); mujoco.mj_subtreeVel(m, d)
        d.qvel[rv:rv + 3] = vcm - d.subtree_linvel[self.up]  # free-joint linear velocity is world frame
        mujoco.mj_forward(m, d)
        self.pump.contact.reset(False); self.pump.horn_cmd = np.radians(v.get("wind", 80.0)); self.pump.wind = self.pump.horn_cmd
        self.pump.integral = self.pump.wind

    def go(self, t_max=2.0):
        v, m, d = self.v, self.m, self.d
        self.setup()
        phase = "flight1"; prev = self.tilt(); ang = prev
        A = [np.radians(v.get(k, 0.0)) for k in ("a1", "a2", "a3", "a4")]
        T1 = 2 * v.get("vz", 2.0) / G
        out = dict(crash=None, th_td2=None, th_lo2=None, th_down=None, max_th=None, L_lo2=None, vz_lo2=None, vh_lo2=None)
        hold = v.get("hold", 4.0)
        log = []
        t_td = t_lo = None; z_lo = None
        while d.time < t_max:
            foot, crash = self.contacts()
            if crash and phase != "flight2":
                out["crash"] = phase; break
            if phase == "flight1":
                fr = min(d.time / (v.get("f1_frac", 0.6) * T1), 1.0)
                cmd = A[0] + (A[1] - A[0]) * 0.5 * (1 - np.cos(np.pi * fr))
                if v.get("fb1") and getattr(self, "nominal", None) is not None:
                    # flight-1 feedback: the arm turns the body back onto the nominal tilt path (body ~ -0.6 x arm)
                    tn = np.interp(d.time, self.nominal[:, 0], self.nominal[:, 1])
                    cmd += v["fb1"] * (np.degrees(ang) - tn) * np.pi / 180
                    lim = np.radians(v.get("arm_lim", 29.0)); cmd = float(np.clip(cmd, -lim, lim))
                if foot and d.time > 0.02:
                    phase = "stance2"; t_td = d.time; out["th_td2"] = np.degrees(ang)
                    for s in self.servos: s.scale(hold)
            elif phase == "stance2":
                fr = min(max(d.time - t_td - v.get("s_delay", 0.0), 0.0) / v.get("s_ramp", 0.05), 1.0)
                cmd = A[1] + (A[2] - A[1]) * 0.5 * (1 - np.cos(np.pi * fr))
                if not foot and d.time - t_td > 0.03:
                    # contact can chatter at touchdown; take liftoff when the foot is clear by 1 mm
                    if d.xpos[self.foot][2] - self.cfg.foot.radius_m > 0.001:
                        phase = "flight2"; t_lo = d.time; out["th_lo2"] = np.degrees(ang)
                        for s in self.servos: s.scale(1.0)
                        mujoco.mj_subtreeVel(m, d)
                        out["L_lo2"] = float(d.subtree_angmom[self.up] @ self.axis)
                        vv = d.subtree_linvel[self.up]; out["vz_lo2"] = float(vv[2]); out["vh_lo2"] = float(vv @ self.hdir)
                        z_lo = float(d.subtree_com[self.up][2])
                if d.time - t_td > 0.6:
                    out["crash"] = "stuck"; break
            elif phase == "flight2":
                fr = min((d.time - t_lo) / v.get("f2_s", 0.25), 1.0)
                cmd = A[2] + (A[3] - A[2]) * 0.5 * (1 - np.cos(np.pi * fr))
                if out["th_down"] is None and d.subtree_com[self.up][2] < z_lo and d.time - t_lo > 0.05:
                    out["th_down"] = np.degrees(ang)
                if (foot and d.time - t_lo > 0.05) or crash:
                    out["th_contact"] = np.degrees(ang); out["on_foot"] = bool(foot and not crash)
                    out["t_flight2"] = d.time - t_lo; phase = "done"; break
            d.ctrl[self.act] = cmd
            self.pump(d); self.motor(d)
            mujoco.mj_step(m, d)
            if getattr(self, "rec", None) is not None and (not self.rec or d.time - self.rec[-1][0] >= 0.001 - 1e-9):
                self.rec.append((d.time, d.qpos.copy(), phase))
            self.arm_max = max(getattr(self, 'arm_max', 0.0), abs(float(d.qpos[self.q])))
            a = self.tilt(); ang += (a - prev + np.pi) % (2 * np.pi) - np.pi; prev = a
            if len(log) == 0 or d.time - log[-1][0] > 0.002:
                log.append((d.time, np.degrees(ang), float(d.subtree_com[self.up][2]), phase))
        out["max_th"] = max(x[1] for x in log) if log else None
        out["phase"] = phase
        out["stance_s"] = (t_lo - t_td) if t_lo and t_td else None
        out["string_peak_nm"] = float(np.max(self.pump.log.torque)) if self.pump.log.torque else 0.0
        out["arm_max_deg"] = float(np.degrees(getattr(self, "arm_max", 0.0)))
        self.log = log
        return out


def flight(v, t_max=3.0):
    """Only the ballistic flight from a liftoff state: tilt when the CM is back at its liftoff height,
    when the foot first touches, and whether anything else hits the floor first."""
    r = Run(v); m, d = r.m, r.d
    v = dict(v); v.setdefault("wind", 0.0)
    r.v = v; r.setup()
    mujoco.mj_subtreeVel(m, d)
    z0 = float(d.subtree_com[r.up][2]); L0 = float(d.subtree_angmom[r.up] @ r.axis)
    A1, A2 = np.radians(v.get("a1", 0.0)), np.radians(v.get("a2", 0.0))
    T = 2 * v.get("vz", 2.0) / G
    prev = r.tilt(); ang = prev; out = dict(L0=L0, th_down=None, th_foot=None, crash=None, t_down=None)
    while d.time < t_max:
        fr = min(max(d.time - v.get("f_delay", 0.0), 0.0) / (v.get("f_frac", 0.8) * T), 1.0)
        d.ctrl[r.act] = A1 + (A2 - A1) * 0.5 * (1 - np.cos(np.pi * fr))
        r.pump(d); r.motor(d)
        mujoco.mj_step(m, d)
        a = r.tilt(); ang += (a - prev + np.pi) % (2 * np.pi) - np.pi; prev = a
        foot, crash = r.contacts()
        if crash:
            out["crash"] = round(float(np.degrees(ang)), 1); out["th_contact"] = float(np.degrees(ang)); out["t_contact"] = float(d.time); break
        if out["th_down"] is None and d.time > 0.05 and d.subtree_com[r.up][2] < z0:
            out["th_down"] = float(np.degrees(ang)); out["t_down"] = float(d.time)
        if foot and d.time > 0.05:
            out["th_foot"] = float(np.degrees(ang)); out["t_foot"] = float(d.time)
            out["th_contact"] = out["th_foot"]; out["t_contact"] = out["t_foot"]; break
    return out


def run(v):
    if v.get("mode") == "flight":
        return flight(v)
    return Run(v).go()


if __name__ == "__main__":
    from multiprocessing import Pool
    V = json.loads(sys.argv[1])
    with Pool(4) as p: R = p.map(run, list(V.values()))
    for n, r in zip(V, R): print(n, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()}, flush=True)
