"""Three hops: start at liftoff of hop 0 with a NORMAL hopping state (in place or running), then
flight 0 -> stance 1 -> flight 1 -> stance 2 -> flip flight.  The arm and the string wind are programmed
through both stances; the search (search3.py) looks for a program that flips.

Arm program (deg, joint for the flip axis): b0 at the end of flight 0 (reached at f0 of the flight),
c1 thrown in stance 1 (after d1 s, over r1 s), b1 in flight 1 (by f1), c2 in stance 2 (d2, r2), e in flight 2.
wind0 / wind1: string wind in flight 0 / flight 1 (unwinds in the stance after).  hold: stance servo stiffness x.
Start state: vz0, vh0 (m/s), th0 (deg), w0 (deg/s), arm at a0 (deg).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from flip2 import Run, G


class Run3(Run):
    def go3(self, t_max=3.0):
        v = self.v
        base = dict(v); base.update(th1=v.get("th0", 0.0), w1=v.get("w0", 0.0), vh=v.get("vh0", 0.0), vz=v.get("vz0", 2.2),
                                    a1=v.get("a0", 0.0), wind=v.get("wind0", 60.0))
        self.v = base; self.setup(); self.v = v
        m, d = self.m, self.d
        R = lambda k: np.radians(v.get(k, 0.0))
        seq = [  # (phase, from, to, timing)
            ("flight0", R("a0"), R("b0")), ("stance1", R("b0"), R("c1")), ("flight1", R("c1"), R("b1")),
            ("stance2", R("b1"), R("c2")), ("flight2", R("c2"), R("e"))]
        k = 0; t0 = 0.0; Tf = 2 * v.get("vz0", 2.2) / G
        prev = self.tilt(); ang = prev
        out = dict(crash=None); hold = v.get("hold", 4.0)
        while d.time < t_max:
            foot, crash = self.contacts()
            ph, A0, A1 = seq[k]
            if crash and ph != "flight2":
                out["crash"] = ph; break
            el = d.time - t0
            if ph.startswith("flight"):
                dur = (v.get("f0", 0.6) * Tf) if ph == "flight0" else (v.get("f1", 0.6) * Tf1 if ph == "flight1" else v.get("f2_s", 0.25))
                fr = min(el / max(dur, 1e-3), 1.0)
            else:
                i = ph[-1]
                fr = min(max(el - v.get("d" + i, 0.0), 0.0) / v.get("r" + i, 0.05), 1.0)
            cmd = A0 + (A1 - A0) * 0.5 * (1 - np.cos(np.pi * fr))
            nxt = None
            if ph == "flight2" and crash:
                out["th_contact"] = float(np.degrees(ang)); out["on_foot"] = False; out["t_flight2"] = el; break
            if ph.startswith("flight") and foot and el > 0.02:
                if ph == "flight2":
                    out["th_contact"] = float(np.degrees(ang)); out["on_foot"] = bool(not crash); out["t_flight2"] = el; break
                nxt = "stance"
                out["th_td" + str(int(ph[-1]) + 1)] = float(np.degrees(ang))
                for s in self.servos: s.scale(hold)
            elif ph.startswith("stance"):
                if el > 0.6: out["crash"] = "stuck"; break
                if not foot and el > 0.03 and d.xpos[self.foot][2] - self.cfg.foot.radius_m > 0.001:
                    nxt = "flight"; i = ph[-1]
                    for s in self.servos: s.scale(1.0)
                    mujoco.mj_subtreeVel(m, d)
                    vv = d.subtree_linvel[self.up]
                    out["L_lo" + i] = float(d.subtree_angmom[self.up] @ self.axis)
                    out["vz_lo" + i] = float(vv[2]); out["vh_lo" + i] = float(vv @ self.hdir); out["th_lo" + i] = float(np.degrees(ang))
                    out["stance" + i + "_s"] = el
                    if i == "1": Tf1 = 2 * max(vv[2], 0.3) / G
            d.ctrl[self.act] = cmd
            self.pump(d)
            if ph == "stance1": self.pump.wind = np.radians(v.get("wind1", 60.0))
            elif ph == "stance2": self.pump.wind = 0.0
            self.motor(d)
            mujoco.mj_step(m, d)
            if getattr(self, "rec", None) is not None and (not self.rec or d.time - self.rec[-1][0] >= 0.001 - 1e-9):
                self.rec.append((d.time, d.qpos.copy(), ph))
            self.arm_max = max(getattr(self, 'arm_max', 0.0), abs(float(d.qpos[self.q])))
            if ph != "flight2": self.arm_max_pre = max(getattr(self, 'arm_max_pre', 0.0), abs(float(d.qpos[self.q])))
            a = self.tilt(); ang += (a - prev + np.pi) % (2 * np.pi) - np.pi; prev = a
            if nxt:
                k += 1; t0 = d.time
        out["string_peak_nm"] = float(np.max(self.pump.log.torque)) if self.pump.log.torque else 0.0
        out["arm_max_deg"] = float(np.degrees(getattr(self, "arm_max", 0.0)))
        out["arm_max_pre_deg"] = float(np.degrees(getattr(self, "arm_max_pre", 0.0)))
        out["arm_end_deg"] = float(np.degrees(d.qpos[self.q]))
        return out
