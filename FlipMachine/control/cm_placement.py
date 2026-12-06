"""CM-placement hopping controller for the gimbal arm: put the foot where it should be under the CM at touchdown.

The same controller as 2Dversion/control/cm_placement.py, on both gimbal axes
at once.

The arm hangs down, so for small swings its tip deflection is a 2D vector,
a = [alpha, -beta] in the body frame (control/measure.py, arm_deflection;
positive moves the tip toward -x / -y).  Everything below is a 2D vector in a
level frame that turns with the body's heading (yaw), so a spinning body does
not mix the axes.

In the air the body with its leg (bows taken as rigid) and the arm keep their
total angular momentum, so for each axis

    lean + eps * a = (its value now) + spin * t                            (1)

(lean: which way the body top leans; eps: body turn per unit arm swing).  The
foot's horizontal offset from the CM depends only on the lean and the arm:

    d = x_cm - x_foot ~= L_c * lean - c_a * a                                (2)

At touchdown we want the foot f* ahead of the CM (d = -f*):

    f* = v T_s / 2 + k_v (v - v_ref - v_int) + k_a a_k                      (3)

(v: CM velocity, T_s: last stance time, a_k: arm deflection when the flight's
plan was made), plus k_spin * spin.  k_spin is +0.005 m per rad/s for normal
flights and -0.0025 for short ones (low hops), blended by the flight's length:
the positive gain overcorrects on short flights and, after a hard push, locks
the robot into low hops with the spin flipping sign every hop.  Putting (1) into (2) at touchdown, t_r from now:

    a_td = a + (d + L_c * spin * t_r + f*) / (L_c * eps + c_a)              (4)

worked out every control step from the measured d, L_c, spin and t_r.  The
foot target f* is a world direction, so it is turned into the heading the body
will have at touchdown (yaw now + yaw rate * t_r): the body keeps turning in the
air, and without this a spinning robot puts its foot off to the side, which
spins it up more.  The yaw rate leaves out the turn the arm's own path causes
(yaw change = -``arm_yaw_per_circulation`` * integral of a x da).  Each
servo follows a quintic path from its angle at the decision to its touchdown
angle, and is given the command that makes a second-order servo follow it
exactly, u = r + (2 zeta / wn) r' + r'' / wn^2.

The robot steers by velocity alone: v_des sets the travel direction whatever
way the body faces, and the heading is left free.  ``max_speed_m_s`` gives a
fast direction (along the bows) and a slow one (across): the speed target is
scaled down onto that ellipse in the present heading frame.  With
``travel_along_bows_only`` the speed target is instead the part of v_des along
the body's heading, forward or back.

Sideways travel: v_des is the velocity to hold.  The target v_ref moves
toward it at ``speed_change_m_s2``, and once per hop the speed integral
v_int += ``speed_integral_per_hop`` * (v_ref - v) is added to it.  In each
stance the arm tip swings ``stance_swing_s`` * v_ref toward the direction of
travel (half-cosine over the stance), which lets the ground take out the
backward pitch each stance gives a moving robot.  The swing's across-bows part
is scaled by ``stance_swing_across_scale``: with the full swing, travel at an
angle to the bows twists the robot each stance (the leg is stiffer across the
bows), and 0.85 takes out most of it.

In stance both servos hold their touchdown angles (plus the swing),
``stance_hold_gain`` times stiffer than in the air (control/servo.py): with the
flight gains the 10 g landing swings the arm back and the robot falls in a
few hops.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

import mujoco
import numpy as np

from config.robot import PROJECT_ROOT, HopperConfig
from control.measure import ContactDebounce, arm_deflection, foot_contact, foot_geoms, tail_effectiveness
from control.servo import ServoGains

CM_PARAMS_PATH = PROJECT_ROOT / "config" / "cm_placement_params.json"
G = 9.81


def load_cm_params(path: str | Path = CM_PARAMS_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def arm_cm_shift(model: mujoco.MjModel) -> float:
    """c_a: horizontal CM shift per radian of arm swing (arm hanging straight down), m/rad."""
    data = mujoco.MjData(model)
    arm = model.body("arm").id
    mujoco.mj_forward(model, data)
    lever = float(data.xanchor[model.joint("arm").id][2] - data.xipos[arm][2])  # arm hinge to arm CM, downward
    return float(model.body_subtreemass[arm] * lever / model.body_subtreemass[model.body("upper").id])


def wrap(angle: float) -> float:
    return float(np.angle(np.exp(1j * angle)))


def quintic(tau: float) -> tuple[float, float, float]:
    """Smooth 0-to-1 step and its first two derivatives (per unit tau): zero speed and acceleration at both ends."""
    return (tau**3 * (10 - 15 * tau + 6 * tau**2), 30 * tau**2 * (1 - tau) ** 2,
            60 * tau * (1 - tau) * (1 - 2 * tau))


class CMPlacement:
    def __init__(self, model: mujoco.MjModel, cfg: HopperConfig, params: Optional[Mapping[str, Any]] = None):
        p = dict(params or load_cm_params())
        if not cfg.arm.hobby:  # the soft servo models ('pd', 'series') keep the CM-placement flight law and their own stance settings
            p.update(p.get("soft_servo_params", {}))
            p.pop("stance_map", None)
        self.model = model
        self.period = 1.0 / float(p["rate_hz"])
        self.delay = float(p["decision_delay_s"])
        self.freeze = float(p["freeze_s"])
        self.k_v = float(p["k_v_s"])
        self.k_a = float(p["k_a_m_per_rad"])
        k_ab = p.get("k_a_body_m_per_rad")  # optional [along the bows, across] in the heading frame; replaces k_a
        self.k_a_body = None if k_ab is None else np.asarray(k_ab, float)
        self.k_s = float(p.get("k_spin_m_per_rad_s", 0.0))  # foot offset per rad/s of body spin
        # Short flights (low hops) use their own spin gain, blended in over spin_gain_flight_s [short, normal].
        self.k_s_short = float(p.get("k_spin_short_flight_m_per_rad_s", self.k_s))
        # Spin gain scale along / across the bows (heading frame x, y): [1, 1] is the gain above on both.
        self.k_s_axis = np.asarray(p.get("k_spin_axis_scale", [1.0, 1.0]), dtype=float)
        self.spin_flight = p.get("spin_gain_flight_s", [0.3, 0.38])
        self.k_att = float(p.get("stance_attitude_gain", 0.0))
        self.k_swing_turn = float(p.get("swing_turn_per_yaw_rate_s", 0.0))  # stance swing turned by this x yaw rate
        self.max_swing_turn = float(p.get("max_swing_turn_rad", 0.5))
        self.k_offset_swing = float(p.get("stance_offset_swing", 0.0))  # stance: arm swings this x its along-bows offset
        # Stance spin control for a stiff servo (stance_map): measured stance map, per axis (along, across bows),
        # from touchdown lean, arm deflection (deg), speed (m/s) and the arm's stance sweep D (deg) to the liftoff
        # angular momentum S (1e-3 N*m*s), lean and arm deflection.  The sweep is picked so that the next flight
        # takes lean + eps a (c) back toward zero: S = -stance_c_gain * c_after * I / T_flight.
        sm = p.get("stance_map")
        self.stance_map = None if sm is None else {k: np.asarray(v, float) for k, v in sm.items() if not k.endswith("note")}
        self.c_gain = float(p.get("stance_c_gain", 0.5))
        # Optional catch map (landing from a flip, big touchdown spin): like the stance map, with one more
        # column, the touchdown angular momentum S_td (1e-3 N*m*s, heading frame); used when |S_td| along the
        # bows is over catch_spin, with the sweep clipped at catch_max_sweep_deg.
        cm = p.get("catch_map")
        self.catch_map = None if cm is None else {k: np.asarray(v, float) for k, v in cm.items() if not k.endswith("note")}
        self.catch_spin = float(p.get("catch_spin", 15.0))
        self.catch_max = float(p.get("catch_max_sweep_deg", 45.0))
        self.catch_c_gain = float(p.get("catch_c_gain", self.c_gain if cm is None else 0.5))
        self.catching = False
        cp = p.get("catch_poly")  # cubic catch model along the bows (better than the linear catch map)
        self.catch_poly = None if cp is None else dict(mu=np.asarray(cp["mu"]), sd=np.asarray(cp["sd"]), W=np.asarray(cp["W"]))
        if cp is not None and self.catch_map is None: self.catch_map = {}
        self.max_sweep = float(p.get("max_stance_sweep_deg", 15.0))
        self.flight_map = bool(p.get("flight_map", False)) and self.stance_map is not None
        self.map_v_gain = float(p.get("map_speed_gain", 0.5))
        self.max_arm_td = np.radians(float(p.get("max_arm_touchdown_deg", 25.0)))
        self.flight_time_est = 0.43  # updated at each touchdown
        self.inertia = float(p.get("body_inertia_kg_m2", 0.0113))
        self.sweep = np.zeros(2)
        self.recenter = float(p.get("stance_recenter", 0.0))  # stance: arm moves this share of the way back to center
        self.v_des = np.asarray(p.get("v_des_m_s", [0.0, 0.0]), dtype=float)  # [toward world +x, +y]
        self.max_accel = float(p.get("speed_change_m_s2", 0.25))  # the speed target moves toward v_des this fast
        self.k_i = float(p.get("speed_integral_per_hop", 0.0))  # fraction of the speed error added to the target each hop
        self.swing_per_speed = float(p.get("stance_swing_s", 0.0))  # stance arm swing, rad per m/s of v_ref
        self.swing_across = float(p.get("stance_swing_across_scale", 1.0))  # scale on the swing's body-y part
        self.k_turn = float(p.get("arm_yaw_per_circulation", 0.0))  # body yaw per unit of integral a x da (rad per rad^2)
        self.k_yaw = float(p.get("spin_foot_offset_m_s", 0.0))  # foot to the left of travel per rad/s of yaw rate
        self.max_yaw_offset = float(p.get("max_spin_foot_offset_m", 0.004))
        self.min_yaw_speed = float(p.get("spin_damping_min_speed_m_s", 0.15))
        self.yaw_offset = 0.0
        # Optional: travel only along the bows (v_des projected on the body's heading), for a leg that cannot travel
        # across them (the first bottom-mount design).
        self.along_only = bool(p.get("travel_along_bows_only", False))
        # Fast and slow direction: speed limits [along the bows, across them], applied in the present heading frame.
        v_max = p.get("max_speed_m_s")
        self.v_max = None if v_max is None else np.asarray(v_max, float)
        self.hold_gain = float(p.get("stance_hold_gain", 1.0))
        # Touchdown time: from the measured foot height ("foot_height"), or by dead reckoning from the
        # liftoff ("liftoff": time since liftoff and the liftoff speed, landing assumed at the liftoff level).
        self.td_from = str(p.get("touchdown_time_from", "foot_height"))
        # Retraction: after the freeze the arm keeps moving at this x the rate that holds the foot spot,
        # so a landing earlier or later than predicted still puts the foot about where it was planned.
        self.k_ret = float(p.get("retraction_gain", 0.0))
        self.max_ret_s = float(p.get("max_retraction_s", 0.1))
        self.ground_z = 0.0  # floor height under the foot (a terrain test sets it: a perfect range finder)
        self.imu = None  # an ImuEstimator (control/imu_estimator.py): contact and liftoff speed from the accelerometer only
        self.servo_range = 1.5  # rad; the gimbal servos are only limited by their joint stops
        self.wn = 2.0 * np.pi * cfg.arm.servo_wn_hz
        self.zeta = cfg.arm.servo_zeta
        self.hw = None  # the servos' electronics and motor (frame, delay, torque-speed line) for a hobby servo
        self.lead = 0.0  # command this far ahead on the planned path to make up for the servo's delay
        self.series = cfg.arm.series
        if cfg.arm.series:  # stiff servo + torsion spring: the spring sets the arm's response, the horn leads it
            from model.builder import arm_flight_inertia
            from control.servo import SeriesServo
            i_eff = arm_flight_inertia(model)
            a = model.actuator("arm_servo").id
            kp, kv = float(model.actuator_gainprm[a, 0]), float(-model.actuator_biasprm[a, 2])
            self.wn, self.zeta = float(np.sqrt(kp / i_eff)), float(kv / (2.0 * np.sqrt(kp * i_eff)))
            self.hw = SeriesServo(model, cfg.arm)
            horn_lag = self.hw.kv / self.hw.kp  # the servo's own loop on its rotor
            self.lead = float(p.get("servo_lead_s", cfg.arm.servo_delay_s + 0.5 * cfg.arm.servo_frame_s + horn_lag))
        if cfg.arm.hobby:
            from model.builder import arm_flight_inertia
            from control.servo import HobbyServo
            i_eff = arm_flight_inertia(model)
            a = model.actuator("arm_servo").id
            kp, kv = float(model.actuator_gainprm[a, 0]), float(-model.actuator_biasprm[a, 2])
            self.wn, self.zeta = float(np.sqrt(kp / i_eff)), float(kv / (2.0 * np.sqrt(kp * i_eff)))
            self.hw = HobbyServo(model, cfg.arm)
            self.lead = float(p.get("servo_lead_s", cfg.arm.servo_delay_s + 0.5 * cfg.arm.servo_frame_s))

        self.upper = model.body("upper").id
        self.foot = model.body("foot").id
        self.foot_radius = cfg.foot.radius_m
        self.root_v = int(model.joint("root").dofadr[0])
        self.roll_q = int(model.joint("roll").qposadr[0])
        self.arm_q = int(model.joint("arm").qposadr[0])
        self.arm_act = model.actuator("arm_servo").id
        self.roll_act = model.actuator("roll_servo").id
        if cfg.arm.hobby or cfg.arm.series:
            self.servos = []  # a hobby servo cannot change its stiffness (nor can a spring)
        else:
            self.servos = [ServoGains(model, self.arm_act), ServoGains(model, self.roll_act)]
        self.foot_geoms = foot_geoms(model)
        self.contact = ContactDebounce()
        self.eps = float(np.mean(tail_effectiveness(model)))  # the two axes differ by ~3%
        self.c_a = arm_cm_shift(model)
        self.reset()

    def _arm_term(self, to_world: np.ndarray) -> np.ndarray:
        """Foot offset that brings the arm back to center: k_a a_k, or per heading-frame axis."""
        if self.k_a_body is None:
            return self.k_a * self.plan_a
        return to_world @ (self.k_a_body * (to_world.T @ self.plan_a))

    def reset(self) -> None:
        self.hold_servos(1.0)
        if self.hw is not None:
            self.hw.reset()
        if self.imu is not None:
            self.imu.reset()
        self.td_predicted = None  # touchdown time predicted when the flight's plan was made
        self.next_time = 0.0
        self.stance = False
        self.contact.reset(False)
        self.liftoff_time = 0.0  # the release counts as a liftoff
        self.touchdown_time = 0.0
        self.stance_time = 0.1  # until the first stance is measured
        self.stance_time_before = self.stance_time
        self.at_liftoff: Optional[np.ndarray] = None
        self.joints_at_liftoff = np.zeros(2)  # [alpha, roll]
        self.yaw_at_liftoff = 0.0
        self.circulation = 0.0  # integral of a x da since liftoff (body frame)
        self.prev_a: Optional[np.ndarray] = None
        self.yaw_rate = 0.0
        self.hold = np.zeros(2)
        self.lean_td = np.zeros(2)
        self.v_td = np.zeros(2)
        self._a_last = None
        self.a_rate = np.zeros(2)
        self.a_td = np.zeros(2)
        self.decided = False
        self.lo = None  # dead reckoning from liftoff: (time, CM vz, foot height, CM height over the foot)
        self.ret_t0 = None  # retraction: predicted touchdown time when the target froze
        self.ret_w = np.zeros(2)  # retraction rate, joint space (rad/s)
        self.plan_time = 0.0
        self.plan_joints = np.zeros(2)
        self.plan_a = np.zeros(2)
        self.joints_td = np.zeros(2)
        self.spin = np.zeros(2)
        self.v_ref = np.zeros(2)  # speed target, moving toward v_des at speed_change_m_s2
        self.v_int = np.zeros(2)  # speed integral: added to v_ref
        self.arm_cmd = 0.0
        self.roll_cmd = 0.0
        self.history: list = []  # per flight, at the decision: (time, v, lean, spin, a, foot target f*, a_td), heading frame

    def map_terms(self, name: str, lean: np.ndarray, a: np.ndarray, v: np.ndarray, a_rate: np.ndarray):
        """One stance-map output per axis (heading frame) without the sweep, and its slope per deg of sweep D.
        Columns: lean, a (deg), v (m/s), 1, D (deg), arm rate (deg/s); a speed-scheduled map has five more,
        each times the speed along the bows s = |v_along|: v, lean, a, D, 1."""
        M = self.stance_map[name]
        base = M[:, 0] * np.degrees(lean) + M[:, 1] * np.degrees(a) + M[:, 2] * v + M[:, 3]
        kD = M[:, 4].copy()
        if M.shape[1] > 5:  # arm still moving at touchdown
            base = base + M[:, 5] * np.degrees(a_rate)
        if M.shape[1] > 10:  # speed-scheduled: the running stride
            s = abs(float(v[0]))
            base = base + s * (M[:, 6] * v + M[:, 7] * np.degrees(lean) + M[:, 8] * np.degrees(a) + M[:, 10])
            kD = kD + s * M[:, 9]
        return base, kD

    def stance_sweep(self, lean: np.ndarray, a: np.ndarray, v: np.ndarray, a_rate: np.ndarray) -> np.ndarray:
        """Arm sweep over the stance (deflection, rad, heading frame) from the stance map."""
        S0, kS = self.map_terms("S", lean, a, v, a_rate)
        l0, kl = self.map_terms("lean", lean, a, v, a_rate)
        a0, ka = self.map_terms("a", lean, a, v, a_rate)
        c0, kc = l0 + self.eps * a0, kl + self.eps * ka
        T = max(self.flight_time_est, 0.1)
        kappa = self.c_gain * np.radians(1.0) * self.inertia * 1000.0 / T  # S (1e-3 N*m*s) per deg of c to remove
        D = -(S0 + kappa * c0) / (kS + kappa * kc)
        return np.radians(np.clip(D, -self.max_sweep, self.max_sweep))

    def catch_poly_D(self, lean, a, a_rate, S_td):
        """Along-bows catch sweep (deg) from the cubic model: the D on a grid that best meets
        S = -catch_c_gain * c_after * I / T_flight (smallest such D if several)."""
        P = self.catch_poly; D = np.linspace(-self.catch_max, self.catch_max, 121)
        X = np.c_[np.full_like(D, np.degrees(lean[0])), np.full_like(D, np.degrees(a[0])), np.full_like(D, np.degrees(a_rate[0])), np.full_like(D, S_td[0]), D]
        Z = (X - P["mu"]) / P["sd"]; n = Z.shape[1]
        F = [np.ones(len(Z))] + [Z[:, i] for i in range(n)]
        F += [Z[:, i] * Z[:, j] for i in range(n) for j in range(i, n)]
        F += [Z[:, i] * Z[:, j] * Z[:, k] for i in range(n) for j in range(i, n) for k in range(j, n)]
        Y = np.array(F).T @ P["W"]
        T = max(self.flight_time_est, 0.1)
        kappa = self.catch_c_gain * np.radians(1.0) * self.inertia[0] * 1000.0 / T if np.ndim(self.inertia) else self.catch_c_gain * np.radians(1.0) * self.inertia * 1000.0 / T
        g = Y[:, 0] + kappa * (Y[:, 1] + self.eps[0] * Y[:, 2] if np.ndim(self.eps) else Y[:, 1] + self.eps * Y[:, 2])
        return float(D[np.argmin(np.abs(g) + 1e-3 * np.abs(D))])

    def catch_sweep(self, lean, a, v, a_rate, S_td):
        """Arm sweep (rad, heading frame) for a landing with big spin, from the catch map: liftoff spin
        S = -catch_c_gain * c_after * I / T_flight, as stance_sweep."""
        if self.catch_poly is not None:
            D = np.zeros(2); D[0] = np.radians(self.catch_poly_D(lean, a, a_rate, S_td))
            if self.stance_map is not None: D[1] = self.stance_sweep(lean, a, v, a_rate)[1]
            return D
        def terms(name):
            M = self.catch_map[name]
            base = (M[:, 0] * np.degrees(lean) + M[:, 1] * np.degrees(a) + M[:, 2] * v + M[:, 3]
                    + M[:, 5] * np.degrees(a_rate) + M[:, 6] * S_td)
            return base, M[:, 4]
        S0, kS = terms("S"); l0, kl = terms("lean"); a0, ka = terms("a")
        c0, kc = l0 + self.eps * a0, kl + self.eps * ka
        T = max(self.flight_time_est, 0.1)
        kappa = self.catch_c_gain * np.radians(1.0) * self.inertia * 1000.0 / T
        D = -(S0 + kappa * c0) / (kS + kappa * kc)
        D = np.radians(np.clip(D, -self.catch_max, self.catch_max))
        if self.stance_map is not None:  # across the bows: the normal stance map (the flips are about the across axis only)
            D[1] = self.stance_sweep(lean, a, v, a_rate)[1]
        return D

    def map_v_lo(self, c_td: np.ndarray, a_td: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Liftoff speed (heading frame, m/s) the stance map predicts for touchdown with arm deflection a_td."""
        lean = c_td - self.eps * a_td
        D = np.degrees(self.stance_sweep(lean, a_td, v, np.zeros(2)))
        v0, kv = self.map_terms("v", lean, a_td, v, np.zeros(2))
        return v0 + kv * D

    def map_arm_td(self, c_td: np.ndarray, v: np.ndarray, v_tgt: np.ndarray) -> np.ndarray:
        """Arm deflection at touchdown (heading frame, rad) that takes the speed map_v_gain of the way to v_tgt."""
        goal = v + self.map_v_gain * (v_tgt - v)
        da = np.radians(1.0)
        v0 = self.map_v_lo(c_td, np.zeros(2), v)
        slope = (self.map_v_lo(c_td, np.full(2, da), v) - v0) / da
        return np.clip((goal - v0) / slope, -self.max_arm_td, self.max_arm_td)

    def hold_servos(self, gain: float) -> None:
        for servo in self.servos:
            servo.scale(gain)

    def __call__(self, data) -> None:
        if self.imu is not None:
            self.imu.update(data)
        if data.time + 1e-12 >= self.next_time:
            self.next_time += self.period
            alpha, roll = self.update(data)
            self.arm_cmd = float(np.clip(alpha, -self.servo_range, self.servo_range))
            self.roll_cmd = float(np.clip(roll, -self.servo_range, self.servo_range))
        self._send(data)

    def _send(self, data) -> None:
        data.ctrl[self.arm_act] = self.arm_cmd
        data.ctrl[self.roll_act] = self.roll_cmd
        if self.hw is not None:
            self.hw(data)

    def update(self, data) -> np.ndarray:
        """Servo commands [alpha, roll]."""
        # With a full robot estimator (control/robot_estimator.py) the attitude, arm angles and CM over the foot
        # come from it; otherwise from the sim.
        full = self.imu is not None and getattr(self.imu, "full_estimate", False)
        R = self.imu.R if full and self.imu.R is not None else data.xmat[self.upper].reshape(3, 3)
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        v_goal = self.v_des
        if self.along_only:  # travel only along the bows: the part of v_des along the body's present heading
            h = np.array([np.cos(yaw), np.sin(yaw)])
            v_goal = float(h @ self.v_des) * h
        if self.v_max is not None:  # speed limits along / across the bows: scale v_goal onto that ellipse if outside it
            c, s_ = np.cos(yaw), np.sin(yaw)
            v_body = np.array([c * v_goal[0] + s_ * v_goal[1], -s_ * v_goal[0] + c * v_goal[1]])
            r = float(np.hypot(v_body[0] / self.v_max[0], v_body[1] / self.v_max[1]))
            if r > 1.0:
                v_goal = v_goal / r
        step = self.max_accel * self.period
        dv = v_goal - self.v_ref
        self.v_ref += dv * min(1.0, step / max(np.linalg.norm(dv), 1e-12))

        to_world = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        lean = to_world.T @ np.arcsin(np.clip(R[:2, 2], -1.0, 1.0))  # body z axis tipped toward heading-frame x, y
        v_tgt = self.v_ref + self.v_int
        joints = self.imu.joints.copy() if full else np.array([data.qpos[self.arm_q], data.qpos[self.roll_q]])
        a = arm_deflection(joints[1], joints[0])
        if self._a_last is not None:  # arm deflection rate, lightly filtered
            self.a_rate += self.period / (0.004 + self.period) * ((a - self._a_last) / self.period - self.a_rate)
        self._a_last = a.copy()
        if self.at_liftoff is None:
            self.at_liftoff = lean + self.eps * a
        raw = self.imu.raw if self.imu is not None else foot_contact(data, self.foot_geoms)
        event = self.contact.update(raw, data.time)
        if event == "touchdown":  # hold the arm where it is, stiffly
            if self.liftoff_time > 0.0:
                self.flight_time_est = data.time - self.liftoff_time
            self.touchdown_time = data.time
            self.hold = joints.copy()
            self.lean_td = lean.copy()
            self.a_td = a.copy()
            mujoco.mj_subtreeVel(self.model, data)
            v_now = data.subtree_linvel[self.upper][:2].copy()
            if self.imu is not None and getattr(self.imu, "v_lo", None) is not None:
                v_now = self.imu.v_lo.copy()
            self.v_td = to_world.T @ v_now
            L_td = to_world.T @ data.subtree_angmom[self.upper][:2] * 1000.0
            self.S_td = np.array([L_td[1], -L_td[0]])
            self.catching = (self.catch_map is not None or self.catch_poly is not None) and abs(self.S_td[0]) > self.catch_spin
            if self.catching:
                self.sweep = self.catch_sweep(self.lean_td, self.a_td, self.v_td, self.a_rate, self.S_td)
            elif self.stance_map is not None:
                self.sweep = self.stance_sweep(self.lean_td, self.a_td, self.v_td, self.a_rate)
            self.hold_servos(self.hold_gain)
        elif event == "liftoff":
            self.hold_servos(1.0)
            self.stance_time, self.stance_time_before = data.time - self.touchdown_time, self.stance_time
            self.liftoff_time = data.time
            self.at_liftoff = lean + self.eps * a
            self.yaw_at_liftoff, self.circulation = yaw, 0.0
            self.joints_at_liftoff = joints.copy()
            self.decided = False
            self.ret_t0 = None
            mujoco.mj_subtreeVel(self.model, data)
            self.lo = (data.time, float(data.subtree_linvel[self.upper][2]), 0.0,
                       float(data.subtree_com[self.upper][2] - data.xpos[self.foot][2]))
            if self.imu is not None:  # the accelerometer's liftoff time and speed
                self.lo = (self.imu.t_lo, self.imu.vz0, 0.0, self.imu.L_lo)
        elif event == "resume":  # the landing bounced: the stance goes on as before
            self.hold_servos(self.hold_gain)
            self.stance_time = self.stance_time_before
        self.stance = self.contact.stance
        if self.lo is None:  # the release: dropped at rest from a known height
            foot_z = float(data.xpos[self.foot][2])
            self.lo = (data.time, 0.0, foot_z - self.foot_radius - self.ground_z,  # the drop height is known
                       self.imu.leg(data) if full else float(data.subtree_com[self.upper][2]) - foot_z)
        if self.stance:
            # Stance swing toward the direction of travel (half-cosine over the expected stance time).
            s = min((data.time - self.touchdown_time) / max(self.stance_time, self.period), 1.0)
            turn_sw = float(np.clip(self.k_swing_turn * self.yaw_rate, -self.max_swing_turn, self.max_swing_turn))
            c_sw, s_sw = np.cos(turn_sw), np.sin(turn_sw)
            v_sw = np.array([c_sw * self.v_ref[0] - s_sw * self.v_ref[1], s_sw * self.v_ref[0] + c_sw * self.v_ref[1]])
            swing = to_world.T @ (self.swing_per_speed * v_sw * 0.5 * (1.0 - np.cos(np.pi * s)))
            swing[1] *= self.swing_across
            # Travelling across the bows with the arm off center along them twists the robot; an extra
            # along-bows swing in the same direction cancels it (scaled by the across-bows speed).
            v_body = to_world.T @ self.v_ref
            swing[0] -= self.k_offset_swing * self.a_td[0] * min(abs(v_body[1]) / 0.25, 1.0) * 0.5 * (1.0 - np.cos(np.pi * s))
            ramp = 0.5 * (1.0 - np.cos(np.pi * s))
            swing += self.recenter * self.a_td * ramp
            if self.stance_map is not None:  # stance spin control: the sweep set at touchdown (stance_sweep)
                swing -= self.sweep * ramp
            # Stance attitude hold: swing the arm so the body keeps its touchdown lean (theta + eps a = const).
            turn = self.k_att * (lean - self.lean_td) / self.eps
            self.prev_a = None
            return self.hold - np.array([swing[0] - turn[0], -(swing[1] - turn[1])])  # deflection [alpha, -roll] to joints
        elapsed = data.time - self.liftoff_time
        if self.prev_a is not None:
            self.circulation += float(self.prev_a[0] * (a[1] - self.prev_a[1]) - self.prev_a[1] * (a[0] - self.prev_a[0]))
        self.prev_a = a
        if elapsed < self.delay:
            return self.joints_at_liftoff

        # Spin: the average rate of lean + eps * a since liftoff (rides over the bows' ringing).
        self.spin = (lean + self.eps * a - self.at_liftoff) / max(elapsed, self.period)
        # Yaw rate from the spin the body carries: the turn since liftoff less what the arm's path turned it.
        self.yaw_rate = (wrap(yaw - self.yaw_at_liftoff) + self.k_turn * self.circulation) / max(elapsed, self.period)
        mujoco.mj_subtreeVel(self.model, data)
        com = data.subtree_com[self.upper]
        v, vz = data.subtree_linvel[self.upper][:2].copy(), data.subtree_linvel[self.upper][2]
        if self.imu is not None and getattr(self.imu, "v_lo", None) is not None:
            v = self.imu.v_lo.copy()  # the accelerometer's liftoff velocity (constant in flight)
        foot = data.xpos[self.foot]
        cf = self.imu.cm_over_foot() if full else com - foot
        d = to_world.T @ cf[:2]
        L_c = float(cf[2])
        if self.td_from == "liftoff" or self.imu is not None:  # no ground sensing: ballistic CM from liftoff, the leg's own length now
            tau = data.time - self.lo[0]
            vz = self.lo[1] - G * tau
            height = max(self.lo[2] + self.lo[1] * tau - 0.5 * G * tau * tau - (L_c - self.lo[3]), 0.0)
        else:
            height = max(float(foot[2]) - self.foot_radius - self.ground_z, 0.0)
        t_r = (vz + np.sqrt(max(vz * vz + 2.0 * G * height, 0.0))) / G  # time left to touchdown
        if not self.decided:
            self.decided = True
            self.plan_time, self.plan_joints, self.plan_a = data.time, joints.copy(), to_world @ a  # plan_a in world
            speed = float(np.linalg.norm(self.v_ref))
            self.yaw_offset = 0.0 if speed < self.min_yaw_speed else float(
                np.clip(self.k_yaw * self.yaw_rate, -self.max_yaw_offset, self.max_yaw_offset))
            self.v_int += self.k_i * (self.v_ref - v)
            self.td_predicted = data.time + t_r
        k_s = float(np.interp(elapsed + t_r, self.spin_flight, [self.k_s_short, self.k_s]))  # by this flight's length
        f_star = 0.5 * v * self.stance_time + self.k_v * (v - v_tgt) + self._arm_term(to_world) + k_s * (to_world @ (self.k_s_axis * self.spin))
        if self.yaw_offset:  # spin damping: foot a little to the side of the path
            f_star = f_star + self.yaw_offset * np.array([-self.v_ref[1], self.v_ref[0]]) / np.linalg.norm(self.v_ref)
        if t_r > self.freeze:
            yaw_td = yaw + self.yaw_rate * t_r  # heading at touchdown
            f_td = np.array([[np.cos(yaw_td), np.sin(yaw_td)], [-np.sin(yaw_td), np.cos(yaw_td)]]) @ f_star
            if self.flight_map:  # stiff servo: arm at touchdown from the stance map, for the liftoff speed wanted
                a_td = self.map_arm_td(lean + self.eps * a + self.spin * t_r, to_world.T @ v, to_world.T @ v_tgt)
            else:
                a_td = a + (d + L_c * self.spin * t_r + f_td) / (L_c * self.eps + self.c_a)
            self.joints_td = np.clip([a_td[0], -a_td[1]], -self.servo_range, self.servo_range)
            if len(self.history) == 0 or self.history[-1][0] != self.plan_time:
                self.history.append((self.plan_time, to_world.T @ v, lean.copy(), self.spin.copy(), a.copy(), f_td,
                                     np.array([self.joints_td[0], -self.joints_td[1]])))
        if t_r <= self.freeze:
            if self.k_ret == 0.0:
                return self.joints_td
            if self.ret_t0 is None:  # freezing now: a later touchdown wants the arm further along, by (4)
                self.ret_t0 = data.time + t_r
                w = self.k_ret * L_c * self.spin / (L_c * self.eps + self.c_a)
                self.ret_w = np.array([w[0], -w[1]])
            dt_td = min(data.time - self.ret_t0, self.max_ret_s)
            return self.joints_td + self.ret_w * (dt_td + 2.0 * self.zeta / self.wn)

        # Quintic path for each servo from the decision to touchdown, and the servo commands.
        T = max(data.time + t_r - self.plan_time, self.period)
        s, ds, dds = quintic(min((data.time + self.lead - self.plan_time) / T, 1.0))
        delta = self.joints_td - self.plan_joints
        r, r_dot, r_ddot = self.plan_joints + delta * s, delta * ds / T, delta * dds / T**2
        if self.series:  # horn angle that makes the spring push the arm along the path (damper rides along)
            return r + r_ddot / self.wn**2
        return r + 2.0 * self.zeta / self.wn * r_dot + r_ddot / self.wn**2
