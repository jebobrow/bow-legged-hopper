"""Everything the controller needs, from signals the real robot has.

The real robot has an IMU in the upper block (accelerometer + gyro, 1 kHz) and
knows the commands it sends to its three servos.  It does not know its
attitude, its servo angles, its leg's shape, where its foot is or how fast it
moves.  RobotEstimator works these out, and the controller and string pump
read them instead of the sim (``controller.imu = pump.imu = RobotEstimator(...)``).

  * Contact, liftoff speed, CM velocity: ImuEstimator (two-point stance fit,
    see control/imu_estimator.py).
  * Attitude: the gyro integrated, with a correction once per hop.  Over a
    whole hop (liftoff to liftoff) the accelerometer must add up to gravity
    times the hop's length plus the velocity change, so what is left over
    horizontally is the tilt error.  The velocity change comes from the
    two-point stance fit alone (its own tilt error is the same at both
    ends and cancels), never from the blended estimate, which integrates
    the accelerometer hop to hop in the estimated frame and so would hide
    the error.  A small Kalman filter (tilt x, y and the gyro's bias)
    takes one such reading per hop.  The starting attitude comes from the
    accelerometer at rest before the drop.
  * Accelerometer bias: a horizontal bias looks exactly like a tilt in
    stance and cannot be told apart in flight well enough (the arm's
    reaction leaks in), so it must be known from a calibration at rest:
    read the IMU on a table, turn the robot 180 deg about vertical, read
    again; the mean of the two horizontal readings is the bias, free of
    the table's own tilt (``level_cal_deg``: what is left, 0.05 deg rms,
    about 1 mg; 0.1 deg still works, 0.2 deg makes it rock).
  * Arm angles: hobby servos give no angle back, so a servo model runs on
    the commands sent: the same PD servo and speed limit as the bench data,
    driving a model of the gimbal and arm whose load is the specific force
    the accelerometer reads (in the block's frame, the arm hangs in -f, so
    the 10 g landing pulls on the model arm as on the real one).
    ``servo_angles="pot"`` also reads the angle (with 0.3 deg noise and a
    0.5 deg offset), as a wire soldered to the servo's own potentiometer
    would, and pulls the model toward each reading (``pot_gain``).
  * Leg shape in flight and the CM of everything but the arm: from a table
    against the string horn angle (config/leg_table.json, from the CAD-like
    model: scripts/calibrate_leg.py); the horn angle from the horn command
    run through the servo's speed.  After a push the leg swings in the bow
    plane (about 3 Hz, the foot up to 2-3 in off the table's shape); in
    flight the block feels that swing as a sideways specific force about
    proportional to the foot's offset (7.5 mm per m/s^2, fitted in the sim:
    ``leg_swing_mm_per_ms2``), which moves the table's foot.

Sensor errors (defaults): accelerometer 9 mg noise and a random bias of
``accel_bias_g`` per axis; gyro ``gyro_noise`` rad/s noise and a random bias of
``gyro_bias`` rad/s per axis (what is left after calibrating at rest).
"""

from __future__ import annotations

import json
import math
from typing import Optional

import mujoco
import numpy as np

from config.robot import PROJECT_ROOT
from control.imu_estimator import G, ImuEstimator
from control.servo import HPS3527SG, MotorCurve

LEG_TABLE_PATH = PROJECT_ROOT / "config" / "leg_table.json"


def stance_leg_model() -> dict:
    """Stance leg model (foot in the body frame against the body-frame specific force), fitted by
    scripts/fit_leg_model.py and kept in leg_table.json under "stance_fit".  Empty if not there (the
    ImuEstimator defaults are then used)."""
    try:
        fit = json.load(open(LEG_TABLE_PATH)).get("stance_fit", {})
    except FileNotFoundError:
        return {}
    return {k: tuple(fit[k]) for k in ("leg_z", "leg_x") if k in fit}

# The stance-speed study's settings, with two changes for an estimated attitude: the blend leans more on the
# two-point value (h_gain 0.5: the hop-to-hop chain carries any tilt error from hop to hop), and only the
# vertical bias is learned in flight (the arm's reaction leaks into a horizontal flight mean).  Readings are
# averaged over each 1 ms sample, as the IMU's own filter does.
RECOMMENDED_IMU = dict(method="twopoint", horizontal="blend", h_gain=0.5, h_int=0.05, flight_push_g=0.5,
                       bias_axes="vertical", offset_gain=0.3, average=True)


def skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def rotvec(w) -> np.ndarray:
    """Rotation matrix of the rotation vector w (Rodrigues)."""
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(np.asarray(w) / a)
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * K @ K


def align(u, v) -> np.ndarray:
    """Rotation taking unit vector u onto unit vector v."""
    c = np.cross(u, v)
    s = np.linalg.norm(c)
    if s < 1e-12:
        return np.eye(3)
    return rotvec(c / s * math.atan2(s, float(u @ v)))


class ArmServoModel:
    """The two gimbal servos and the arm, run from the servo commands alone.

    A small MuJoCo model of just the gimbal and arm, built from the robot
    model's numbers (masses, inertias, joint ranges, servo PD gains).  Its
    world is the upper block's frame; its gravity each step is minus the
    specific force the accelerometer reads, which is the load a hanging arm
    feels in an accelerating block.  The block's own rotation is left out.
    """

    def __init__(self, model: mujoco.MjModel, motor: Optional[dict] = HPS3527SG, substeps: int = 5, period: float = 1e-3):
        gim, arm = model.body("gimbal").id, model.body("arm").id
        jr, ja = model.joint("roll").id, model.joint("arm").id
        ar, aa = model.actuator("roll_servo").id, model.actuator("arm_servo").id
        self.full = model
        self.full_act = [aa, ar]

        def inertial(b):
            return (f'<inertial pos="{" ".join(map(str, model.body_ipos[b]))}" quat="{" ".join(map(str, model.body_iquat[b]))}" '
                    f'mass="{model.body_mass[b]}" diaginertia="{" ".join(map(str, model.body_inertia[b]))}"/>')

        def joint(j, name):
            dof = model.jnt_dofadr[j]
            lo, hi = model.jnt_range[j]
            return (f'<joint name="{name}" type="hinge" axis="{" ".join(map(str, model.jnt_axis[j]))}" '
                    f'pos="{" ".join(map(str, model.jnt_pos[j]))}" limited="true" range="{lo} {hi}" '
                    f'damping="{model.dof_damping[dof]}" armature="{model.dof_armature[dof]}"/>')

        def act(a, jname):
            kp, kv = model.actuator_gainprm[a, 0], -model.actuator_biasprm[a, 2]
            lo, hi = model.actuator_forcerange[a]
            return (f'<general joint="{jname}" gaintype="fixed" biastype="affine" gainprm="{kp}" biasprm="0 {-kp} {-kv}" forcelimited="true" '
                    f'forcerange="{lo} {hi}"/>')

        xml = f"""<mujoco><compiler angle="radian"/><option timestep="{period / substeps}" gravity="0 0 -9.81" integrator="implicitfast"/>
<worldbody><body name="base"><inertial pos="0 0 0" mass="1000" diaginertia="1000 1000 1000"/><joint name="base" type="ball"/>
<body name="gimbal" pos="{' '.join(map(str, model.body_pos[gim]))}">{inertial(gim)}{joint(jr, 'roll')}
<body name="arm" pos="{' '.join(map(str, model.body_pos[arm]))}" quat="{' '.join(map(str, model.body_quat[arm]))}">{inertial(arm)}{joint(ja, 'arm')}</body>
</body></body></worldbody><actuator>{act(aa, 'arm')}{act(ar, 'roll')}</actuator></mujoco>"""
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.substeps = substeps
        self.motor = MotorCurve(self.m, [0, 1], **motor) if motor else None
        self.q_arm = int(self.m.joint("arm").qposadr[0])
        self.q_roll = int(self.m.joint("roll").qposadr[0])
        self.gim = self.m.body("gimbal").id
        self.q_base = int(self.m.joint("base").qposadr[0])
        self.v_base = int(self.m.joint("base").dofadr[0])
        self.j_roll, self.j_arm = self.m.joint("roll").id, self.m.joint("arm").id
        self.v_roll, self.v_arm = int(self.m.jnt_dofadr[self.j_roll]), int(self.m.jnt_dofadr[self.j_arm])
        self.arm_body = self.m.body("arm").id

    def reset(self) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.omega = np.zeros(3)
        mujoco.mj_forward(self.m, self.d)

    def step(self, ctrl, f_body_ms2, alpha_body=None, omega_body=None) -> None:
        """One reading's worth of time: commands [arm, roll] (rad), specific force in the block frame (m/s^2),
        and the block's angular acceleration (rad/s^2, block frame, from the gyro): the model's base does not
        turn, so the block's turning is put on the arm as the torque it takes to turn the arm with it."""
        for k, a in enumerate(self.full_act):  # the stance hold switches the servo gains; follow it
            self.m.actuator_gainprm[k, 0] = self.full.actuator_gainprm[a, 0]
            self.m.actuator_biasprm[k, :3] = self.full.actuator_biasprm[a, :3]
        self.m.opt.gravity[:] = -np.asarray(f_body_ms2)
        self.omega = np.zeros(3) if omega_body is None else np.asarray(omega_body, float)
        self.d.ctrl[:] = ctrl
        if alpha_body is not None:
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            for j, adr in ((self.j_roll, self.v_roll), (self.j_arm, self.v_arm)):
                axis = self.d.xaxis[j]
                inertia = self._inertia_about(j)
                self.d.qfrc_applied[adr] = -inertia * float(axis @ alpha_body)
        for _ in range(self.substeps):
            # The base is the block: it stays at the model's origin but turns at the block's rate, so the arm feels
            # the block's spin (centrifugal and Coriolis terms); the base is so heavy the arm cannot turn it.
            self.d.qpos[self.q_base:self.q_base + 4] = [1.0, 0.0, 0.0, 0.0]
            self.d.qvel[self.v_base:self.v_base + 3] = self.omega
            if self.motor is not None:
                self.motor(self.d)
            mujoco.mj_step(self.m, self.d)

    def _inertia_about(self, j) -> float:
        """Inertia of what the joint turns (its body's subtree), about the joint axis."""
        b = int(self.m.jnt_bodyid[j])
        axis, anchor = self.d.xaxis[j], self.d.xanchor[j]
        total = 0.0
        for k in range(self.m.nbody):
            p, inside = k, False
            while p > 0:
                if p == b:
                    inside = True
                    break
                p = int(self.m.body_parentid[p])
            if not inside:
                continue
            R = self.d.ximat[k].reshape(3, 3)
            I = R @ np.diag(self.m.body_inertia[k]) @ R.T
            r = self.d.xipos[k] - anchor
            r_perp = r - axis * (axis @ r)
            total += float(axis @ I @ axis) + float(self.m.body_mass[k]) * float(r_perp @ r_perp)
        return total

    @property
    def joints(self) -> np.ndarray:
        """[alpha (arm), roll] as the controller orders them."""
        return np.array([self.d.qpos[self.q_arm], self.d.qpos[self.q_roll]])

    @property
    def arm_cm(self) -> np.ndarray:
        """CM of gimbal + arm in the block frame."""
        return self.d.subtree_com[self.gim].copy()


class RobotEstimator(ImuEstimator):
    def __init__(self, model: mujoco.MjModel, servo_angles: str = "model", attitude: str = "gyro", gyro_noise: float = 0.002,
                 gyro_bias: float = 0.0005, accel_bias_g: float = 0.01, level_cal_deg: Optional[float] = 0.05, tilt_gain: float = 0.3,
                 gyro_bias_gain: float = 0.0, max_tilt_step_deg: float = 1.0, tilt_window_s: float = 3.0,
                 tilt_filter: str = "kf", tilt_meas_deg: float = 0.15, tilt_q_deg_per_rt_s: float = 0.005, bias_q_per_rt_s: float = 1e-5,
                 tilt_p0_deg: float = 0.3, bias_p0: float = 0.001, pot_noise_deg: float = 0.3, pot_offset_deg: float = 0.5, pot_gain: float = 0.05, leg_source: str = "table", leg_swing_mm_per_ms2: float = 7.5, leg_swing_tau_s: float = 0.01,
                 motor: Optional[dict] = HPS3527SG, use_alpha: bool = True, use_omega: bool = True, alpha_tau_s: float = 0.003, horn_s_per_60deg: float = 0.13, seed: Optional[int] = 0, **imu):
        self._ready = False
        opts = dict(RECOMMENDED_IMU)
        opts.update(stance_leg_model())
        opts.update(imu)
        super().__init__(model, seed=seed, **opts)
        self.full_estimate = True  # the controller reads attitude, arm angles and CM over the foot from here
        self.servo_angles = servo_angles
        self.attitude_source = attitude
        self.use_alpha, self.use_omega, self.alpha_tau = bool(use_alpha), bool(use_omega), float(alpha_tau_s)
        self.gyro_adr = int(model.sensor_adr[model.sensor("imu_gyro").id])
        self.gyro_noise = gyro_noise
        self.gyro_bias_true = gyro_bias * self.rng.choice([-1.0, 1.0], 3) * self.rng.uniform(0.5, 1.0, 3)
        self.bias = accel_bias_g * self.rng.choice([-1.0, 1.0], 3) * self.rng.uniform(0.5, 1.0, 3)  # g, per axis
        self.tilt_gain, self.gyro_bias_gain = tilt_gain, gyro_bias_gain
        self.level_cal = None if level_cal_deg is None else math.radians(level_cal_deg)
        self.max_tilt_step = math.radians(max_tilt_step_deg)
        self.tilt_window = float(tilt_window_s)  # one hop's tilt reading is clipped to this
        self.tilt_filter = tilt_filter  # "kf": Kalman filter on tilt + gyro bias, one reading per hop; "window": fixed gain
        self.kf_r = math.radians(tilt_meas_deg) ** 2
        self.kf_q = (math.radians(tilt_q_deg_per_rt_s) ** 2, bias_q_per_rt_s ** 2)
        self.kf_p0 = (math.radians(tilt_p0_deg) ** 2, bias_p0 ** 2)
        self.pot_noise = math.radians(pot_noise_deg)
        self.pot_gain = float(pot_gain)
        self.leg_source = leg_source  # "table": flight leg shape from the horn angle; "sim": the sim's (for comparison)
        self._data = None
        # The leg swings sideways in its own plane (about 3 Hz) after a push or a hard landing; in flight the
        # block feels the swing as a sideways specific force, about proportional to the foot's offset.
        self.leg_swing = leg_swing_mm_per_ms2 * 1e-3
        self.leg_swing_tau = float(leg_swing_tau_s)
        self.foot_id = int(model.body("foot").id)
        self.pot_offset = math.radians(pot_offset_deg) * self.rng.choice([-1.0, 1.0], 2)
        self.servo = ArmServoModel(model, motor, period=self.period)
        self.arm_q = int(model.joint("arm").qposadr[0])
        self.roll_q = int(model.joint("roll").qposadr[0])
        self.acts = [model.actuator("arm_servo").id, model.actuator("roll_servo").id]
        table = json.load(open(LEG_TABLE_PATH))["rows"]
        self.t_horn = np.radians([r["horn_deg"] for r in table])
        self.t_foot = np.array([r["foot_b"] for r in table])
        self.t_rest = np.array([r["rest_cm_b"] for r in table])
        self.horn_speed = math.radians(60.0) / horn_s_per_60deg
        self._ready = True
        self.reset()

    def reset(self) -> None:
        super().reset()
        if not getattr(self, "_ready", False):
            return
        self.R = None  # attitude estimate (body to world)
        if self.level_cal is not None:  # calibrated on a level table: the horizontal bias is known to the table's level
            err = self.level_cal * self.rng.standard_normal(2)
            self.bias_vec = np.array([self.bias[0] + err[0], self.bias[1] + err[1], 0.0])
        self.gyro_bias_est = np.zeros(3)
        self.servo.reset()
        self.joints = np.zeros(2)
        self.horn, self.horn_cmd = 0.0, 0.0
        self.S_cum = np.zeros(3)
        self.lo_records: list = []  # (time, S_cum, block velocity) at each liftoff
        self.last_time = None
        self.tilt_log: list = []  # (time, tilt error estimated at each hop, rad)
        self.z_log: list = []  # (time, the hop's raw tilt reading, its chi-square)
        self._arm_cm_sim = self.servo.arm_cm
        self.w_meas, self.w_prev, self.alpha_b = np.zeros(3), None, np.zeros(3)
        self.f_swing = np.zeros(3)
        if hasattr(self, "kf_p0"):
            self.P = np.diag([self.kf_p0[0]] * 2 + [self.kf_p0[1]] * 3)  # tilt error (world x, y), gyro bias error (body)
        self.M = np.zeros((2, 3))  # integral of the attitude's top two rows since the last reading (tilt drift per bias)

    # --- what the controller and pump read ---
    def set_horn_command(self, horn_cmd: float, speed: Optional[float] = None) -> None:
        self.horn_cmd = float(horn_cmd)
        if speed is not None:
            self.horn_speed = float(speed)

    def leg_now(self):
        """Foot and the CM of all but the arm, block frame, from the horn angle (flight shape)."""
        foot = np.array([np.interp(self.horn, self.t_horn, self.t_foot[:, k]) for k in range(3)])
        rest = np.array([np.interp(self.horn, self.t_horn, self.t_rest[:, k]) for k in range(3)])
        return foot, rest

    def cm_body(self) -> np.ndarray:
        _, rest = self.leg_now()
        arm = self.servo.arm_cm
        if self.servo_angles == "sim":
            arm = self._arm_cm_sim
        return (self.m_arm * arm + (self.m_total - self.m_arm) * rest) / self.m_total

    def cm_over_foot(self) -> np.ndarray:
        """CM minus foot, world axes (flight)."""
        if self.leg_source == "sim" and self._data is not None:
            d = self._data
            return d.subtree_com[self.upper] - d.xpos[self.foot_id]
        foot, _ = self.leg_now()
        if self.leg_swing and not self.contact.stance and self._data is not None and self._data.time - self.t_lo > self.ringing:
            foot = foot - np.array([self.leg_swing * self.f_swing[0], 0.0, 0.0])
        R = self.R if self.R is not None else np.eye(3)
        return R @ (self.cm_body() - foot)

    def leg(self, data) -> float:
        if not getattr(self, "_ready", False):
            return super().leg(data)
        if self.R is None:
            self._attitude(data)  # the rest calibration before the drop
        return float(self.cm_over_foot()[2])

    def cm_from_block(self, data, R) -> np.ndarray:
        return R @ (self.cm_body() - self.site_b)

    # --- the estimator's own state, every reading ---
    def _attitude(self, data) -> np.ndarray:
        dt = self.period
        if self.attitude_source == "sim":  # for comparison: the sim's attitude
            w = self.gyro_reading + self.gyro_bias_true + self.gyro_noise * self.rng.standard_normal(3)
            self.w_meas = w - self.gyro_bias_est
            self.R = self.R_err @ data.site_xmat[self.site].reshape(3, 3)
            return self.R
        if self.R is None:  # at rest before the drop: tilt from the (biased) accelerometer, heading taken as is
            R0 = data.site_xmat[self.site].reshape(3, 3)
            u_true = R0.T @ np.array([0.0, 0.0, 1.0])
            u_meas = u_true + self.bias - self.bias_vec
            u_meas /= np.linalg.norm(u_meas)
            self.R = R0 @ align(u_true, u_meas).T
        else:
            w = self.gyro_reading + self.gyro_bias_true + self.gyro_noise * self.rng.standard_normal(3)
            self.w_meas = w - self.gyro_bias_est
            self.R = self.R @ rotvec(self.w_meas * dt)
            u, _, vt = np.linalg.svd(self.R)  # keep it a rotation
            self.R = u @ vt
        return self.R

    def _after_sample(self, data, R, f, event) -> None:
        dt = self.period
        self._data = data
        f_b = G * f  # block frame, m/s^2, bias-corrected
        self.f_swing += dt / (self.leg_swing_tau + dt) * (f_b - self.f_swing)  # low-passed reading, block frame, m/s^2
        # Servo and string models from the commands.
        cmd = np.array([data.ctrl[self.acts[0]], data.ctrl[self.acts[1]]])
        if self.w_prev is not None:  # block angular acceleration from the gyro, low-passed
            k = dt / (self.alpha_tau + dt)
            self.alpha_b += k * ((self.w_meas - self.w_prev) / dt - self.alpha_b)
        self.w_prev = self.w_meas.copy()
        # The block's turning: its rate is given to the model's base each step (setting the base's rate drags the arm
        # along, which also puts the block's angular acceleration on the arm).
        self.servo.step(cmd, f_b, self.alpha_b if self.use_alpha else None, self.w_meas if self.use_omega else None)
        if self.servo_angles == "model":
            self.joints = self.servo.joints
        else:
            true = np.array([data.qpos[self.arm_q], data.qpos[self.roll_q]])
            if self.servo_angles == "pot":
                # The servo model runs as before and each pot reading pulls it a little toward the reading:
                # the model gives the fast motion, the pot keeps it from drifting off (raw readings are too
                # noisy to difference for the CM's speed).
                pot = true + self.pot_offset + self.pot_noise * self.rng.standard_normal(2)
                self.joints = self.servo.joints + self.pot_gain * (pot - self.servo.joints)
            else:  # "sim": exact angles (for comparison)
                self.joints = true
                Ru = data.xmat[self.upper].reshape(3, 3)
                self._arm_cm_sim = Ru.T @ (data.subtree_com[self.gimbal] - data.xpos[self.upper])
        if self.servo_angles == "pot":  # the arm CM from the measured angles: drive the model arm to them
            self._set_model_angles(self.joints)
        step = self.horn_cmd - self.horn
        self.horn += float(np.clip(step, -self.horn_speed * dt, self.horn_speed * dt))
        # Attitude: over any stretch of time the accelerometer must add up to gravity plus the velocity change.
        # Checked at each liftoff over the last ``tilt_window_s`` (a few hops: one hop's velocity estimates are
        # too rough for the small tilt it has to see); what is left over horizontally is the tilt error.
        self.S_cum += (R @ f_b) * dt
        self.M += R[:2] * dt
        if event == "liftoff":
            # The block's velocity (the accelerometer's point): CM velocity less the arm's and the leg's share.
            # The two-point value, not the blend: the blend's hop-to-hop chain integrates the accelerometer in the
            # estimated frame, so it would carry the very tilt error this check looks for.
            vh = self.v_tp[:2] if getattr(self, "v_tp", None) is not None else (self.v_lo if self.v_lo is not None else np.zeros(2))
            v3 = np.array([*vh, self.vz0])
            v3 = (v3 - self.dc_lo) / (1.0 - self.leg_share)
            now = data.time
            if self.tilt_filter == "kf":
                self._tilt_kf(now, v3)
                return
            old = [r for r in self.lo_records if now - r[0] >= self.tilt_window]
            if old and not self.first:
                t0, S0, v0 = old[-1]
                T = now - t0
                e = (self.S_cum - S0) - (v3 - v0) - G * T * np.array([0.0, 0.0, 1.0])
                phi = np.array([-e[1], e[0], 0.0]) / (G * T)  # world tilt error (estimate minus truth), window mean
                phi = np.clip(phi, -self.max_tilt_step, self.max_tilt_step)
                C = rotvec(-self.tilt_gain * phi)
                self.R = C @ self.R
                self.gyro_bias_est += self.gyro_bias_gain * (self.R.T @ phi) / T
                # Re-express what is kept in the corrected frame, so the next check does not count this error again.
                self.S_cum = C @ self.S_cum
                v3 = C @ v3
                self.lo_records = [(t, C @ S, C @ v) for t, S, v in self.lo_records]
                self.tilt_log.append((now, phi.copy()))
            self.lo_records.append((now, self.S_cum.copy(), v3))
            self.lo_records = [r for r in self.lo_records if now - r[0] < 3.0 * self.tilt_window]

    def _tilt_kf(self, now: float, v3: np.ndarray) -> None:
        """One tilt reading per hop (liftoff to liftoff) into a Kalman filter on [tilt error x, y (world);
        gyro bias error (body)].  The reading: the accelerometer summed over the hop, less the velocity change
        (two-point, whose own tilt error is the same at both ends) and gravity; tilt phi turns the hop's
        impulse g*T*z into g*T*(phi x z).  A gyro bias b turns the estimate at R*b, so tilt grows by M*b."""
        if self.lo_records and not self.first:
            t0, S0, v0 = self.lo_records[-1]
            T = now - t0
            F = np.eye(5)
            F[:2, 2:] = self.M
            Q = np.diag([self.kf_q[0] * T] * 2 + [self.kf_q[1] * T] * 3)
            self.P = F @ self.P @ F.T + Q
            e = (self.S_cum - S0) - (v3 - v0) - G * T * np.array([0.0, 0.0, 1.0])
            z = np.array([-e[1], e[0]]) / (G * T)  # tilt error (estimate minus truth) over this hop
            H = np.zeros((2, 5))
            H[:, :2] = np.eye(2)
            Sinn = H @ self.P @ H.T + self.kf_r * np.eye(2)
            chi2 = float(z @ np.linalg.solve(Sinn, z))
            self.z_log.append((now, z.copy(), chi2))
            if chi2 > 9.0:  # an odd hop (a hard landing, a push): trusted less, not thrown away
                Sinn = H @ self.P @ H.T + self.kf_r * (chi2 / 9.0) * np.eye(2)
            if True:
                K = self.P @ H.T @ np.linalg.inv(Sinn)
                x = K @ z
                self.P = (np.eye(5) - K @ H) @ self.P
                phi = np.clip(np.array([x[0], x[1], 0.0]), -self.max_tilt_step, self.max_tilt_step)
                C = rotvec(-phi)
                self.R = C @ self.R
                self.gyro_bias_est += x[2:]
                self.S_cum = C @ self.S_cum
                v3 = C @ v3
                self.lo_records = [(t, C @ S, C @ v) for t, S, v in self.lo_records]
                self.tilt_log.append((now, phi.copy()))
        self.M = np.zeros((2, 3))
        self.lo_records.append((now, self.S_cum.copy(), v3))
        self.lo_records = self.lo_records[-4:]

    def _set_model_angles(self, joints) -> None:
        self.servo.d.qpos[self.servo.q_arm] = joints[0]
        self.servo.d.qpos[self.servo.q_roll] = joints[1]
        mujoco.mj_kinematics(self.servo.m, self.servo.d)
        mujoco.mj_comPos(self.servo.m, self.servo.d)
