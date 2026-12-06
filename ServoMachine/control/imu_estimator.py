"""Liftoff, touchdown and liftoff speed from the accelerometer in the upper mass alone.

A real robot cannot see its foot touch the ground or measure its height above
it.  This estimator reads the model's accelerometer (sensor ``imu_acc`` at the
block's center) the way a 1 kHz MPU-6050 would, with optional noise and bias,
and gives the controller and the string pump what they used to read from the
sim:

  * Stance / flight: the vertical reading jumps above ``touchdown_g`` (2 g)
    within 1 ms of touchdown and falls below ``liftoff_g`` (0.5 g) about 3 ms
    before liftoff.  The gap between the two thresholds keeps the bows'
    ringing just after liftoff (-3 to +1 g) from looking like a landing.
  * vz0, the vertical speed at liftoff: the touchdown speed plus the
    integral of the vertical acceleration over the stance.  The touchdown
    speed comes from the flight before it: dead reckoning from the last vz0
    (exact, but its errors add up hop after hop), blended with the speed the
    flight time gives on level ground (no build-up, but wrong on uneven
    ground): vz0 = g T / 2 - D / T, D = how much lower the CM lands than it
    took off (the leg is shorter at touchdown: the string).
  * Offset: whatever is left (the liftoff is seen 3 ms early, the block is
    not the CM) shows up as flights longer or shorter than predicted, and
    each flight's timing error trims a vz0 offset.
  * Bias: in flight the accelerometer should read 0 g (free fall), so the
    mean reading of each flight (after the ringing) corrects the bias.

The leg's length (CM height over the foot) is read from the sim; the robot
gets it from its joint angles and string wind.  Attitude also comes from the
sim (the robot has a gyro), off by a fixed tilt error if ``tilt_error_deg`` is set.

``method="twopoint"`` gets the whole CM velocity at liftoff (vertical and
horizontal) from the stance alone, with no carry-over from the hops before:
the foot does not move in stance and the leg's shape at both ends of the
stance is known from the reading itself (a fitted leg model: foot position in
the body frame from the body-frame specific force).  The block's position
over the foot at touchdown and at liftoff, and the accelerometer integrated
twice between them, give the touchdown velocity; the integral once gives the
liftoff velocity.  The arm angles give where the system CM is from the block, and the leg's
own mass (half the bows plus the foot), which is slower than the block while
the foot is down, is taken off.

The two-point horizontal value alone wobbles with the bows' shear and made the
robot rock in the sim, so ``horizontal="blend"`` carries the horizontal
velocity hop to hop (last liftoff value plus the stance integral) and pulls it
``h_gain`` of the way to the two-point value each hop, learning ``h_int`` of
the difference as a per-hop drift (a tilt or bias error).  ``flight_push_g``
integrates flight readings above that level (a push; below it is ringing).
``bias_axes="all"`` learns the accelerometer bias on all three axes from the
flight readings, which should be 0 g.  config/cm_placement_params.json
``imu_estimator_recommended`` lists the settings that worked best.
"""

from __future__ import annotations

from typing import Optional

import mujoco
import numpy as np

from control.measure import ContactDebounce

G = 9.81


class ImuEstimator:
    def __init__(self, model: mujoco.MjModel, rate_hz: float = 1000.0, noise_g: float = 0.009, bias_g: float = 0.0,
                 touchdown_g: float = 2.0, liftoff_g: float = 0.5, blend: float = 0.2, bias_gain: float = 0.5,
                 ringing_s: float = 0.03, offset_gain: float = 0.3, seed: Optional[int] = 0,
                 method: str = "chain", tilt_error_deg: float = 0.0, ends: int = 3,
                 horizontal: str = "twopoint", h_gain: float = 0.2, h_int: float = 0.05, flight_push_g: Optional[float] = None,
                 bias_axes: str = "vertical", average: bool = False,
                 leg_z=(-0.453714, 0.003857, 0.002076, 6e-06), leg_x=(-0.000578, -0.075548, 0.008567)):
        self.model = model
        self.period = 1.0 / rate_hz
        self.noise, self.bias = noise_g, bias_g
        self.td_g, self.lo_g = touchdown_g, liftoff_g
        self.blend = blend  # weight of the level-ground flight-time speed in the touchdown speed
        self.bias_gain = bias_gain  # share of each flight's mean reading taken into the bias estimate
        self.ringing = ringing_s  # flight readings this soon after liftoff are left out of the bias estimate
        self.offset_gain = offset_gain  # share of each flight's timing error taken into the vz0 offset
        self.acc = int(model.sensor_adr[model.sensor("imu_acc").id])
        self.site = model.site("imu").id
        self.upper = model.body("upper").id
        self.foot = model.body("foot").id
        self.rng = np.random.default_rng(seed)
        self.method = method
        # Horizontal velocity at liftoff (method "twopoint"): "twopoint" alone; "chain" (last liftoff's value plus
        # the stance integral: precise hop to hop, but a tilt error makes it drift); "blend" (chain, pulled toward
        # the two-point value by h_gain each hop, and h_int of each hop's difference learned as a per-hop drift).
        self.horizontal, self.h_gain, self.h_int = horizontal, float(h_gain), float(h_int)
        # In flight the CM's horizontal velocity changes only if something pushes it: readings above this
        # (g, horizontal) are integrated into v_lo; below it the flight reading is ringing, bias and noise.
        self.flight_push_g = flight_push_g
        # "vertical": learn only the vertical bias; "all": learn the sensor-frame bias vector (in flight every
        # axis should read 0 g; readings over 0.5 g, a push, are left out).
        self.bias_axes = bias_axes
        self.ends = int(ends)  # samples at each end of the stance used as the leg-shape anchors
        self.leg_z, self.leg_x = np.array(leg_z), np.array(leg_x)
        self.site_b = np.array(model.site_pos[self.site])
        self.gimbal = model.body("gimbal").id
        self.m_total = float(model.body_subtreemass[self.upper])
        self.m_arm = float(model.body_subtreemass[self.gimbal])
        # The leg's own mass moves with the leg in stance: the foot is still and the bows' middle moves at about
        # half the block's speed over the foot, so the CM is slower than block + arm by this share of it.
        names = [model.body(i).name for i in range(model.nbody)]
        m_bows = sum(float(model.body_mass[i]) for i, nm in enumerate(names) if nm.startswith("bow_"))
        m_foot = float(model.body_mass[self.foot])
        self.leg_share = (0.5 * m_bows + m_foot) / self.m_total
        ax = self.rng.standard_normal(3); ax[2] = 0.0; ax /= np.linalg.norm(ax)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        a = np.radians(tilt_error_deg)
        self.R_err = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
        # average=True: each reading is the mean over the sample period of the physics steps (as a real IMU's
        # digital filter does), not one instant (which aliases the leg's ringing and the landing shock).
        self.average = bool(average)
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        self._gyr = int(model.sensor_adr[gid]) if gid >= 0 else None
        self.reset()

    def reset(self) -> None:
        self.next_time = 0.0
        self._sum_acc, self._sum_gyr, self._sum_n = np.zeros(3), np.zeros(3), 0
        self.acc_reading, self.gyro_reading = np.zeros(3), np.zeros(3)
        self.raw = False  # stance by the thresholds, before debouncing (what consumers debounce themselves)
        self.contact = ContactDebounce()
        self.bias_est = 0.0  # g
        self.bias_vec = np.zeros(3)  # g, sensor frame (bias_axes "all")
        self.flight_sum3 = np.zeros(3)
        self.offset = 0.0  # m/s added to vz0, learned from how each flight's length compared with its prediction
        self.t_lo, self.vz0, self.L_lo = 0.0, 0.0, None  # the release counts as a liftoff from rest
        self.first = True
        self.v_td = 0.0
        self.integral = 0.0  # m/s, vertical acceleration integrated since touchdown
        self.flight_sum, self.flight_n = 0.0, 0
        self.fz = 0.0  # last reading, g (vertical, bias-corrected)
        self.v_lo = None  # horizontal CM velocity at liftoff (twopoint), world
        self.v_tp = None  # the two-point liftoff velocity before blending, world
        self.buf: list = []  # stance samples (specific force body, attitude, CM from the block)
        self.c_rest = None  # CM of everything but the arm, body frame (set at the release)
        self.prev_c = None
        self.prev_dc = None
        self.D_td = np.zeros(3)
        self.dc_lo = np.zeros(3)  # CM speed relative to the block at the last liftoff
        self.h_drift = np.zeros(2)
        self.log: list = []  # (time, event, vz0 or touchdown speed)

    def leg(self, data) -> float:
        """CM height over the foot (the robot knows it from its joints and string)."""
        return float(data.subtree_com[self.upper][2] - data.xpos[self.foot][2])

    def foot_height(self, data) -> float:
        """Dead-reckoned foot height above the liftoff level, in flight."""
        tau = data.time - self.t_lo
        return self.vz0 * tau - 0.5 * G * tau * tau - (self.leg(data) - self.L_lo)

    def cm_from_block(self, data, R) -> np.ndarray:
        """System CM from the block, world axes, from the arm angles (the arm's CM) and the fixed rest."""
        Ru = data.xmat[self.upper].reshape(3, 3); o = data.xpos[self.upper]
        arm_b = Ru.T @ (data.subtree_com[self.gimbal] - o)
        if self.c_rest is None:
            all_b = Ru.T @ (data.subtree_com[self.upper] - o)
            self.c_rest = (self.m_total * all_b - self.m_arm * arm_b) / (self.m_total - self.m_arm)
        c_b = (self.m_arm * arm_b + (self.m_total - self.m_arm) * self.c_rest) / self.m_total
        return R @ (c_b - self.site_b)

    def leg_shape(self, f_b) -> np.ndarray:
        """Foot in the body frame from the body-frame specific force (m/s^2), fitted leg model."""
        g = f_b / G
        z = self.leg_z @ np.array([1.0, g[2], g[2] ** 2, g[2] ** 3])
        x = self.leg_x @ np.array([1.0, g[0], g[0] * g[2]])
        return np.array([x, 0.0, z])

    def twopoint(self) -> np.ndarray:
        """CM velocity at liftoff from the buffered stance."""
        n = len(self.buf)
        f = np.array([b[0] for b in self.buf]); R = np.array([b[1] for b in self.buf])
        aw = np.einsum("nij,nj->ni", R, f) - G * np.array([0.0, 0.0, 1.0])
        A = np.cumsum(aw, axis=0) * self.period
        P = np.cumsum(A, axis=0) * self.period
        pos = np.array([R[i] @ (self.site_b - self.leg_shape(f[i])) for i in range(n)])
        tt = np.arange(n) * self.period
        k = min(self.ends, max(n // 2, 1))
        sel = np.r_[0:k, n - k:n]
        X = np.column_stack([np.ones(len(sel)), tt[sel]])
        c, *_ = np.linalg.lstsq(X, (pos - P)[sel], rcond=None)
        self.A_stance = A[-1]
        return (c[1] + A[-1]) * (1.0 - self.leg_share)

    def update(self, data) -> None:
        """Call every physics step; reads the accelerometer at rate_hz."""
        if self.L_lo is None:
            self.L_lo = self.leg(data)
        if self.average:
            self._sum_acc += data.sensordata[self.acc:self.acc + 3]
            if self._gyr is not None:
                self._sum_gyr += data.sensordata[self._gyr:self._gyr + 3]
            self._sum_n += 1
        if data.time + 1e-12 < self.next_time:
            return
        self.next_time += self.period
        if self.average:
            self.acc_reading = self._sum_acc / self._sum_n
            self.gyro_reading = self._sum_gyr / self._sum_n
            self._sum_acc, self._sum_gyr, self._sum_n = np.zeros(3), np.zeros(3), 0
        else:
            self.acc_reading = data.sensordata[self.acc:self.acc + 3].copy()
            self.gyro_reading = data.sensordata[self._gyr:self._gyr + 3].copy() if self._gyr is not None else np.zeros(3)
        R = self._attitude(data)
        f = self.acc_reading / G
        f = f + self.bias + self.noise * self.rng.standard_normal(3)  # sensor frame, g
        f = np.clip(f, -16.0, 16.0)  # +-16 g range
        c_w = self.cm_from_block(data, R)
        dc = np.zeros(3) if self.prev_c is None else (c_w - self.prev_c) / self.period  # CM speed relative to the block
        self.prev_c = c_w
        # In flight the CM falls freely, so the block reads minus the acceleration of the CM relative to the block
        # (the arm swinging): that part of a flight reading is not bias.
        f_arm = np.zeros(3) if self.prev_dc is None else -(R.T @ (dc - self.prev_dc)) / self.period / G
        self.prev_dc = dc
        self.f_arm = f_arm
        f = f - self.bias_vec
        fz = float(R[2] @ f) - self.bias_est  # vertical specific force, g
        self.fz = fz
        self.integral += (fz - 1.0) * G * self.period
        if not self.raw and fz > self.td_g:
            self.raw = True
        elif self.raw and fz < self.lo_g:
            self.raw = False
        event = self.contact.update(self.raw, data.time)
        if event == "touchdown":
            T = data.time - self.t_lo
            if self.first:  # dropped from rest
                self.v_td = -G * T
                self.first = False
            else:
                D = self.L_lo - self.leg(data)
                v_level = (0.5 * G * T - D / T) - G * T
                # Flight length predicted at liftoff against the real one: a flight longer than predicted
                # means vz0 was low (dT/dvz0 = 2/g on level ground).
                T_pred = (self.vz0 + np.sqrt(max(self.vz0 ** 2 + 2.0 * G * D, 0.0))) / G
                self.offset += self.offset_gain * 0.5 * G * (T - T_pred)
                self.v_td = (1.0 - self.blend) * (self.vz0 - G * T) + self.blend * v_level
            if self.flight_n > 20:
                if self.bias_axes == "all":
                    self.bias_vec += self.bias_gain * self.flight_sum3 / self.flight_n
                else:
                    self.bias_est += self.bias_gain * self.flight_sum / self.flight_n
            self.integral = 0.0
            self.buf = []
            self.D_td = dc.copy()
            self.log.append((data.time, "touchdown", self.v_td))
        elif event == "liftoff":
            self.vz0 = self.v_td + self.integral + self.offset
            if self.method == "twopoint" and len(self.buf) >= 4:
                v = self.twopoint() + dc
                self.dc_lo = dc.copy()
                self.v_tp = v.copy()  # the two-point value alone (its tilt error does not build up from hop to hop)
                vh = v[:2].copy()
                if self.horizontal in ("chain", "blend") and self.v_lo is not None:
                    mu = self.leg_share
                    v_site_td = (self.v_lo - self.D_td[:2]) / (1.0 - mu)
                    chain = (v_site_td + self.A_stance[:2]) * (1.0 - mu) + dc[:2] + self.h_drift
                    if self.horizontal == "chain":
                        vh = chain
                    else:
                        innov = vh - chain
                        vh = chain + self.h_gain * innov
                        self.h_drift += self.h_int * innov
                self.vz0, self.v_lo = float(v[2]) + self.offset, (None if self.horizontal == "truth" else vh)
            self.t_lo, self.L_lo = data.time, self.leg(data)
            self.flight_sum, self.flight_n = 0.0, 0
            self.flight_sum3 = np.zeros(3)
            self.log.append((data.time, "liftoff", self.vz0))
        if (not self.contact.stance and self.flight_push_g is not None and self.v_lo is not None
                and self.horizontal != "truth"):
            fw = R @ (f - R.T @ np.array([0.0, 0.0, self.bias_est]))
            if np.hypot(fw[0], fw[1]) > self.flight_push_g:
                self.v_lo = self.v_lo + G * fw[:2] * self.period
        if self.contact.stance:
            self.buf.append((G * (f - R.T @ np.array([0.0, 0.0, self.bias_est])), R))
        if not self.contact.stance and data.time - self.t_lo > self.ringing and not self.first:
            if self.bias_axes != "all" or np.linalg.norm(f) < 0.5:
                self.flight_sum += fz
                self.flight_sum3 += f - f_arm
                self.flight_n += 1
        self._after_sample(data, R, f, event)

    def _attitude(self, data) -> np.ndarray:
        """Body attitude used for the readings (here the sim's, off by a fixed tilt error)."""
        return self.R_err @ data.site_xmat[self.site].reshape(3, 3)

    def _after_sample(self, data, R, f, event) -> None:
        """Hook for subclasses: called after each reading (f: sensor frame, g, bias-corrected)."""
