"""Hopper controller for the Raspberry Pi Pico 2 W (MicroPython), the same code the sim checks.

Only the ``math`` module: no numpy, no MuJoCo.  Everything the robot knows comes in through
``Hopper.step(t, acc, gyro)`` once per IMU reading: time (s), the accelerometer (sensor frame, in g,
after the rest calibration's bias is taken off) and the gyro (rad/s, sensor frame, after its rest bias).
It returns the three servo commands (arm hinge, roll hinge, string horn; rad).  The robot numbers are
in hopper_const.py (written by export_const.py from the sim model and configs).

What it does (README "Pico controller"; the sim versions are control/robot_estimator.py,
control/imu_estimator.py, control/cm_placement.py and control/string_pump.py):

  Estimator, every IMU reading
    * attitude: gyro integrated; once per hop a Kalman filter on tilt + gyro bias from "the
      accelerometer summed over the hop must equal gravity times the hop's time plus the speed change";
    * contact: vertical specific force above 2 g = stance, below 0.5 g = flight, bounces under 10 ms ignored;
    * liftoff velocity (all three axes) from the stance alone: foot still, leg shape at both ends of the
      stance from a fitted leg model, accelerometer integrated once and twice between them ("two-point");
      horizontal blended hop to hop;
    * arm angles: a model of the two hobby servos run on the commands sent (PD, motor torque-speed line,
      PWM frame and delay, the arm's load from the measured specific force);
    * leg shape in flight and the CM: table against the string horn angle (horn modeled from its command).
  Controller (rate_hz)
    * flight: from decision_delay_s after liftoff, a quintic path for each gimbal servo to the arm angle at
      touchdown that the stance map says gives the liftoff speed wanted; servo inverse on the path;
    * stance: hold the touchdown command and sweep it (half-cosine) by the amount the stance map says
      cancels the body's spin;
    * speed target ramps toward v_des (world frame of the start heading), capped along / across the bows.
  String pump
    * wind the horn in flight to this hop's angle, unwind at touchdown; the wind is set each hop by PI on
      the last flight's height (dead reckoned from the liftoff speed).
"""

import math

try:
    from hopper_const import C as DEFAULT_CONST
except ImportError:  # run from the ServoMachine folder in CPython
    from pico.hopper_const import C as DEFAULT_CONST

G = 9.81
DEBOUNCE_S = 0.01


# ---------------------------------------------------------------- small vector / matrix helpers (3x3 as lists)
def clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def mat_vec(R, v):
    return [R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
            R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
            R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2]]


def mat_t_vec(R, v):
    return [R[0][0] * v[0] + R[1][0] * v[1] + R[2][0] * v[2],
            R[0][1] * v[0] + R[1][1] * v[1] + R[2][1] * v[2],
            R[0][2] * v[0] + R[1][2] * v[1] + R[2][2] * v[2]]


def mat_mul(A, B):
    return [[A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j] for j in range(3)] for i in range(3)]


def rotvec(w0, w1, w2):
    """Rotation matrix of the rotation vector w (Rodrigues)."""
    a = math.sqrt(w0 * w0 + w1 * w1 + w2 * w2)
    if a < 1e-12:
        return [[1.0, -w2, w1], [w2, 1.0, -w0], [-w1, w0, 1.0]]
    x, y, z = w0 / a, w1 / a, w2 / a
    s, c = math.sin(a), math.cos(a)
    t = 1.0 - c
    return [[c + t * x * x, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, c + t * y * y, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, c + t * z * z]]


def orthonormalize(R):
    """Gram-Schmidt on the columns (keeps R a rotation)."""
    c0 = [R[0][0], R[1][0], R[2][0]]
    n = math.sqrt(c0[0] ** 2 + c0[1] ** 2 + c0[2] ** 2)
    c0 = [c0[0] / n, c0[1] / n, c0[2] / n]
    c1 = [R[0][1], R[1][1], R[2][1]]
    d = c0[0] * c1[0] + c0[1] * c1[1] + c0[2] * c1[2]
    c1 = [c1[0] - d * c0[0], c1[1] - d * c0[1], c1[2] - d * c0[2]]
    n = math.sqrt(c1[0] ** 2 + c1[1] ** 2 + c1[2] ** 2)
    c1 = [c1[0] / n, c1[1] / n, c1[2] / n]
    c2 = [c0[1] * c1[2] - c0[2] * c1[1], c0[2] * c1[0] - c0[0] * c1[2], c0[0] * c1[1] - c0[1] * c1[0]]
    return [[c0[0], c1[0], c2[0]], [c0[1], c1[1], c2[1]], [c0[2], c1[2], c2[2]]]


def align(u, v):
    """Rotation taking unit vector u onto unit vector v."""
    c = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    s = math.sqrt(c[0] ** 2 + c[1] ** 2 + c[2] ** 2)
    if s < 1e-12:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    ang = math.atan2(s, u[0] * v[0] + u[1] * v[1] + u[2] * v[2])
    return rotvec(c[0] / s * ang, c[1] / s * ang, c[2] / s * ang)


def interp(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            f = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + f * (ys[i] - ys[i - 1])
    return ys[-1]


def mat_n(n, m=None, diag=0.0):
    m = n if m is None else m
    return [[(diag if i == j else 0.0) for j in range(m)] for i in range(n)]


def mm(A, B):
    n, k, m = len(A), len(B), len(B[0])
    return [[sum(A[i][l] * B[l][j] for l in range(k)) for j in range(m)] for i in range(n)]


def tr(A):
    return [list(r) for r in zip(*A)]


def wrap(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def quintic(tau):
    return (tau ** 3 * (10 - 15 * tau + 6 * tau ** 2), 30 * tau ** 2 * (1 - tau) ** 2,
            60 * tau * (1 - tau) * (1 - 2 * tau))


class Debounce:
    """Contact events with landing bounces taken out: "touchdown", "liftoff", "resume" (foot back within
    10 ms of a liftoff: the stance goes on) or None."""

    def __init__(self, stance=False):
        self.stance = stance
        self.liftoff_time = -1e9

    def update(self, raw, t):
        if raw == self.stance:
            return None
        self.stance = raw
        if not raw:
            self.liftoff_time = t
            return "liftoff"
        return "resume" if t - self.liftoff_time < DEBOUNCE_S else "touchdown"


# ---------------------------------------------------------------- the gimbal servos, run from the commands
class ServoModel:
    """Both hobby servos and the arm, from the commands alone (the servos give no angle back).

    Per hinge: torque = kp (command - angle) - kv rate, held to the motor's torque-speed line; the
    command is taken once per PWM frame and acts servo_delay_s later.  The arm's load is its weight in
    the specific force the accelerometer reads (a 10 g landing pulls the arm as gravity x 10 would), and
    the block's own angular acceleration (from the gyro) drags the arm along.
    """

    def __init__(self, C, substeps=2):
        self.kp, self.kv = C["servo_kp"], C["servo_kv"]
        self.stall, self.no_load = C["servo_stall_nm"], C["servo_no_load"]
        self.frame, self.delay = C["servo_frame_s"], C["servo_delay_s"]
        self.I = [C["I_arm"], C["I_roll"]]
        self.ml = C["m_arm_body"] * C["l_arm"]
        self.l = C["l_arm"]
        self.m_arm_body, self.m_sub = C["m_arm_body"], C["m_arm"]
        self.substeps = substeps
        self.reset()

    def reset(self):
        self.q = [0.0, 0.0]  # [alpha (arm hinge), roll]
        self.w = [0.0, 0.0]
        self.applied = None
        self.queue = []
        self.next_frame = None

    def step(self, t, dt, cmd, f_b, alpha_b):
        """t: now (s); dt: time to the next reading; cmd: [arm, roll] commands being sent (rad);
        f_b: specific force, block frame (m/s^2); alpha_b: block angular acceleration (rad/s^2)."""
        if self.applied is None:
            self.applied = [cmd[0], cmd[1]]
            self.next_frame = t
        if t >= self.next_frame - 1e-9:
            self.queue.append((t + self.delay, [cmd[0], cmd[1]]))
            self.next_frame += self.frame * max(1, int((t - self.next_frame) // self.frame) + 1)
        h = dt / self.substeps
        for k in range(self.substeps):
            tk = t + k * h
            while self.queue and self.queue[0][0] <= tk + 1e-9:
                self.applied = self.queue.pop(0)[1]
            a, r = self.q
            ca, sa, cr, sr = math.cos(a), math.sin(a), math.cos(r), math.sin(r)
            fx, fy, fz = f_b
            # load torques: arm hangs along -z; specific force f is the apparent gravity -f
            load = [self.ml * (fx * ca - (fz * cr - fy * sr) * sa),  # about the arm hinge (axis: roll-turned y)
                    -self.ml * ca * (fz * sr + fy * cr)]  # about the roll hinge (x)
            drag = [-self.I[0] * (alpha_b[1] * cr + alpha_b[2] * sr), -self.I[1] * alpha_b[0]]
            for j in (0, 1):
                tau = self.kp * (self.applied[j] - self.q[j]) - self.kv * self.w[j]
                fall = self.w[j] / self.no_load
                hi = self.stall * clip(1.0 - fall, 0.0, 1.0)
                lo = -self.stall * clip(1.0 + fall, 0.0, 1.0)
                tau = clip(tau, lo, hi)
                self.w[j] += h * (tau + load[j] + drag[j]) / self.I[j]
                self.q[j] += h * self.w[j]

    def arm_cm(self):
        """CM of gimbal + arm, block frame (the gimbal's own mass sits on the hinges)."""
        a, r = self.q
        k = self.m_arm_body / self.m_sub * self.l
        return [-k * math.sin(a), k * math.cos(a) * math.sin(r), -k * math.cos(a) * math.cos(r)]


# ---------------------------------------------------------------- estimator
class Estimator:
    def __init__(self, C, rate_hz=1000.0):
        o = C["imu"]
        self.C = C
        self.period = 1.0 / rate_hz
        self.td_g, self.lo_g = 2.0, 0.5
        self.blend = 0.2
        self.bias_gain = 0.5
        self.ringing = 0.03
        self.offset_gain = o.get("offset_gain", 0.3)
        self.h_gain, self.h_int = o.get("h_gain", 0.5), o.get("h_int", 0.05)
        self.flight_push_g = o.get("flight_push_g", 0.5)
        self.ends = 3
        self.leg_z, self.leg_x = C["leg_z"], C["leg_x"]
        self.site_b = C["site_b"]
        self.m_total, self.m_arm = C["m_total"], C["m_arm"]
        self.leg_share = C["leg_share"]
        self.t_horn = C["t_horn"]
        self.t_foot = [[r[k] for r in C["t_foot"]] for k in range(3)]  # columns
        self.t_rest = [[r[k] for r in C["t_rest"]] for k in range(3)]
        self._leg_key, self._leg_val, self._cm = None, None, None
        self.horn_speed = C["horn_speed"]
        self.servo = ServoModel(C)
        # tilt Kalman filter: [tilt x, y (world); gyro bias x, y, z (body)]
        self.kf_r = math.radians(0.15) ** 2
        self.kf_q = (math.radians(0.005) ** 2, 1e-5 ** 2)
        self.kf_p0 = (math.radians(0.3) ** 2, 0.001 ** 2)
        self.max_tilt_step = math.radians(1.0)
        self.leg_swing, self.leg_swing_tau = 7.5e-3, 0.01
        self.alpha_tau = 0.003
        self.reset()

    def reset(self, release_leg=None):
        self.R = None
        self.gyro_bias = [0.0, 0.0, 0.0]
        self.servo.reset()
        self.joints = [0.0, 0.0]
        self.cmd = [0.0, 0.0]
        self.horn, self.horn_cmd = 0.0, 0.0
        self.contact = Debounce(False)
        self.raw = False
        self.bias_est = 0.0
        self.offset = 0.0
        self.t_lo, self.vz0, self.L_lo = 0.0, 0.0, None
        self.first = True
        self.v_td = 0.0
        self.integral = 0.0
        self.flight_sum, self.flight_n = 0.0, 0
        self.v_lo = None
        self.v_tp = None
        self.prev_c = None
        self.D_td = [0.0, 0.0, 0.0]
        self.dc = [0.0, 0.0, 0.0]
        self.dc_lo = [0.0, 0.0, 0.0]
        self.h_drift = [0.0, 0.0]
        self.f_swing = [0.0, 0.0, 0.0]
        self.w_meas, self.w_prev, self.alpha_b = [0.0, 0.0, 0.0], None, [0.0, 0.0, 0.0]
        self.S_cum = [0.0, 0.0, 0.0]
        self.M = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        self.P = mat_n(5)
        for i in range(5):
            self.P[i][i] = self.kf_p0[0] if i < 2 else self.kf_p0[1]
        self.lo_records = []
        self.n_samples = 0
        self._cm = None
        self._leg_key = None
        self._new_stance()
        self.t = 0.0

    def _new_stance(self):
        self.n_st = 0
        self.A = [0.0, 0.0, 0.0]
        self.Pp = [0.0, 0.0, 0.0]
        self.head = []  # (time index, pos - P) for the first samples
        self.tail = []  # the last ones

    # --- leg and CM from the horn angle and the servo model ---
    def leg_now(self):
        if self._leg_key != self.horn:  # the horn only moves while winding / unwinding
            self._leg_key = self.horn
            self._leg_val = ([interp(self.horn, self.t_horn, self.t_foot[k]) for k in range(3)],
                             [interp(self.horn, self.t_horn, self.t_rest[k]) for k in range(3)])
        return list(self._leg_val[0]), self._leg_val[1]

    def cm_body(self):
        if self._cm is None:  # once per reading (servo model and horn move in _after_sample)
            _, rest = self.leg_now()
            arm = self.servo.arm_cm()
            w = self.m_arm / self.m_total
            self._cm = [w * arm[k] + (1.0 - w) * rest[k] for k in range(3)]
        return self._cm

    def cm_over_foot(self):
        """CM minus foot, world axes (flight)."""
        foot, _ = self.leg_now()
        if not self.contact.stance and self.t - self.t_lo > self.ringing:
            foot[0] -= self.leg_swing * self.f_swing[0]
        c = self.cm_body()
        R = self.R if self.R is not None else [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        return mat_vec(R, [c[0] - foot[0], c[1] - foot[1], c[2] - foot[2]])

    def leg(self):
        return self.cm_over_foot()[2]

    def foot_height(self):
        """Dead-reckoned foot height above the liftoff level, in flight."""
        tau = self.t - self.t_lo
        return self.vz0 * tau - 0.5 * G * tau * tau - (self.leg() - self.L_lo)

    def leg_shape(self, f_b):
        gx, gz = f_b[0] / G, f_b[2] / G
        lz, lx = self.leg_z, self.leg_x
        return [lx[0] + lx[1] * gx + lx[2] * gx * gz, 0.0, lz[0] + lz[1] * gz + lz[2] * gz * gz + lz[3] * gz ** 3]

    def set_horn_command(self, h):
        self.horn_cmd = h

    # --- the main update, once per IMU reading ---
    def update(self, t, acc_g, gyro, cmd):
        """acc_g: accelerometer (g, sensor frame, rest bias removed); gyro: rad/s; cmd: gimbal commands sent."""
        dt = self.period
        self.t = t
        if self.R is None:  # at rest before the drop: tilt from the accelerometer, heading 0
            n = math.sqrt(acc_g[0] ** 2 + acc_g[1] ** 2 + acc_g[2] ** 2)
            self.R = align([acc_g[0] / n, acc_g[1] / n, acc_g[2] / n], [0.0, 0.0, 1.0])
            if self.L_lo is None:
                self.L_lo = self.leg()
            self.cmd = list(cmd)
            return None
        w = [gyro[k] - self.gyro_bias[k] for k in range(3)]
        self.w_meas = w
        self.R = mat_mul(self.R, rotvec(w[0] * dt, w[1] * dt, w[2] * dt))
        self.n_samples += 1
        if self.n_samples % 20 == 0:
            self.R = orthonormalize(self.R)
        R = self.R
        f = [clip(acc_g[k], -16.0, 16.0) for k in range(3)]
        cb = self.cm_body()
        c_w = mat_vec(R, [cb[0] - self.site_b[0], cb[1] - self.site_b[1], cb[2] - self.site_b[2]])
        dc = [0.0, 0.0, 0.0] if self.prev_c is None else [(c_w[k] - self.prev_c[k]) / dt for k in range(3)]
        self.prev_c = c_w
        self.dc = dc
        fz = R[2][0] * f[0] + R[2][1] * f[1] + R[2][2] * f[2] - self.bias_est
        self.integral += (fz - 1.0) * G * dt
        if not self.raw and fz > self.td_g:
            self.raw = True
        elif self.raw and fz < self.lo_g:
            self.raw = False
        event = self.contact.update(self.raw, t)
        bz = mat_t_vec(R, [0.0, 0.0, self.bias_est])  # vertical bias, block frame (g)
        if event == "touchdown":
            T = t - self.t_lo
            if self.first:
                self.v_td = -G * T
                self.first = False
            else:
                D = self.L_lo - self.leg()
                v_level = (0.5 * G * T - D / T) - G * T
                T_pred = (self.vz0 + math.sqrt(max(self.vz0 ** 2 + 2.0 * G * D, 0.0))) / G
                self.offset += self.offset_gain * 0.5 * G * (T - T_pred)
                self.v_td = (1.0 - self.blend) * (self.vz0 - G * T) + self.blend * v_level
            if self.flight_n > 20:
                self.bias_est += self.bias_gain * self.flight_sum / self.flight_n
            self.integral = 0.0
            self._new_stance()
            self.D_td = list(dc)
        elif event == "liftoff":
            self.vz0 = self.v_td + self.integral + self.offset
            if self.n_st >= 4:
                v = self._twopoint()
                v = [v[k] + dc[k] for k in range(3)]
                self.dc_lo = list(dc)
                self.v_tp = list(v)
                vh = [v[0], v[1]]
                if self.v_lo is not None:
                    mu = self.leg_share
                    chain = [((self.v_lo[k] - self.D_td[k]) / (1.0 - mu) + self.A_end[k]) * (1.0 - mu) + dc[k] + self.h_drift[k]
                             for k in (0, 1)]
                    innov = [vh[k] - chain[k] for k in (0, 1)]
                    vh = [chain[k] + self.h_gain * innov[k] for k in (0, 1)]
                    self.h_drift = [self.h_drift[k] + self.h_int * innov[k] for k in (0, 1)]
                self.vz0, self.v_lo = v[2] + self.offset, vh
            self.t_lo, self.L_lo = t, self.leg()
            self.flight_sum, self.flight_n = 0.0, 0
        elif event == "resume":  # the bounce: the stance goes on
            pass
        if not self.contact.stance and self.v_lo is not None:
            fw = mat_vec(R, f)
            fw[2] -= self.bias_est
            if math.sqrt(fw[0] ** 2 + fw[1] ** 2) > self.flight_push_g:
                self.v_lo = [self.v_lo[0] + G * fw[0] * dt, self.v_lo[1] + G * fw[1] * dt]
        if self.contact.stance:
            fb = [G * (f[k] - bz[k]) for k in range(3)]
            self._stance_sample(fb, R)
        if not self.contact.stance and t - self.t_lo > self.ringing and not self.first:
            self.flight_sum += fz
            self.flight_n += 1
        self._after_sample(t, R, f, event, cmd)
        return event

    def _stance_sample(self, fb, R):
        dt = self.period
        aw = mat_vec(R, fb)
        aw[2] -= G
        for k in range(3):
            self.A[k] += aw[k] * dt
            self.Pp[k] += self.A[k] * dt
        sh = self.leg_shape(fb)
        pos = mat_vec(R, [self.site_b[k] - sh[k] for k in range(3)])
        item = (self.n_st, [pos[k] - self.Pp[k] for k in range(3)])
        if len(self.head) < self.ends:
            self.head.append(item)
        self.tail.append(item)
        if len(self.tail) > self.ends:
            self.tail.pop(0)
        self.n_st += 1

    def _twopoint(self):
        """CM velocity at liftoff from the stance just done: line through the first and last samples of
        (block position over the foot - double integral) gives the touchdown velocity; plus the single integral."""
        n = self.n_st
        k = min(self.ends, max(n // 2, 1))
        pts = self.head[:k] + self.tail[-k:]
        ts = [p[0] * self.period for p in pts]
        tm = sum(ts) / len(ts)
        stt = sum((x - tm) ** 2 for x in ts)
        out = []
        for ax in range(3):
            ys = [p[1][ax] for p in pts]
            ym = sum(ys) / len(ys)
            slope = sum((ts[i] - tm) * (ys[i] - ym) for i in range(len(ts))) / stt
            out.append((slope + self.A[ax]) * (1.0 - self.leg_share))
        self.A_end = list(self.A)
        return out

    def _after_sample(self, t, R, f, event, cmd):
        dt = self.period
        f_b = [G * f[k] for k in range(3)]
        kf = dt / (self.leg_swing_tau + dt)
        self.f_swing = [self.f_swing[k] + kf * (f_b[k] - self.f_swing[k]) for k in range(3)]
        if self.w_prev is not None:
            ka = dt / (self.alpha_tau + dt)
            self.alpha_b = [self.alpha_b[k] + ka * ((self.w_meas[k] - self.w_prev[k]) / dt - self.alpha_b[k]) for k in range(3)]
        self.w_prev = list(self.w_meas)
        self.servo.step(t - dt, dt, cmd, f_b, self.alpha_b)  # over the reading's interval, with the commands sent in it
        self._cm = None
        self.joints = [self.servo.q[0], self.servo.q[1]]
        step = self.horn_cmd - self.horn
        if step != 0.0:
            self.horn += clip(step, -self.horn_speed * dt, self.horn_speed * dt)
        Rf = mat_vec(R, f_b)
        for k in range(3):
            self.S_cum[k] += Rf[k] * dt
        for i in range(2):
            for k in range(3):
                self.M[i][k] += R[i][k] * dt
        if event == "liftoff":
            vh = self.v_tp[:2] if self.v_tp is not None else (self.v_lo if self.v_lo is not None else [0.0, 0.0])
            v3 = [vh[0], vh[1], self.vz0]
            v3 = [(v3[k] - self.dc_lo[k]) / (1.0 - self.leg_share) for k in range(3)]
            self._tilt_kf(t, v3)

    def _tilt_kf(self, now, v3):
        if self.lo_records and not self.first:
            t0, S0, v0 = self.lo_records[-1]
            T = now - t0
            F = mat_n(5, diag=1.0)
            for i in range(2):
                for k in range(3):
                    F[i][2 + k] = self.M[i][k]
            Q = mat_n(5)
            for i in range(5):
                Q[i][i] = (self.kf_q[0] if i < 2 else self.kf_q[1]) * T
            P = mm(mm(F, self.P), tr(F))
            P = [[P[i][j] + Q[i][j] for j in range(5)] for i in range(5)]
            e = [(self.S_cum[k] - S0[k]) - (v3[k] - v0[k]) for k in range(3)]
            e[2] -= G * T
            z = [-e[1] / (G * T), e[0] / (G * T)]
            S = [[P[0][0] + self.kf_r, P[0][1]], [P[1][0], P[1][1] + self.kf_r]]
            det = S[0][0] * S[1][1] - S[0][1] * S[1][0]
            Si = [[S[1][1] / det, -S[0][1] / det], [-S[1][0] / det, S[0][0] / det]]
            chi2 = z[0] * (Si[0][0] * z[0] + Si[0][1] * z[1]) + z[1] * (Si[1][0] * z[0] + Si[1][1] * z[1])
            if chi2 > 9.0:  # an odd hop (a push, a hard landing): trusted less
                r = self.kf_r * chi2 / 9.0
                S = [[P[0][0] + r, P[0][1]], [P[1][0], P[1][1] + r]]
                det = S[0][0] * S[1][1] - S[0][1] * S[1][0]
                Si = [[S[1][1] / det, -S[0][1] / det], [-S[1][0] / det, S[0][0] / det]]
            K = [[P[i][0] * Si[0][j] + P[i][1] * Si[1][j] for j in range(2)] for i in range(5)]
            x = [K[i][0] * z[0] + K[i][1] * z[1] for i in range(5)]
            self.P = [[P[i][j] - (K[i][0] * P[0][j] + K[i][1] * P[1][j]) for j in range(5)] for i in range(5)]
            phi = [clip(x[0], -self.max_tilt_step, self.max_tilt_step), clip(x[1], -self.max_tilt_step, self.max_tilt_step)]
            Cm = rotvec(-phi[0], -phi[1], 0.0)
            self.R = mat_mul(Cm, self.R)
            for k in range(3):
                self.gyro_bias[k] += x[2 + k]
            self.S_cum = mat_vec(Cm, self.S_cum)
            v3 = mat_vec(Cm, v3)
            self.lo_records = [(tt, mat_vec(Cm, S), mat_vec(Cm, v)) for tt, S, v in self.lo_records]
        else:
            self.P = self.P
        self.M = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        self.lo_records.append((now, list(self.S_cum), v3))
        self.lo_records = self.lo_records[-4:]


# ---------------------------------------------------------------- string pump
class Pump:
    def __init__(self, C, target_m=None):
        self.target = C["hop_height_m"] if target_m is None else target_m
        self.ki, self.kp = C["pump_ki"], C["pump_kp"]
        self.max_horn = C["max_horn"]
        self.start = C["start_horn"]
        self.reset()

    def reset(self):
        self.horn_cmd = 0.0
        self.integral = self.wind = self.start
        self.contact = Debounce(True)  # dropped from rest: the first liftoff starts the winding
        self.flight_apex = 0.0
        self.hops = 0
        self.apexes = []

    def update(self, t, est):
        event = self.contact.update(est.raw, t)
        if event == "touchdown":
            if self.hops > 0:  # the drop itself is not a hop
                e = self.target - self.flight_apex
                self.integral = clip(self.integral + self.ki * e, 0.0, self.max_horn)
                self.wind = clip(self.integral + self.kp * e, 0.0, self.max_horn)
            self.apexes.append((t, self.flight_apex, self.wind))
            self.hops += 1
            self.horn_cmd = 0.0
        elif event == "liftoff":
            self.horn_cmd = self.wind
            self.flight_apex = 0.0
        elif event == "resume":
            self.horn_cmd = 0.0
        est.set_horn_command(self.horn_cmd)
        if not self.contact.stance:
            self.flight_apex = max(self.flight_apex, est.foot_height())
        return self.horn_cmd


# ---------------------------------------------------------------- balance controller
class Controller:
    def __init__(self, C, v_des=(0.0, 0.0)):
        self.C = C
        self.period = 1.0 / C["rate_hz"]
        self.delay, self.freeze = C["decision_delay_s"], C["freeze_s"]
        self.eps = C["eps"]
        self.max_accel = C["speed_change_m_s2"]
        self.k_i = C["speed_integral_per_hop"]
        self.v_max = C["max_speed_m_s"]
        self.k_turn = C["arm_yaw_per_circulation"]
        self.c_gain = C["stance_c_gain"]
        self.max_sweep = C["max_stance_sweep_deg"]
        self.map_v_gain = C["map_speed_gain"]
        self.max_arm_td = math.radians(C["max_arm_touchdown_deg"])
        self.inertia = C["body_inertia_kg_m2"]
        self.wn, self.zeta = C["servo_wn"], C["servo_zeta"]
        self.lead = C["servo_lead_s"]
        self.servo_range = 1.5
        self.M = C["stance_map"]
        self.v_des = list(v_des)
        self.reset()

    def reset(self, drop_height_m=0.0):
        self.drop_height = drop_height_m
        self.next_time = 0.0
        self.contact = Debounce(False)
        self.stance = False
        self.liftoff_time = 0.0
        self.touchdown_time = 0.0
        self.stance_time = 0.1
        self.at_liftoff = None
        self.joints_at_liftoff = [0.0, 0.0]
        self.yaw_at_liftoff = 0.0
        self.circulation = 0.0
        self.prev_a = None
        self.yaw_rate = 0.0
        self.hold = [0.0, 0.0]
        self.lean_td = [0.0, 0.0]
        self.a_td = [0.0, 0.0]
        self.v_td = [0.0, 0.0]
        self._a_last = None
        self.a_rate = [0.0, 0.0]
        self.decided = False
        self.lo = None
        self.flight_time_est = 0.43
        self.sweep = [0.0, 0.0]
        self.v_ref = [0.0, 0.0]
        self.v_int = [0.0, 0.0]
        self.joints_td = [0.0, 0.0]
        self.spin = [0.0, 0.0]
        self.cmd = [0.0, 0.0]

    # --- stance map ---
    def map_terms(self, name, lean, a, v, a_rate):
        """Per axis: the map's output without the sweep, and its slope per deg of sweep D."""
        base, kD = [0.0, 0.0], [0.0, 0.0]
        s = abs(v[0])
        for j in (0, 1):
            Mj = self.M[name][j]
            b = Mj[0] * math.degrees(lean[j]) + Mj[1] * math.degrees(a[j]) + Mj[2] * v[j] + Mj[3]
            k = Mj[4]
            if len(Mj) > 5:
                b += Mj[5] * math.degrees(a_rate[j])
            if len(Mj) > 10:
                b += s * (Mj[6] * v[j] + Mj[7] * math.degrees(lean[j]) + Mj[8] * math.degrees(a[j]) + Mj[10])
                k += s * Mj[9]
            base[j], kD[j] = b, k
        return base, kD

    def stance_sweep(self, lean, a, v, a_rate):
        S0, kS = self.map_terms("S", lean, a, v, a_rate)
        l0, kl = self.map_terms("lean", lean, a, v, a_rate)
        a0, ka = self.map_terms("a", lean, a, v, a_rate)
        T = max(self.flight_time_est, 0.1)
        kappa = self.c_gain * math.radians(1.0) * self.inertia * 1000.0 / T
        out = [0.0, 0.0]
        for j in (0, 1):
            c0, kc = l0[j] + self.eps * a0[j], kl[j] + self.eps * ka[j]
            D = -(S0[j] + kappa * c0) / (kS[j] + kappa * kc)
            out[j] = math.radians(clip(D, -self.max_sweep, self.max_sweep))
        return out

    def map_v_lo(self, c_td, a_td, v):
        lean = [c_td[j] - self.eps * a_td[j] for j in (0, 1)]
        D = self.stance_sweep(lean, a_td, v, [0.0, 0.0])
        v0, kv = self.map_terms("v", lean, a_td, v, [0.0, 0.0])
        return [v0[j] + kv[j] * math.degrees(D[j]) for j in (0, 1)]

    def map_arm_td(self, c_td, v, v_tgt):
        goal = [v[j] + self.map_v_gain * (v_tgt[j] - v[j]) for j in (0, 1)]
        da = math.radians(1.0)
        v0 = self.map_v_lo(c_td, [0.0, 0.0], v)
        v1 = self.map_v_lo(c_td, [da, da], v)
        return [clip((goal[j] - v0[j]) / ((v1[j] - v0[j]) / da), -self.max_arm_td, self.max_arm_td) for j in (0, 1)]

    # --- the controller, at rate_hz ---
    def update(self, t, est):
        if t + 1e-9 < self.next_time:
            return self.cmd
        self.next_time += self.period
        if self.next_time < t:
            self.next_time = t + self.period
        alpha, roll = self._update(t, est)
        self.cmd = [clip(alpha, -self.servo_range, self.servo_range), clip(roll, -self.servo_range, self.servo_range)]
        return self.cmd

    def _update(self, t, est):
        R = est.R
        yaw = math.atan2(R[1][0], R[0][0])
        cy, sy = math.cos(yaw), math.sin(yaw)
        # speed target: toward v_des, inside the along / across-bows ellipse, ramped
        vg = list(self.v_des)
        vb = [cy * vg[0] + sy * vg[1], -sy * vg[0] + cy * vg[1]]
        r = math.sqrt((vb[0] / self.v_max[0]) ** 2 + (vb[1] / self.v_max[1]) ** 2)
        if r > 1.0:
            vg = [vg[0] / r, vg[1] / r]
        step = self.max_accel * self.period
        dv = [vg[0] - self.v_ref[0], vg[1] - self.v_ref[1]]
        n = math.sqrt(dv[0] ** 2 + dv[1] ** 2)
        f = min(1.0, step / max(n, 1e-12))
        self.v_ref = [self.v_ref[0] + dv[0] * f, self.v_ref[1] + dv[1] * f]

        def to_head(x):  # world -> heading frame
            return [cy * x[0] + sy * x[1], -sy * x[0] + cy * x[1]]

        def to_world(x):
            return [cy * x[0] - sy * x[1], sy * x[0] + cy * x[1]]

        lean = to_head([math.asin(clip(R[0][2], -1.0, 1.0)), math.asin(clip(R[1][2], -1.0, 1.0))])
        v_tgt = [self.v_ref[0] + self.v_int[0], self.v_ref[1] + self.v_int[1]]
        joints = list(est.joints)
        a = [joints[0], -joints[1]]
        if self._a_last is not None:
            k = self.period / (0.004 + self.period)
            self.a_rate = [self.a_rate[j] + k * ((a[j] - self._a_last[j]) / self.period - self.a_rate[j]) for j in (0, 1)]
        self._a_last = list(a)
        c_now = [lean[0] + self.eps * a[0], lean[1] + self.eps * a[1]]
        if self.at_liftoff is None:
            self.at_liftoff = c_now
        event = self.contact.update(est.raw, t)
        if event == "touchdown":
            if self.liftoff_time > 0.0:
                self.flight_time_est = t - self.liftoff_time
            self.touchdown_time = t
            self.hold = list(joints)
            self.lean_td = list(lean)
            self.a_td = list(a)
            v_now = est.v_lo if est.v_lo is not None else [0.0, 0.0]
            self.v_td = to_head(v_now)
            self.sweep = self.stance_sweep(self.lean_td, self.a_td, self.v_td, self.a_rate)
        elif event == "liftoff":
            self.stance_time = t - self.touchdown_time
            self.liftoff_time = t
            self.at_liftoff = c_now
            self.yaw_at_liftoff, self.circulation = yaw, 0.0
            self.joints_at_liftoff = list(joints)
            self.decided = False
            self.lo = (est.t_lo, est.vz0, 0.0, est.L_lo)
        self.stance = self.contact.stance
        if self.lo is None:  # the release: dropped at rest from a known height
            self.lo = (t, 0.0, self.drop_height, est.leg())
        if self.stance:
            s = min((t - self.touchdown_time) / max(self.stance_time, self.period), 1.0)
            ramp = 0.5 * (1.0 - math.cos(math.pi * s))
            self.prev_a = None
            return [self.hold[0] + self.sweep[0] * ramp, self.hold[1] - self.sweep[1] * ramp]
        elapsed = t - self.liftoff_time
        if self.prev_a is not None:
            self.circulation += self.prev_a[0] * (a[1] - self.prev_a[1]) - self.prev_a[1] * (a[0] - self.prev_a[0])
        self.prev_a = list(a)
        if elapsed < self.delay:
            return self.joints_at_liftoff
        el = max(elapsed, self.period)
        self.spin = [(c_now[j] - self.at_liftoff[j]) / el for j in (0, 1)]
        self.yaw_rate = (wrap(yaw - self.yaw_at_liftoff) + self.k_turn * self.circulation) / el
        v = est.v_lo if est.v_lo is not None else [0.0, 0.0]
        L_c = est.cm_over_foot()[2]
        tau = t - self.lo[0]
        vz = self.lo[1] - G * tau
        height = max(self.lo[2] + self.lo[1] * tau - 0.5 * G * tau * tau - (L_c - self.lo[3]), 0.0)
        t_r = (vz + math.sqrt(max(vz * vz + 2.0 * G * height, 0.0))) / G
        if not self.decided:
            self.decided = True
            self.plan_time, self.plan_joints = t, list(joints)
            self.v_int = [self.v_int[j] + self.k_i * (self.v_ref[j] - v[j]) for j in (0, 1)]
        if t_r > self.freeze:
            c_td = [c_now[j] + self.spin[j] * t_r for j in (0, 1)]
            a_td = self.map_arm_td(c_td, to_head(v), to_head(v_tgt))
            self.joints_td = [clip(a_td[0], -self.servo_range, self.servo_range), clip(-a_td[1], -self.servo_range, self.servo_range)]
        if t_r <= self.freeze:
            return self.joints_td
        T = max(t + t_r - self.plan_time, self.period)
        s, ds, dds = quintic(min((t + self.lead - self.plan_time) / T, 1.0))
        out = [0.0, 0.0]
        for j in (0, 1):
            delta = self.joints_td[j] - self.plan_joints[j]
            r_, rd, rdd = self.plan_joints[j] + delta * s, delta * ds / T, delta * dds / (T * T)
            out[j] = r_ + 2.0 * self.zeta / self.wn * rd + rdd / (self.wn * self.wn)
        return out


# ---------------------------------------------------------------- everything together
class Hopper:
    """Call ``rest(acc, gyro)`` with readings at rest before the drop (once is enough), ``release(t)`` at the
    moment of the drop, then ``step(t, acc, gyro)`` for every IMU reading.  Returns [arm, roll, horn] (rad)."""

    def __init__(self, C=None, imu_rate_hz=1000.0, v_des=(0.0, 0.0), hop_height_m=None):
        C = C or DEFAULT_CONST
        self.C = C
        self.est = Estimator(C, imu_rate_hz)
        self.ctl = Controller(C, v_des)
        self.pump = Pump(C, hop_height_m)
        self.out = [0.0, 0.0, 0.0]

    def set_speed(self, vx, vy=0.0):
        self.ctl.v_des = [vx, vy]

    def rest(self, acc, gyro):
        self.est.update(0.0, acc, gyro, [0.0, 0.0])

    def release(self, t, drop_height_m):
        self.est.t_lo = t
        self.est.L_lo = self.est.leg()
        self.ctl.next_time = t
        self.ctl.liftoff_time = t
        self.ctl.lo = (t, 0.0, drop_height_m, self.est.L_lo)

    def step(self, t, acc, gyro):
        self.est.update(t, acc, gyro, self.out[:2])
        arm, roll = self.ctl.update(t, self.est)
        horn = self.pump.update(t, self.est)
        self.out = [arm, roll, horn]
        return self.out
