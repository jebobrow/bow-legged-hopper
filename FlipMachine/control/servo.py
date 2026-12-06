"""Arm servo stiffness while the foot is down.

Each gimbal servo is modeled as a PD loop tuned for the arm in the air
(robot.json arm.servo_wn_hz, servo_zeta).  At landing the robot decelerates
at about 10 g, and the hanging arm, a pendulum in that 10 g, pulls hard toward
hanging straight down.  With the flight gains the servo cannot hold it: the arm swings
back 10-30 deg during the ~0.1 s stance and kicks the body's spin.

A controller can ask for a stiffer hold on the ground (both servos): ``hold_gain`` times the
P gain (and sqrt(hold_gain) times the D gain, which keeps the damping ratio)
from touchdown to liftoff.  Real hobby servos push near their full torque for
a few degrees of error, so they hold much harder than a 3 Hz swing suggests;
a smart servo (e.g. Dynamixel) can be given these gains directly.
"""

from __future__ import annotations

import mujoco
import numpy as np


class ServoGains:
    def __init__(self, model: mujoco.MjModel, actuator: int):
        self.model, self.actuator = model, actuator
        self.kp = float(model.actuator_gainprm[actuator, 0])
        self.kv = float(-model.actuator_biasprm[actuator, 2])

    def scale(self, hold_gain: float) -> None:
        """P gain x hold_gain, D gain x sqrt(hold_gain); 1 restores the flight gains."""
        kp, kv = self.kp * hold_gain, self.kv * hold_gain**0.5
        self.model.actuator_gainprm[self.actuator, 0] = kp
        self.model.actuator_biasprm[self.actuator, 1] = -kp
        self.model.actuator_biasprm[self.actuator, 2] = -kv


# Hiwonder HPS-3527SG at 7.4 V (2S LiPo): 30 kg*cm stall, 0.13 s per 60 deg with no load
# (hiwonder.com / RobotShop data, 2026-10-30).  Used for all three servos in the parts list.
HPS3527SG = dict(name="Hiwonder HPS-3527SG at 7.4 V", stall_nm=30.0 * 0.0980665, s_per_60deg=0.13)


class MotorCurve:
    """Speed limit of a real servo motor on the gimbal servos.

    A DC motor's torque falls in a straight line with speed: full stall torque
    at rest, zero at its no-load speed.  So the torque the servo can push in
    the direction it is already turning is stall x (1 - speed / no-load speed),
    and it can never turn faster than its no-load speed.  Braking (pushing
    against the motion) is allowed up to the stall torque.  Each step this sets
    the actuators' force limits from the joint speeds; the PD law in the model
    is unchanged, so the servo is exactly as before until it runs into the curve.

    The no-load speed is taken as 60 deg / the datasheet time, which is
    cautious: the datasheet time includes speeding up from rest.
    """

    def __init__(self, model: mujoco.MjModel, actuators, stall_nm: float, s_per_60deg: float, **_):
        self.model = model
        self.actuators = list(actuators)
        self.dofs = [int(model.jnt_dofadr[model.actuator_trnid[a, 0]]) for a in self.actuators]
        self.stall = float(stall_nm)
        self.no_load = float(np.radians(60.0) / s_per_60deg)  # rad/s
        import os as _os, json as _js
        self.curve = np.array(_js.loads(_os.environ["MOTOR_CURVE"]), float) if _os.environ.get("MOTOR_CURVE") else None
        self.reset()

    def reset(self) -> None:
        self.peak_speed = 0.0  # rad/s, fastest joint speed seen
        self.limited_steps = 0  # steps where a servo wanted more torque than the curve allowed
        self.steps = 0
        self.peak_use = 0.0  # largest share of the torque the curve allowed at that speed (1 = on the limit)
        self.peak_torque = 0.0  # N*m
        self.ranges = [(-self.stall, self.stall) for _ in self.actuators]  # limits used for the last step

    def __call__(self, data: mujoco.MjData) -> None:
        self.steps += 1
        for k, (a, dof) in enumerate(zip(self.actuators, self.dofs)):
            w = float(data.qvel[dof])
            self.peak_speed = max(self.peak_speed, abs(w))
            fall = w / self.no_load
            hi = self.stall * min(1.0, max(0.0, 1.0 - fall))
            lo = -self.stall * min(1.0, max(0.0, 1.0 + fall))
            if k == 0 and self.curve is not None:  # pitch drive with a measured torque-speed curve (env MOTOR_CURVE: [[deg/s, N*m], ...])
                wd = np.degrees(w); c = lambda x: float(np.interp(abs(x), self.curve[:, 0], self.curve[:, 1], right=0.0))
                hi = c(wd) if wd > 0 else self.curve[0, 1]
                lo = -(c(wd) if wd < 0 else self.curve[0, 1])
            f = float(data.actuator_force[a])  # last step's torque, made under last step's limits
            self.peak_torque = max(self.peak_torque, abs(f))
            room = self.ranges[k][1] if f > 0 else -self.ranges[k][0]  # torque the curve allowed on that side
            use = abs(f) / room if room > 0 else (1.0 if f != 0 else 0.0)
            self.peak_use = max(self.peak_use, use)
            if use >= 1.0 - 1e-6:
                self.limited_steps += 1
            self.model.actuator_forcerange[a] = self.ranges[k] = (lo, hi)


class HobbyServo:
    """The electronics and motor of the two gimbal hobby servos (robot.json arm.servo_model "hobby").

    Call it every physics step after the controller has written its commands to data.ctrl.  The command
    is sampled once per PWM frame (servo_frame_s) and reaches the servo servo_delay_s later; data.ctrl is
    then overwritten with what the servo is acting on.  The motor's torque-speed line (MotorCurve) limits
    the torque.  The PD law itself (stiffness and damping) is in the model's actuators (model/builder.py).
    """

    def __init__(self, model: mujoco.MjModel, arm_cfg, actuators=None):
        if actuators is None:
            actuators = [model.actuator("arm_servo").id, model.actuator("roll_servo").id]
        self.acts = list(actuators)
        self.frame = float(arm_cfg.servo_frame_s)
        self.delay = float(arm_cfg.servo_delay_s)
        self.motor = MotorCurve(model, self.acts, stall_nm=arm_cfg.servo_stall_nm, s_per_60deg=arm_cfg.servo_s_per_60deg)
        self.reset()

    def reset(self) -> None:
        self.next_frame = None
        self.queue = []
        self.applied = None
        self.motor.reset()

    def __call__(self, data: mujoco.MjData) -> None:
        t = float(data.time)
        cmd = np.array([data.ctrl[a] for a in self.acts])
        if self.applied is None:
            self.applied = cmd.copy()
            self.next_frame = t
        if self.frame <= 0.0 or t >= self.next_frame - 1e-12:
            self.queue.append((t + self.delay, cmd))
            if self.frame > 0.0:
                self.next_frame += self.frame * max(1, int((t - self.next_frame) // self.frame) + 1)
        while self.queue and self.queue[0][0] <= t + 1e-12:
            self.applied = self.queue.pop(0)[1]
        for a, u in zip(self.acts, self.applied):
            data.ctrl[a] = u
        self.motor(data)


class SeriesServo:
    """A stiff hobby servo driving the arm through a torsion spring (robot.json arm.servo_model "series").

    The model's arm and roll actuators are the springs: torque k (h - q) + c (h' - q'), where h is the
    servo horn's angle and q the arm's (k, c from arm.spring_hz, spring_zeta; model/builder.py).  This class
    moves the horns.  Each horn is the servo's own position loop (stall torque at servo_full_torque_error_deg
    of error, servo_flight_zeta of damping on its rotor), pushing the motor's rotor inertia seen through the
    gears (servo_armature_kg_m2) against the spring, with the torque-speed line of the motor; commands are
    taken at the PWM frame rate (servo_frame_s) and act servo_delay_s later.  Call it every physics step
    after the controller has written its commands to data.ctrl: it writes h + (c/k) h' back to data.ctrl,
    which makes the actuator's PD force exactly the spring and damper force.
    """

    def __init__(self, model: mujoco.MjModel, arm_cfg, actuators=None):
        if actuators is None:
            actuators = [model.actuator("arm_servo").id, model.actuator("roll_servo").id]
        self.model = model
        self.acts = list(actuators)
        self.dofs = [int(model.jnt_dofadr[model.actuator_trnid[a, 0]]) for a in self.acts]
        self.qs = [int(model.jnt_qposadr[model.actuator_trnid[a, 0]]) for a in self.acts]
        self.k = np.array([float(model.actuator_gainprm[a, 0]) for a in self.acts])
        self.c = np.array([float(-model.actuator_biasprm[a, 2]) for a in self.acts])
        self.frame = float(arm_cfg.servo_frame_s)
        self.delay = float(arm_cfg.servo_delay_s)
        self.stall = float(arm_cfg.servo_stall_nm)
        self.no_load = float(np.radians(60.0) / arm_cfg.servo_s_per_60deg)
        self.J = max(float(arm_cfg.servo_armature_kg_m2), 1e-5)
        self.kp = self.stall / np.radians(arm_cfg.servo_full_torque_error_deg)
        self.kv = 2.0 * float(arm_cfg.servo_flight_zeta) * np.sqrt(self.kp * self.J)
        self.reset()

    def reset(self) -> None:
        self.next_frame = None
        self.queue = []
        self.applied = None
        self.h = None  # horn angles (rad)
        self.hd = np.zeros(2)
        self.t = None
        self.peak_torque = 0.0  # servo output torque, N*m
        self.peak_spring_deg = 0.0  # largest spring wind-up, deg
        self.limited_steps = 0
        self.steps = 0

    def __call__(self, data: mujoco.MjData) -> None:
        t = float(data.time)
        cmd = np.array([data.ctrl[a] for a in self.acts])
        q = np.array([data.qpos[i] for i in self.qs])
        qd = np.array([data.qvel[i] for i in self.dofs])
        if self.applied is None:
            self.applied = cmd.copy()
            self.next_frame = t
            self.h = q.copy()  # the horn starts where the arm is
            self.t = t
        if self.frame <= 0.0 or t >= self.next_frame - 1e-12:
            self.queue.append((t + self.delay, cmd))
            if self.frame > 0.0:
                self.next_frame += self.frame * max(1, int((t - self.next_frame) // self.frame) + 1)
        while self.queue and self.queue[0][0] <= t + 1e-12:
            self.applied = self.queue.pop(0)[1]
        dt = t - self.t if t > self.t else self.model.opt.timestep
        self.t = t
        spring = self.k * (self.h - q) + self.c * (self.hd - qd)
        torque = self.kp * (self.applied - self.h) - self.kv * self.hd
        fall = self.hd / self.no_load
        hi = self.stall * np.clip(1.0 - fall, 0.0, 1.0)
        lo = -self.stall * np.clip(1.0 + fall, 0.0, 1.0)
        limited = (torque > hi) | (torque < lo)
        torque = np.clip(torque, lo, hi)
        self.hd = self.hd + dt * (torque - spring) / self.J
        self.h = self.h + dt * self.hd
        self.steps += 1
        self.limited_steps += int(limited.any())
        self.peak_torque = max(self.peak_torque, float(np.max(np.abs(torque))))
        self.peak_spring_deg = max(self.peak_spring_deg, float(np.degrees(np.max(np.abs(self.h - q)))))
        for a, h, hd, k, c in zip(self.acts, self.h, self.hd, self.k, self.c):
            data.ctrl[a] = h + c / k * hd
