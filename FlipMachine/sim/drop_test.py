"""Stepping and logging for the 3D drop test (no viewer code here)."""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from config.robot import HopperConfig
from control.measure import arm_deflection, body_lean, foot_contact, foot_geoms

FALL_TILT_DEG = 45.0
COS_FALL_TILT = float(np.cos(np.radians(FALL_TILT_DEG)))


@dataclass
class DropLog:
    t: list = field(default_factory=list)
    pos: list = field(default_factory=list)  # body position, world (m)
    lean: list = field(default_factory=list)  # [toward body +x, toward body +y] (rad)
    yaw: list = field(default_factory=list)
    arm: list = field(default_factory=list)  # arm deflection [alpha, -roll] (rad)
    roll: list = field(default_factory=list)
    alpha: list = field(default_factory=list)
    in_contact: list = field(default_factory=list)
    clearance: list = field(default_factory=list)  # foot bottom height (m)

    def arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in self.__dict__.items()}


class DropTest:
    """Owns a compiled model and data and steps one drop."""

    def __init__(self, model: mujoco.MjModel, cfg: HopperConfig, controller=None, log_every: int = 1):
        """``controller(data)`` is called before every physics step, if given.  The log gets every
        ``log_every``-th step (10 at the 0.1 ms step is 1 kHz, enough for plots and much faster); the fall
        check runs every step."""
        self.log_every = max(int(log_every), 1)
        self.steps = 0
        self.model, self.cfg, self.controller = model, cfg, controller
        self.data = mujoco.MjData(model)
        self.upper = model.body("upper").id
        self.foot = model.body("foot").id
        self.roll_q = int(model.joint("roll").qposadr[0])
        self.arm_q = int(model.joint("arm").qposadr[0])
        self.root_q = int(model.joint("root").qposadr[0])
        self.root_v = int(model.joint("root").dofadr[0])
        self.foot_geoms = foot_geoms(model)
        self.log = DropLog()
        self.fall_time = None

    def reset(self, drop_m: float, lean_deg=(0.0, 0.0), yaw_rate_deg_s: float = 0.0, speed_m_s=(0.0, 0.0)) -> None:
        mujoco.mj_resetData(self.model, self.data)
        if self.controller is not None:
            self.controller.reset()
        q = self.data.qpos
        q[self.root_q + 2] += drop_m
        # Lean toward +x is a rotation about +y; toward +y is about -x.
        quat = np.zeros(4)
        rot = np.radians([-lean_deg[1], lean_deg[0], 0.0])
        mujoco.mju_axisAngle2Quat(quat, rot / (np.linalg.norm(rot) or 1.0), np.linalg.norm(rot))
        q[self.root_q + 3:self.root_q + 7] = quat
        self.data.qvel[self.root_v:self.root_v + 2] = speed_m_s
        self.data.qvel[self.root_v + 5] = np.radians(yaw_rate_deg_s)
        mujoco.mj_forward(self.model, self.data)
        self.log = DropLog()
        self.fall_time = None
        self.steps = 0
        self.record()

    def record(self) -> None:
        d = self.data
        R = d.xmat[self.upper].reshape(3, 3)
        roll, alpha = d.qpos[self.roll_q], d.qpos[self.arm_q]
        L = self.log
        L.t.append(d.time)
        L.pos.append(d.xpos[self.upper].copy())
        L.lean.append(body_lean(d, self.upper))
        L.yaw.append(float(np.arctan2(R[1, 0], R[0, 0])))
        L.arm.append(arm_deflection(roll, alpha))
        L.roll.append(roll)
        L.alpha.append(alpha)
        L.in_contact.append(foot_contact(d, self.foot_geoms))
        L.clearance.append(float(d.xpos[self.foot][2] - self.cfg.foot.radius_m))
        self.check_fall()

    def check_fall(self) -> None:
        if self.fall_time is None and self.data.xmat[self.upper, 8] < COS_FALL_TILT:  # tilt past FALL_TILT_DEG
            self.fall_time = float(self.data.time)

    def step(self) -> None:
        if self.controller is not None:
            self.controller(self.data)
        mujoco.mj_step(self.model, self.data)
        self.steps += 1
        if self.steps % self.log_every == 0:
            self.record()
        else:
            self.check_fall()

    def run(self, drop_m: float, duration_s: float, lean_deg=(0.0, 0.0), yaw_rate_deg_s: float = 0.0,
            speed_m_s=(0.0, 0.0), stop_on_fall: bool = True) -> DropLog:
        self.reset(drop_m, lean_deg, yaw_rate_deg_s, speed_m_s)
        for _ in range(int(round(duration_s / self.model.opt.timestep))):
            self.step()
            if stop_on_fall and self.fall_time is not None and self.data.time > self.fall_time + 0.3:
                break
        return self.log
