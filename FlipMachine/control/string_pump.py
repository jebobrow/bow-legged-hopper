"""Hop height control with the string (model/builder.py, string=True).

One servo on the upper mass winds both string ends on a crank horn of radius
r: at horn angle h each end is pulled in r sin(h), so the string is
2 r sin(h) shorter than the unloaded leg.

  * Flight: wind the horn to this hop's angle.  The string is tight, so the
    servo pulls the bows into compression (the leg gets shorter) and stores
    energy in them.
  * Touchdown: unwind to 0.  The leg is being squashed by the landing, so the
    string is slack and unwinding costs nothing.  At liftoff the leg pushes
    out to its full length, past where it was held in flight, and the energy
    stored in flight goes into the hop.

The wind angle is set once per hop from the last flight's height (PI control
on the foot's highest clearance).

The wind is capped (robot.json string.max_horn_deg, 50 deg): the horn must be
back at 0 before liftoff, and ground contact lasts only about 0.1 s, which is
50 deg for a 0.12 s/60 deg servo.  A deeper wind is not fully unwound by
liftoff: the string catches the leg, the energy goes into the servo, and the
hop gets lower.

The servo is a speed-limited hobby servo: it slews at its no-load speed,
slowed in proportion to the torque it pulls against (stall at stall_torque),
and is pulled backward if the string asks for more than that.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import mujoco
import numpy as np

from config.robot import INCH_TO_M, PROJECT_ROOT, HopperConfig
from control.measure import ContactDebounce, foot_contact, foot_geoms

PUMP_PARAMS_PATH = PROJECT_ROOT / "config" / "string_pump.json"


def load_pump_params(path: str | Path = PUMP_PARAMS_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass
class StringPumpLog:
    t: list = field(default_factory=list)
    horn: list = field(default_factory=list)  # rad
    tension: list = field(default_factory=list)  # N, in each half of the string
    torque: list = field(default_factory=list)  # N*m on the servo
    length: list = field(default_factory=list)  # string length setting (m)

    def arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in self.__dict__.items()}


class StringPump:
    def __init__(self, model: mujoco.MjModel, cfg: HopperConfig, params: Optional[Mapping[str, Any]] = None,
                 hop_height_in: Optional[float] = None):
        p = dict(params or load_pump_params())
        s = cfg.string
        self.model = model
        self.target = float(p["hop_height_in"] if hop_height_in is None else hop_height_in) * INCH_TO_M
        self.r = s.horn_radius_m
        self.speed = np.radians(60.0) / s.servo_s_per_60deg
        self.stall = s.stall_torque_nm
        self.max_horn = s.max_horn_rad
        self.start_horn = np.radians(float(p["start_horn_deg"]))
        self.gain = np.radians(float(p["ki_deg_per_in"])) / INCH_TO_M
        self.kp = np.radians(float(p["kp_deg_per_in"])) / INCH_TO_M
        self.rest_length = cfg.string_rest_length()  # string length at horn 0
        self.tendon = model.tendon("string").id
        self.foot = model.body("foot").id
        self.foot_radius = cfg.foot.radius_m
        self.ground_z = 0.0  # floor height under the foot (a terrain test sets it)
        self.imu = None  # an ImuEstimator: contact and flight height from the accelerometer only
        self.foot_geoms = foot_geoms(model)
        self.contact = ContactDebounce()
        # Hop lower while it recovers: the target drops by recover_in_per_deg for each degree the arm sat off
        # center at touchdown past recover_free_deg (remembered over a few hops), down to recover_min_in.
        self.recover_k = float(p.get("recover_in_per_deg", 0.0)) * INCH_TO_M
        self.recover_free = float(p.get("recover_free_deg", 5.0))
        self.recover_min = float(p.get("recover_min_in", 6.0)) * INCH_TO_M
        self.recover_memory = float(p.get("recover_memory_per_hop", 0.7))
        self.disturb_deg = 0.0  # set by WithString from the balance controller: arm off center at touchdown, deg
        self.reset()

    def reset(self) -> None:
        self.horn = 0.0
        self.horn_cmd = 0.0
        self.integral = self.start_horn
        self.wind = self.start_horn
        self.contact.reset(True)  # dropped from rest: the first liftoff starts the winding
        self.dist = 0.0
        self.flight_apex = 0.0
        self.apexes: list = []  # (time, highest foot clearance in the flight, wind angle used)
        self.last_time = None
        self.log = StringPumpLog()
        self.model.tendon_range[self.tendon, 1] = self.rest_length

    def foot_contact(self, data) -> bool:
        return foot_contact(data, self.foot_geoms)

    def tension(self, data) -> float:
        if data.ten_length[self.tendon] < self.model.tendon_range[self.tendon, 1]:
            return 0.0  # slack: no tendon-limit row (quick exit; the scan below is the slow part)
        n = data.nefc
        hit = np.flatnonzero((data.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON) & (data.efc_id[:n] == self.tendon))
        return abs(float(data.efc_force[hit[0]])) if hit.size else 0.0

    def __call__(self, data) -> None:
        dt = self.model.opt.timestep if self.last_time is None else data.time - self.last_time
        self.last_time = data.time
        raw = self.imu.raw if self.imu is not None else self.foot_contact(data)
        event = self.contact.update(raw, data.time)
        if event == "touchdown":  # unwind, and set the next hop's wind from this one's height
            first = not self.apexes
            self.apexes.append((data.time, self.flight_apex, self.wind))
            if not first:  # the drop itself is not a hop
                self.dist = max(self.disturb_deg, self.recover_memory * self.dist)
                target = max(self.target - self.recover_k * max(self.dist - self.recover_free, 0.0), min(self.recover_min, self.target))
                error = target - self.flight_apex
                self.integral = float(np.clip(self.integral + self.gain * error, 0.0, self.max_horn))
                self.wind = float(np.clip(self.integral + self.kp * error, 0.0, self.max_horn))
            self.horn_cmd = 0.0
        elif event == "liftoff":  # wind for this flight
            self.horn_cmd = self.wind
            self.flight_apex = 0.0
        elif event == "resume":  # the landing bounced: keep unwinding
            self.horn_cmd = 0.0
        if self.imu is not None and hasattr(self.imu, "set_horn_command"):
            self.imu.set_horn_command(self.horn_cmd, self.speed)  # the estimator runs its own horn model
        if not self.contact.stance:
            if self.imu is not None:  # dead-reckoned from the accelerometer's liftoff speed
                self.flight_apex = max(self.flight_apex, self.imu.foot_height(data))
            else:
                self.flight_apex = max(self.flight_apex, float(data.xpos[self.foot][2]) - self.foot_radius - self.ground_z)

        # Servo: both string ends on the horn, so the horn feels twice the tension.
        tension = self.tension(data)
        torque = 2.0 * tension * self.r * math.cos(self.horn)
        step = self.horn_cmd - self.horn
        if step > 0:  # winding against the string
            rate = self.speed * max(1.0 - torque / self.stall, 0.0)
            self.horn += min(step, rate * dt)
        else:
            self.horn += max(step, -self.speed * dt)
        if torque > self.stall:  # the string wins and pulls the horn back
            self.horn -= self.speed * (torque / self.stall - 1.0) * dt
        self.horn = min(max(self.horn, 0.0), self.max_horn)
        length = self.rest_length - 2.0 * self.r * math.sin(self.horn)
        self.model.tendon_range[self.tendon, 1] = length

        L = self.log
        L.t.append(data.time)
        L.horn.append(self.horn)
        L.tension.append(tension)
        L.torque.append(torque)
        L.length.append(length)


class WithString:
    """Runs the balance controller and the string pump together."""

    def __init__(self, balance, pump: Optional[StringPump]):
        self.balance, self.pump = balance, pump

    def reset(self) -> None:
        self.balance.reset()
        if self.pump is not None:
            self.pump.reset()

    def __call__(self, data) -> None:
        self.balance(data)
        if self.pump is not None:
            a_td = getattr(self.balance, "a_td", None)
            if a_td is not None:
                self.pump.disturb_deg = float(np.degrees(np.linalg.norm(a_td)))
            self.pump(data)

    def __getattr__(self, name):
        return getattr(self.balance, name)
