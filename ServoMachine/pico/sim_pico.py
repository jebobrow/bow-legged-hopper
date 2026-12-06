#!/usr/bin/env python3
"""Run pico/hopctl.py (the Pico controller) on the MuJoCo robot, exactly as the robot would run it.

The sim is only the plant: the robot, the two gimbal hobby servos (PWM frame, delay, motor curve) and the
string servo (speed and stall against the string's pull).  hopctl.py sees only what the Pico would:
IMU readings (averaged over each sample period, with noise, rest-calibration residuals and gyro bias) and
the time; it sends three servo commands.

    python -m pico.sim_pico                       # hop in place 12 s, print each second
    python -m pico.sim_pico --v 0.6 --duration 20 # run at 0.6 m/s along X
    python -m pico.sim_pico --imu-hz 500          # IMU / controller rate the Pico can manage
    python -m pico.sim_pico --view                # MuJoCo viewer
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time as wall

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import numpy as np

from config.robot import INCH_TO_M, load_config
from control.servo import HobbyServo
from model.builder import build_xml
from pico import hopctl
from pico.export_const import build as build_const

G = 9.81


class StringPlant:
    """The string servo: slews toward its command at its no-load speed, slowed by the string's pull,
    pulled back past stall (control/string_pump.py's physical part)."""

    def __init__(self, m, cfg):
        s = cfg.string
        self.m = m
        self.r, self.speed, self.stall, self.max_horn = s.horn_radius_m, math.radians(60.0) / s.servo_s_per_60deg, s.stall_torque_nm, s.max_horn_rad
        self.rest_length = cfg.string_rest_length()
        self.tendon = m.tendon("string").id
        self.reset()

    def reset(self):
        self.horn, self.cmd = 0.0, 0.0
        self.m.tendon_range[self.tendon, 1] = self.rest_length

    def tension(self, d):
        if d.ten_length[self.tendon] < self.m.tendon_range[self.tendon, 1]:
            return 0.0
        n = d.nefc
        hit = np.flatnonzero((d.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON) & (d.efc_id[:n] == self.tendon))
        return abs(float(d.efc_force[hit[0]])) if hit.size else 0.0

    def __call__(self, d, dt):
        torque = 2.0 * self.tension(d) * self.r * math.cos(self.horn)
        step = self.cmd - self.horn
        if step > 0:
            self.horn += min(step, self.speed * max(1.0 - torque / self.stall, 0.0) * dt)
        else:
            self.horn += max(step, -self.speed * dt)
        if torque > self.stall:
            self.horn -= self.speed * (torque / self.stall - 1.0) * dt
        self.horn = min(max(self.horn, 0.0), self.max_horn)
        self.m.tendon_range[self.tendon, 1] = self.rest_length - 2.0 * self.r * math.sin(self.horn)


class Rig:
    """Plant + IMU + the Pico controller."""

    def __init__(self, cfg=None, plant_cfg=None, imu_hz=1000.0, ctrl_hz=None, v_des=(0.0, 0.0), dt=2e-4, seed=0,
                 accel_noise_g=0.009, gyro_noise=0.002, gyro_bias=0.0005, accel_bias_z_g=0.01, level_cal_deg=0.05,
                 pushes=(), C=None):
        self.cfg = cfg or load_config()
        self.pcfg = plant_cfg or self.cfg
        self.m = mujoco.MjModel.from_xml_string(build_xml(self.pcfg, dt=dt, string=True))
        self.d = mujoco.MjData(self.m)
        self.servo = HobbyServo(self.m, self.pcfg.arm)
        self.string = StringPlant(self.m, self.pcfg)
        C = dict(C or build_const(self.cfg))
        if ctrl_hz is not None:
            C["rate_hz"] = float(ctrl_hz)
        self.C = C
        self.imu_hz = imu_hz
        self.v_des = v_des
        self.rng = np.random.default_rng(seed)
        self.noise_a, self.noise_g = accel_noise_g, gyro_noise
        self.gyro_bias = gyro_bias * self.rng.choice([-1, 1], 3) * self.rng.uniform(0.5, 1.0, 3)
        lev = math.radians(level_cal_deg) * self.rng.standard_normal(2)
        bz = accel_bias_z_g * self.rng.choice([-1, 1]) * self.rng.uniform(0.5, 1.0)
        self.acc_resid = np.array([-lev[0], -lev[1], bz])  # left after the rest calibration (g)
        self.acc_adr = self.m.sensor_adr[self.m.sensor("imu_acc").id]
        self.gyr_adr = self.m.sensor_adr[self.m.sensor("imu_gyro").id]
        self.acts = [self.m.actuator("arm_servo").id, self.m.actuator("roll_servo").id]
        self.up = self.m.body("upper").id
        self.pushes = list(pushes)
        self.floor = self.m.geom("floor").id

    def reset(self, drop_in=9.0, lean_deg=(0.0, 0.0)):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        root_q = m.jnt_qposadr[m.joint("root").id]
        d.qpos[root_q + 2] += drop_in * INCH_TO_M
        q = np.zeros(4)
        rot = np.radians([-lean_deg[1], lean_deg[0], 0.0])  # as sim/drop_test.py: toward +x is about +y
        mujoco.mju_axisAngle2Quat(q, rot / (np.linalg.norm(rot) or 1.0), np.linalg.norm(rot))
        d.qpos[root_q + 3:root_q + 7] = q
        mujoco.mj_forward(m, d)
        self.servo.reset()
        self.string.reset()
        self.hop = hopctl.Hopper(self.C, imu_rate_hz=self.imu_hz, v_des=self.v_des)
        # rest calibration reading: gravity in the sensor frame plus what the calibration left
        R0 = d.site_xmat[m.site("imu").id].reshape(3, 3)
        self.rest_reading = list(R0.T @ np.array([0.0, 0.0, 1.0]) + self.acc_resid)
        self.hop.rest(self.rest_reading, [0.0, 0.0, 0.0])
        self.hop.release(0.0, drop_in * INCH_TO_M)
        self.sum_a, self.sum_g, self.n = np.zeros(3), np.zeros(3), 0
        self.next_sample = 1.0 / self.imu_hz
        self.cmd = [0.0, 0.0, 0.0]
        self.fell = None
        self.log = []
        self.compute = []

    def step(self):
        m, d = self.m, self.d
        f = np.zeros(3)
        for t0, ax, J in self.pushes:
            if t0 <= d.time < t0 + 0.01:
                f[ax] += J / 0.01
        d.xfrc_applied[self.up, :3] = f
        d.ctrl[self.acts[0]], d.ctrl[self.acts[1]] = self.cmd[0], self.cmd[1]
        self.servo(d)
        self.string.cmd = self.cmd[2]
        self.string(d, m.opt.timestep)
        mujoco.mj_step(m, d)
        self.sum_a += d.sensordata[self.acc_adr:self.acc_adr + 3]
        self.sum_g += d.sensordata[self.gyr_adr:self.gyr_adr + 3]
        self.n += 1
        if d.time + 1e-12 >= self.next_sample:
            self.next_sample += 1.0 / self.imu_hz
            acc = self.sum_a / self.n / G + self.acc_resid + self.noise_a * self.rng.standard_normal(3)
            gyr = self.sum_g / self.n + self.gyro_bias + self.noise_g * self.rng.standard_normal(3)
            self.sum_a[:], self.sum_g[:], self.n = 0, 0, 0
            t0 = wall.perf_counter()
            self.cmd = self.hop.step(float(d.time), list(acc), list(gyr))
            self.compute.append(wall.perf_counter() - t0)
        if self.fell is None and d.xmat[self.up, 8] < math.cos(math.radians(45)):
            self.fell = d.time

    def run(self, duration, report=None):
        m, d = self.m, self.d
        next_rep = 1.0
        x0 = d.subtree_com[1][:2].copy()
        while d.time < duration and (self.fell is None or d.time < self.fell + 0.3):
            self.step()
            if report is not None and d.time >= next_rep:
                next_rep += 1.0
                x = d.subtree_com[1][:2].copy()
                ap = [a[1] / INCH_TO_M for a in self.hop.pump.apexes if a[0] > d.time - 1.0]
                a = np.degrees(np.hypot(d.qpos[m.joint("arm").qposadr[0]], d.qpos[m.joint("roll").qposadr[0]]))
                Rt = d.xmat[self.up].reshape(3, 3)
                lean = np.degrees(np.arccos(min(Rt[2, 2], 1.0)))
                Re = np.array(self.hop.est.R)
                err = np.degrees(np.arccos(min((Re[:, 2] @ Rt[:, 2]), 1.0)))
                report(f"t {d.time:5.1f}  speed {x[0] - x0[0]:+.2f} / {x[1] - x0[1]:+.2f} m/s  hop {np.mean(ap) if ap else 0:4.1f} in  "
                       f"lean {lean:4.1f}  arm {a:4.1f} deg  (estimate: arm err {np.degrees(np.hypot(*(np.array(self.hop.est.joints) - [d.qpos[m.joint('arm').qposadr[0]], d.qpos[m.joint('roll').qposadr[0]]]))):.2f} deg, tilt err {err:.2f} deg)")
                x0 = x
        return self.fell


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v", type=float, default=0.0, help="speed asked along X, m/s")
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--drop", type=float, default=9.0, help="drop height, in")
    ap.add_argument("--lean", type=float, nargs=2, default=(2.0, 0.0))
    ap.add_argument("--imu-hz", type=float, default=1000.0)
    ap.add_argument("--ctrl-hz", type=float, default=None, help="controller rate (default rate_hz in the constants)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--view", action="store_true")
    a = ap.parse_args(argv)
    rig = Rig(imu_hz=a.imu_hz, ctrl_hz=a.ctrl_hz, v_des=(a.v, 0.0), seed=a.seed)
    rig.reset(a.drop, a.lean)
    if a.view:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(rig.m, rig.d) as v:
            while v.is_running() and rig.d.time < a.duration:
                for _ in range(int(1 / 60 / rig.m.opt.timestep)):
                    rig.step()
                v.cam.lookat[:2] = rig.d.subtree_com[1][:2]
                v.sync()
        return
    fell = rig.run(a.duration, report=print)
    c = np.array(rig.compute) * 1e6
    print(f"fell {fell}; hopctl.step on this PC (CPython): mean {c.mean():.0f} us, 99% {np.percentile(c, 99):.0f} us, max {c.max():.0f} us")


if __name__ == "__main__":
    main()
