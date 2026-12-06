"""HopBot on the Raspberry Pi Pico 2 W (MicroPython): IMU in, three servo pulses out, hopctl in between.

NOT RUN ON HARDWARE YET.  The control code (hopctl.py) is the one the sim checks (pico/sim_pico.py);
this file is the hardware glue: check every pin, axis and pulse setting below on the bench before the
robot hops, with the arm off and the robot on its tether.

Files on the Pico: main.py (this), hopctl.py, hopper_const.py (from export_const.py), calib.json (made by
the calibration below).  Precompile hopctl.py with mpy-cross to save RAM if the import runs out of memory.

Modes (set MODE below, or create a file mode.txt on the Pico holding one word):
    "calibrate"  rest calibration of the accelerometer: put the robot upright on a level table, wait for
                 the first reading, turn it 180 deg about vertical when told, wait for the second.  Saves
                 calib.json (the accelerometer's horizontal bias, free of the table's tilt).
    "servo"      servo check: sweeps each servo +-10 deg around its zero, slowly, one after the other.
    "hop"        the robot hangs still on the tether; the gyro bias and the tilt are read for 2 s; when it
                 is let go (free fall seen for 20 ms) the controller starts.  Stops (servos limp) if it
                 tips past 45 deg, or after RUN_S seconds.
"""

import gc
import json
import math
import struct
import time

from machine import I2C, PWM, Pin

import hopctl

MODE = "hop"
try:
    MODE = open("mode.txt").read().strip() or MODE
except OSError:
    pass

# ------------------------------------------------------------------ settings to check on the bench
IMU_HZ = 500  # IMU readings per second (the sim holds up at 500 Hz IMU / 250 Hz controller)
CTRL_HZ = 250  # controller rate (hopper_const rate_hz is overridden)
RUN_S = 60.0
DROP_HEIGHT_IN = 9.0  # foot clearance when let go (measure it)
HOP_HEIGHT_IN = 10.0
V_DES = (0.0, 0.0)  # m/s, world frame of the starting heading (+x along the bows)

I2C_ID, SDA, SCL = 0, 4, 5  # MPU-6050 (GY-521) on I2C0, GP4 / GP5
MPU = 0x68
# IMU axes to body axes (+X along the bows, forward; +Y left; +Z up): body[i] = sign * imu[axis]
IMU_AXES = ((0, 1.0), (1, 1.0), (2, 1.0))

SERVO_HZ = 200  # pulse rate; the sim assumes a digital servo taking a new command every 5 ms
# per servo: (GPIO pin, pulse at zero (us), us per degree, sign).  Zero = arm hanging straight down / horn
# at no wind.  Check the direction: + arm command swings the arm tip toward -X (body), + roll toward +Y,
# + horn winds the string.
SERVOS = {"arm": (16, 1500, 1000.0 / 90.0, 1.0),
          "roll": (17, 1500, 1000.0 / 90.0, 1.0),
          "horn": (18, 1000, 1000.0 / 90.0, 1.0)}
PULSE_MIN, PULSE_MAX = 500, 2500


# ------------------------------------------------------------------ hardware
class Imu:
    def __init__(self):
        self.i2c = I2C(I2C_ID, sda=Pin(SDA), scl=Pin(SCL), freq=400000)
        w = lambda reg, val: self.i2c.writeto_mem(MPU, reg, bytes([val]))
        w(0x6B, 0x01)  # wake, clock from the gyro PLL
        time.sleep_ms(100)
        w(0x1A, 0x02)  # DLPF ~94 Hz (accel) / 98 Hz (gyro): close to the sim's averaging at 500 Hz
        w(0x19, 0x01)  # sample rate 1 kHz / (1 + 1) = 500 Hz
        w(0x1B, 0x18)  # gyro +-2000 deg/s
        w(0x1C, 0x18)  # accel +-16 g
        self.buf = bytearray(14)
        self.acc_bias = [0.0, 0.0, 0.0]
        self.gyro_bias = [0.0, 0.0, 0.0]

    def read_raw(self):
        self.i2c.readfrom_mem_into(MPU, 0x3B, self.buf)
        ax, ay, az, _t, gx, gy, gz = struct.unpack(">hhhhhhh", self.buf)
        a = (ax / 2048.0, ay / 2048.0, az / 2048.0)  # g
        g = (gx / 16.4 * 0.017453293, gy / 16.4 * 0.017453293, gz / 16.4 * 0.017453293)  # rad/s
        acc = [IMU_AXES[i][1] * a[IMU_AXES[i][0]] for i in range(3)]
        gyr = [IMU_AXES[i][1] * g[IMU_AXES[i][0]] for i in range(3)]
        return acc, gyr

    def read(self):
        acc, gyr = self.read_raw()
        return ([acc[i] - self.acc_bias[i] for i in range(3)], [gyr[i] - self.gyro_bias[i] for i in range(3)])

    def average(self, seconds):
        n, sa, sg = 0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        t_end = time.ticks_add(time.ticks_ms(), int(seconds * 1000))
        while time.ticks_diff(t_end, time.ticks_ms()) > 0:
            a, g = self.read_raw()
            for i in range(3):
                sa[i] += a[i]
                sg[i] += g[i]
            n += 1
            time.sleep_us(1000000 // IMU_HZ)
        return [x / n for x in sa], [x / n for x in sg]


class Servos:
    def __init__(self):
        self.pwm = {}
        for name, (pin, _z, _k, _s) in SERVOS.items():
            p = PWM(Pin(pin))
            p.freq(SERVO_HZ)
            self.pwm[name] = p

    def write(self, name, rad):
        _pin, zero, us_per_deg, sign = SERVOS[name]
        us = zero + sign * math.degrees(rad) * us_per_deg
        us = PULSE_MIN if us < PULSE_MIN else (PULSE_MAX if us > PULSE_MAX else us)
        self.pwm[name].duty_ns(int(us * 1000))

    def limp(self):
        for p in self.pwm.values():
            p.duty_ns(0)  # no pulses: most digital servos stop driving


# ------------------------------------------------------------------ modes
def calibrate(imu):
    print("Calibration: robot upright on a level table, hands off.  Reading in 3 s ...")
    time.sleep(3)
    a1, g1 = imu.average(3.0)
    print("First reading", a1, " Now turn the robot 180 deg about vertical (same spot), hands off.  20 s ...")
    time.sleep(20)
    a2, g2 = imu.average(3.0)
    bias = [(a1[0] + a2[0]) / 2.0, (a1[1] + a2[1]) / 2.0, 0.0]  # the table's tilt flips sign and cancels
    json.dump({"acc_bias_g": bias}, open("calib.json", "w"))
    print("Saved calib.json, horizontal accelerometer bias (g):", bias)


def servo_check(servos):
    for name in ("arm", "roll", "horn"):
        print("servo", name)
        for k in range(200):
            servos.write(name, math.radians(10.0 * math.sin(2 * math.pi * k / 200.0)) if name != "horn" else math.radians(20.0 * k / 200.0))
            time.sleep_ms(20)
        servos.write(name, 0.0)
        time.sleep_ms(500)


def hop(imu, servos):
    try:
        imu.acc_bias = json.load(open("calib.json"))["acc_bias_g"]
    except OSError:
        print("No calib.json: run the calibration first (MODE 'calibrate').")
        return
    C = dict(hopctl.DEFAULT_CONST)
    C["rate_hz"] = float(CTRL_HZ)
    h = hopctl.Hopper(C, imu_rate_hz=IMU_HZ, v_des=V_DES, hop_height_m=HOP_HEIGHT_IN * 0.0254)
    for name in SERVOS:
        servos.write(name, 0.0)
    print("Hang the robot still on the tether.  Reading gyro bias and tilt for 2 s ...")
    time.sleep(1)
    a, g = imu.average(2.0)
    imu.gyro_bias = g
    h.rest([a[i] - imu.acc_bias[i] for i in range(3)], [0.0, 0.0, 0.0])
    print("Ready: let go.")
    period = 1000000 // IMU_HZ
    # wait for free fall: |a| under 0.3 g for 20 ms
    low_since = None
    while True:
        a, _g = imu.read()
        now = time.ticks_us()
        if a[0] * a[0] + a[1] * a[1] + a[2] * a[2] < 0.09:
            low_since = now if low_since is None else low_since
            if time.ticks_diff(now, low_since) > 20000:
                break
        else:
            low_since = None
        time.sleep_us(period)
    t0 = low_since
    h.release(0.0, DROP_HEIGHT_IN * 0.0254)
    gc.collect()
    next_t = time.ticks_add(time.ticks_us(), period)
    overruns, worst = 0, 0
    while True:
        while time.ticks_diff(next_t, time.ticks_us()) > 0:
            pass
        start = time.ticks_us()
        t = time.ticks_diff(start, t0) / 1e6
        acc, gyr = imu.read()
        arm, roll, horn = h.step(t, acc, gyr)
        servos.write("arm", arm)
        servos.write("roll", roll)
        servos.write("horn", horn)
        took = time.ticks_diff(time.ticks_us(), start)
        worst = took if took > worst else worst
        next_t = time.ticks_add(next_t, period)
        if time.ticks_diff(time.ticks_us(), next_t) > 0:  # late: skip ahead (the estimator assumes a steady rate)
            overruns += 1
            next_t = time.ticks_add(time.ticks_us(), period)
        if h.est.R[2][2] < 0.7071 or t > RUN_S:
            servos.limp()
            print("Stopped at %.2f s (%s)" % (t, "tipped over" if t <= RUN_S else "time"))
            break
    print("worst step %d us of %d; %d overruns" % (worst, period, overruns))
    for tt, apex, wind in h.pump.apexes[-20:]:
        print("hop at %6.2f s: %4.1f in, wind %4.1f deg" % (tt, apex / 0.0254, math.degrees(wind)))


imu = Imu()
servos = Servos()
if MODE == "calibrate":
    calibrate(imu)
elif MODE == "servo":
    servo_check(servos)
else:
    hop(imu, servos)
