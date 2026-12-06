"""Time hopctl on the Pico itself, before any hardware is wired: copy hopctl.py, hopper_const.py and this
file to the Pico 2 W and run it (Thonny: open bench.py, Run; or  mpremote run bench.py).

It feeds the controller made-up hops (free fall, then a 0.12 s stance at 4 g) at three IMU rates and prints
the time one step takes.  The step must fit in the IMU period with room to spare for reading the IMU
(~0.4 ms on I2C at 400 kHz) and writing the PWM: at 1000 Hz that is 1 ms in all, at 500 Hz 2 ms, at 250 Hz 4 ms.
"""

import gc
import math
import time

import hopctl


def fake_reading(t):
    """A hop every 0.5 s: 0.38 s of free fall (0 g), 0.12 s of stance (a half-sine up to 4 g)."""
    ph = t % 0.5
    if ph < 0.38:
        return [0.0, 0.0, 0.0]
    s = math.sin(math.pi * (ph - 0.38) / 0.12)
    return [0.02 * s, 0.0, 1.0 + 3.0 * s]


def bench(imu_hz, ctrl_hz, seconds=3.0):
    C = dict(hopctl.DEFAULT_CONST)
    C["rate_hz"] = ctrl_hz
    h = hopctl.Hopper(C, imu_rate_hz=imu_hz)
    h.rest([0.0, 0.0, 1.0], [0.0, 0.0, 0.0])
    h.release(0.0, 0.2286)
    n = int(seconds * imu_hz)
    worst = 0
    total = 0
    gc.collect()
    for i in range(n):
        t = (i + 1) / imu_hz
        acc = fake_reading(t)
        t0 = time.ticks_us()
        h.step(t, acc, [0.001, -0.002, 0.0005])
        dt = time.ticks_diff(time.ticks_us(), t0)
        total += dt
        if dt > worst:
            worst = dt
    print("IMU %4d Hz, controller %4d Hz: step mean %5d us, worst %6d us, budget %5d us" %
          (imu_hz, ctrl_hz, total // n, worst, 1000000 // imu_hz))


for imu_hz, ctrl_hz in ((1000, 500), (500, 250), (250, 250), (250, 125)):
    bench(imu_hz, ctrl_hz)
