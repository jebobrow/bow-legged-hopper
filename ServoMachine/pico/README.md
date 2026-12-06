# HopBot controller for the Raspberry Pi Pico 2 W (MicroPython)

The same controller the sim uses (CM-placement with the stance map, string pump, real-sensor
estimator), rewritten with only the `math` module so it runs under MicroPython.  The sim drives this
exact file (`sim_pico.py`), so what the sim shows is what the Pico code does.

**Not run on hardware yet.**  `main.py` (pins, IMU axes, pulse widths) has to be checked on the bench.

## Files

| File | Runs on | What it is |
|---|---|---|
| `hopctl.py` | Pico + PC | The controller: estimator, servo model, CM controller, string pump. `math` only. |
| `hopper_const.py` | Pico + PC | Every robot number, written by `export_const.py`. Do not edit by hand. |
| `main.py` | Pico | Hardware glue: MPU-6050 on I2C, three servo PWMs, modes calibrate / servo / hop. |
| `bench.py` | Pico | Times one controller step at several rates. Run this first. |
| `export_const.py` | PC | Writes `hopper_const.py` from robot.json and the config files. |
| `sim_pico.py` | PC | Runs `hopctl.py` on the MuJoCo robot, seeing only IMU readings. |

## What the controller needs from the hardware

- **One IMU, read at 500 Hz or faster** (accelerometer up to 16 g, gyro up to 2000 deg/s).
  At 250 Hz the running fails in the sim.  The controller itself runs at 250 Hz (every second reading).
- **Three servo commands, about 200 pulses per second** (digital servos).
- Nothing else: no foot switch, no encoders.  Touchdown and liftoff come from the accelerometer
  (2 g / 0.5 g); the arm angles come from a model of the servos fed with the commands.
- A dead (low-bounce) rubber foot, and a leg with low internal loss (see Robustness).

## Steps

1. **On the PC**, from the ServoMachine folder: `python -m pico.export_const` (only after a config change;
   the copy here is current).
2. Check it in the sim: `python -m pico.sim_pico --imu-hz 500 --ctrl-hz 250` (hop in place) and
   `python -m pico.sim_pico --imu-hz 500 --ctrl-hz 250 --v 0.5 --duration 20` (run).  Add `--view` to watch.
3. **Copy to the Pico** (Thonny, or `mpremote cp hopctl.py hopper_const.py bench.py main.py :`).
   If the import runs out of memory, precompile: `mpy-cross hopctl.py` and copy `hopctl.mpy` instead.
4. **Timing**: run `bench.py` on the Pico.  For IMU 500 Hz the step must be well under 2 ms
   (2 ms minus ~0.4 ms for the I2C read).  Send me the printout.  If it is too slow, there are known ways
   to speed it up (`@micropython.native`, fewer servo model substeps, the two-point fit every other sample).
5. **Pins and directions** (`main.py`, top of file): IMU axes to body axes (`IMU_AXES`), servo pins,
   zero pulse, microseconds per degree and sign.  Body axes: +X along the bows, +Z up.
   Positive arm command swings the arm tip toward -X; positive roll toward +Y; positive horn winds the string.
6. **Servo check**: write `servo` into `mode.txt` on the Pico, run.  Each servo sweeps slowly; check
   the directions match step 5.
7. **Calibrate**: `calibrate` in `mode.txt`.  Robot upright on a level table, then turned 180 deg about
   vertical when told.  Saves `calib.json` (accelerometer bias).  The controller needs the level known to
   about 0.1 deg; this two-reading method removes the table's tilt.
8. **Hop, on a tether**: `hop` in `mode.txt`.  Hang the robot still for 2 s (gyro bias), let go.  It
   starts on free fall and stops (servos limp) past 45 deg of tilt or after `RUN_S`.  It prints the hop
   heights and how many steps ran late.

## Before trusting the numbers: measure the servos

The controller's servo model and the stance map are fitted to the guessed HPS-3527SG numbers in
robot.json.  The robustness sweep shows the servo stiffness and damping matter most.  Once the servos are
here, measure on the bench (hang a weight for the hold stiffness, film a 20 deg step for speed and
overshoot), put the numbers in robot.json, then refit and re-export:

    python -m scripts.fit_stance_map --write
    python -m pico.export_const

## Robustness (sim, Pico code, IMU 500 Hz / controller 250 Hz)

The controller keeps the nominal model; the simulated robot gets one error at a time (23 errors).
Cases: hop in place from 3 drops, run (3 starts), 2 push sequences, uneven ground +-1.5 in.

| Case | Holds up |
|---|---|
| Hop in place | 62 / 69 |
| Run 0.6 m/s | 43 / 69 |
| Run 0.4 m/s | 52 / 69 |
| Pushes | 31 / 46 |
| Uneven ground | 43 / 46 |

With the nominal robot every case holds.  What hurts most, in order:

- **Servo different from the model** (softer, less damped, longer frame, more delay): the stance map is
  fitted to one servo.  Measure the servos and refit (above).  This is the biggest single item.
- **String servo slower than 0.13 s/60 deg**: falls in most cases.  Use a fast string servo.
- **Bouncy foot** (ground damping 100): falls.  Use a dead rubber foot.
- **Leg 10% softer, upper mass 10% heavier**: lower hops and more falls.  Weigh the real parts, put them
  in robot.json and refit.
- **Lossy leg** (5x the internal loss): hops drop to about 5 in but it stays up.
- **Running**: start at 0.3-0.4 m/s.  0.6 m/s works on the nominal robot but has little margin.

A gentler stance correction (`stance_c_gain` 0.5 instead of 0.8) helped the full-sim controller on a
hard set but was worse here (run 32 vs 43), so it stays 0.8.

## Limits

- Rates: IMU 1000/controller 500 Hz and 500/250 Hz hold; 250 Hz IMU fails running.
- float32: the Pico's single-precision floats were tested (every number rounded to float32, and the clock
  started at 1000 s): still hops and runs.
- Memory: fits in a 300 KB heap under MicroPython 1.22 (unix port).
- Speed: about 65-90 us per step under unix MicroPython on a PC.  The Pico is much slower; `bench.py` tells.
- Heading comes from the gyro only and drifts slowly; `V_DES` is in the frame of the starting heading.
