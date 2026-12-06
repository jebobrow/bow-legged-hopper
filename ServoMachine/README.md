# ServoMachine: the servo-driven two-bow hopper

The stand-alone sim of the robot being built: the hopper that balances with
one balance arm on two hobby servos and does not flip.  (The flipping version is
`../FlipMachine`; the two folders share no code.)

**The robot (design B4, 3 x 3 in block):**

* **Body:** 1 lb upper mass (3 x 3 x 2 in box), 20.5 in tall overall, 1.65 lb all up.
* **Leg:** two bowed carbon springs, 2 strips of 0.040 x 3/8 in each (2026-11-05; was 5 x 0.166 in), 18 in span, 4 in bulge, top ends 3 in apart,
  meeting at a 0.5 in rubber foot.  Same thickness, total width 0.75 in instead of
  0.83 in: the hop spring is 90% as stiff and the bows 10% lighter, and the leg is
  about 4.6x stiffer sideways if the strips are not glued together (sideways
  stiffness goes as width cubed).  The sim bows bend only in their own plane
  (x-z); across it the sim leg is rigid, so the sideways gain does not show here.
* **Balance arm:** 8 in with a 0.5 lb tip, hanging from a 2-axis gimbal on the
  block's bottom face.  Two stiff hobby servos (Hiwonder HPS-3527SG model).
* **Hop string, in-plane outriggers (new default, 2026-11-04):** the same
  outriggers as FlipMachine, so the robot can later be converted to flip.  Two
  curved outriggers in the bow plane run from the bow top ends (x = +-1.5 in)
  to pulleys at x = +-3.9 in, 7 in below the block; one string runs pulley ->
  foot eyelet -> pulley and both ends wind on a 2 cm servo horn (wound in
  flight, unwound in stance, wind capped at 80 deg).  The old straight struts
  across the bows (8.2 in at 30 deg) are `"layout": "struts"` in `robot.json`
  (or set `STRING_LAYOUT=struts`).
* **Controller:** CM-placement controller with a fitted stance map
  (`control/cm_placement.py`), string pump with hop-height control
  (`control/string_pump.py`), and a real-sensor estimator that uses only the
  IMU and the servo commands (`control/robot_estimator.py`, the default).

## Run (conda `mujoco_env`, from this folder)

```powershell
conda activate mujoco_env
cd ServoMachine
python -m scripts.perturb                                 # hop in place from 9 in; press X / Y in the window to push it
python -m scripts.drop_test                               # drop test (or double-click RUN_DROP_TEST.bat)
python -m scripts.drop_test --drop-height 6 --lean 3 -2   # drop height (in), lean toward +X / +Y (deg)
python -m scripts.drop_test --lean 2 0 --target-speed 6 -4   # hop toward +X and -Y (in/s)
python -m scripts.drop_test --speed 1 --duration 12       # real time, longer run
python -m scripts.perturb --push-x 0.15 --push-y -0.1     # bigger pushes (N*s)
python -m scripts.perturb --sensing exact                 # controller reads the sim's true values
python -m scripts.run_fast                                # running at 0.7 m/s
python -m scripts.check_drops                             # 12 standard drops, how many stay up (~1 min)
python -m pytest tests                                    # 23 checks (~2 min)
```

Viewer keys (click the window first): Up/Down drop height, Right/Left and I/K
lean, R restart, Space pause, ] [ . , target speed, 0 stop; X / Y push in
`perturb`.  Plots and logs go to `viz/`.

## Results (sim, 2026-11-05, 0.2 ms step)

"Real sensors" = IMU + servo commands only.  Each column has its own stance map,
leg table and stance leg model.

| Test | Now: 2 x 3/8 in, in-plane, exact | Now, real sensors | Old 5 x 0.166 in, struts, exact | Old, real sensors |
|---|---|---|---|---|
| 12 standard drops | 12/12 | 12/12 | 12/12 | 12/12 |
| 20 hard drops (3-12 in, 8 deg lean) | 19/20 | 18/20 | 20/20 | 18/20 |
| 16 random push sequences | 13/16 | 14/16 | 15/16 | 14/16 |
| Travel 10-14 in/s, 6 directions x 4 | 24/24 | 24/24 | 24/24 | 24/24 |
| Hop height in place | 8.1 in | 7.8 in | 8.5 in | 8.1 in |

With real sensors the new build does as well as the old one; with exact sensing
it loses one hard drop and two push sequences, and hops are 0.3-0.4 in lower
(the softer spring and the in-plane string store a little less).  All push falls
are fore-aft, in the bow plane.  The first try with the 3/8 in strips fell a lot
with real sensors (std 9/12, hard 8/20, push 7/16): the estimator's stance leg
model (foot position against the accelerometer reading) was still the one fitted
for the old leg.  Refitting it (`scripts/fit_leg_model.py`) and the stance map
fixed that.  A 2.4 cm horn (as on FlipMachine) gave 9.7 in hops but less
robustness with the old strips.

**Real sensors.**  The accelerometer's horizontal bias must be calibrated at
rest to about 1 mg (read it level, turn the robot 180 deg, read again,
average); a bias left in looks exactly like tilt.  After any change to the leg,
string or masses, redo all four, in this order:

```powershell
python -m scripts.calibrate_leg            # flight leg shape vs horn angle   -> config/leg_table.json
python -m scripts.fit_leg_model --write    # stance leg shape vs accelerometer -> config/leg_table.json "stance_fit"
python -m scripts.fit_stance_map --write   # stance map                        -> config/cm_placement_params.json
python -m pico.export_const                # Pico constants                    -> pico/hopper_const.py
```

**Stiff hobby servo.**  The gimbal servos are modeled as a real hobby servo:
full 2.94 N*m stall at 4 deg of error, damping ratio 0.7, rotor inertia
3e-3 kg*m^2, 5 ms PWM frame + 2 ms delay, 460 deg/s no-load torque-speed line
(`control/servo.py`).  A hobby servo's gains are fixed, so on the robot just
send the commands; no gain switching.  After a change to the servo, the leg,
the arm or the block, refit the stance map: `python -m scripts.fit_stance_map --write`.

The full model, equations of motion and controller are in `doc/ServoMachine_model.pdf`.
How to choose, make and clamp the bow springs (strain, width, strips, taper, clamps, bench test): `doc/bows/BowDesign.pdf`.

## Pico 2 W controller (`pico/`)

The controller rewritten for MicroPython (only the `math` module), with the hardware glue for the Pico 2 W,
a timing test and a sim that runs the exact Pico code on the MuJoCo robot.  Steps, wiring and the
robustness results are in `pico/README.md`.  Quick check: `python -m pico.sim_pico --imu-hz 500 --ctrl-hz 250`.

## Design sweep without simulation (`design/design_calc.py`)

`python -m design.design_calc` prints rigid-body numbers (tail effectiveness,
CM shift per radian of arm, foot reach before the arm hits a bow or the string,
yaw per arm loop, stance time, ...) for sweeps of bow span and bulge, arm length
and mass, and block mass and size, plus design B4; `--check` compares the
formulas with the MuJoCo model (within 1%).

## Changing numbers

All workbench numbers are in `config/robot.json`, in inches and pounds
(`config/robot.py` converts them to SI).  Drop settings are in `config/sim_params.json`.

- **Stiffer or softer leg:** `strips_per_bow`, `strip_thickness_in` (stiffness goes as
  thickness cubed), `elastic_modulus_gpa` or `bulge_in`.
- **Outriggers and winding servo:** the `string` section (`layout` "inplane" or "struts").
- **Arm servos:** `servo_model` ("hobby" stiff servo, "pd" old soft one, "series"
  servo + spring), `servo_stall_nm`, `servo_s_per_60deg`,
  `servo_full_torque_error_deg`, `servo_frame_s`, `servo_delay_s`,
  `servo_armature_kg_m2` (hobby); `servo_wn_hz`, `servo_zeta` (pd).  After a
  change to the hobby servo, the leg, the arm or the block, run
  `python -m scripts.fit_stance_map --write`.
- **Finer bow curve:** raise `segments` and lower `timestep_s` in step.

Run `python -m scripts.check_drops` after changing the leg, the arm or the string.

## SolidWorks later

Put a Mass Properties report in `cad/solidworks/` and an STL in `model/meshes/`,
then name them in `robot.json` (`upper_mass.solidworks_report`, `mesh`).  See
`cad/solidworks/README.txt`.

## Layout

```text
config/     robot.json, robot.py, cm_placement_params.json, string_pump.json, sim_params.json, solidworks_mass_properties.py
model/      builder.py (MJCF generator)
control/    cm_placement.py (CM placement), robot_estimator.py + imu_estimator.py (real sensors only), measure.py (lean, arm deflection, foot contact, tail effectiveness), servo.py (hobby servo, motor curve, series spring, stance hold), string_pump.py
sim/        drop_test.py (stepping and logging)
scripts/    drop_test.py, check_drops.py, perturb.py, run_fast.py, fit_stance_map.py, calibrate_leg.py, fit_leg_model.py
tests/      test_model.py
design/     design_calc.py (design numbers from formulas, no simulation)
pico/       MicroPython controller for the Pico 2 W
doc/        ServoMachine_model.tex / .pdf (model, equations, controller, results)
cad/        solidworks/ mass reports (none yet)
viz/        saved plots and logs
```
