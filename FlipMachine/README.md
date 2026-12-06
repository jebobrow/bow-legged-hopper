# FlipMachine

FlipMachine is a stand-alone copy of the HopBot hopper sim for the **flipping** version, called design E:

- **Leg:** the bow leg, with outriggers and hop strings in the bow plane.
- **Flip masses:** two 0.25 lb masses, 2 in to each side, on one pitch shaft that turns continuously.
- **Pitch drive:** MN4004 on 2S with a 10:1 belt.

It does a back flip from in-place hopping, lands on its foot and keeps hopping.

This folder does not depend on `../ServoMachine`, which stays the non-flipping, servo-driven robot.

**Physics and control write-up:** `doc/FlipMachine.pdf` (source `doc/FlipMachine.tex`).

## Run (conda `mujoco_env`, from this folder)

```
python -m scripts.flip_demo                    # compute a flip from hopping, then replay it in the viewer at 1/4 speed
python -m scripts.flip_demo --speed 1          # real time
python -m scripts.flip_demo --torque 0.88      # try a motor 12% weaker than the MN4004 curve
python -m scripts.perturb                      # normal hopping with push keys (X / Y)
python -m pytest tests                         # smoke tests (about a minute)
```

Videos of the flip at real speed and at 1/4 speed, and of hopping with shoves, are linked from the top-level README.

## Settings

All FlipMachine-specific settings are in `config/flip_defaults.py`:

- string layout
- pitch drive torque-speed curve (`MOTOR_CURVE`)
- landing-catch limits

Each one is an environment variable. Set it before running to override it.

Robot dimensions are in `config/robot.json`.

## Flip controller (`flip/`, run scripts from inside `flip/`)

| File | What it does |
|---|---|
| `seq.py` | The flip program (3 hops) and the hand-over to the balance controller. `FLIP_C` holds the program numbers. |
| `seqctl.py` | Linear decision maps D0, D1, D2 and the policy that uses them. |
| `use_fit.py` | Switches the installed fit: `python use_fit.py exact_motor` (default) or `python use_fit.py adaptive` (handles a motor that is off spec better). |
| `refit_all.sh` | Refits maps and landing catch for a new motor curve or robot change, about 1.5 h. `MOTOR_VAR=0.15 bash refit_all.sh` trains the adaptive version. Save the result with `python use_fit.py --save NAME`. |
| `evalM.py` | Test: 11 starts x 9 motors (±12% torque / speed). |
| `hopstarts.py` | Test: flip from hopping at 9-11 in hop heights. |
| `sensC.py` | Test: start errors and starts from hopping. |
| `search3.py` | Searches for a new flip program (differential evolution). |
| `seqfit*.py`, `catchfit.py`, `catchmap2.py` | Data and fitting steps used by `refit_all.sh`. |

The landing-catch model lives in `config/cm_placement_params.json` (`catch_poly`). The balance controller is `control/cm_placement.py`.

## Results (sim, ideal sensing)

| Test | Exact-motor fit | Adaptive fit |
|---|---|---|
| 11 starts, exact motor | 10/11 | 7/11 |
| 11 starts x 9 motors | 26/99 | 52/99 |

The flip itself lands within a few degrees every time. The landing catch is the weak point.

For hardware:

1. Bench-measure the pitch drive's curve.
2. Put it in `MOTOR_CURVE`.
3. Run `refit_all.sh`.
