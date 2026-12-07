# Bow-Legged Hopper

A small one-legged hopping robot with no hip joint. A 1 lb body stands on a leg made of two bowed
carbon strips. A 0.5 lb mass on an 8 in balance arm points down from a gimbal under the body, and two hobby
servos swing it.
Swinging the arm in flight tilts the body, and the tilt at touchdown decides where the foot lands,
which is how the robot balances and steers. A third servo winds a string through the foot in
flight to load the bows, then lets it go on the ground to pump energy into each hop.

A variant (FlipMachine) replaces the arm with two masses on a shaft that turns all the way around,
which lets the robot do a back flip from hopping in place.

![Simulated back flip from hopping, half speed](media/hopper_flip.gif)

**Video:** [Back flip and hopping on YouTube](https://youtu.be/JGoSTKXedek) (42 s, with the flip at 1/4
speed and a slow-motion section showing how the string pumps each hop)  
**Paper:** [paper/hopper_paper.pdf](paper/hopper_paper.pdf), *A Bow-Leg Hopper: Models, Controllers and
Simulation, with a Back-Flipping Variant* (draft, December 2026)

## What the paper covers

- Related work: Raibert's hoppers, the CMU bow-leg hopper, Salto-1P, tails and inertial
  reorientation, and SLIP foot-placement control.
- The bow-leg model (each bow a curved beam, split into 16 hinged segments in MuJoCo) and the
  hobby-servo model.
- The flight dynamics in closed form: how much the arm tilts the body, where the foot lands
  relative to the centre of mass, and how arm loops turn the robot about its vertical axis.
- The controller: string pump with hop-height control, touchdown arm angle solved in closed form,
  a stance correction fitted in simulation, and an estimator that uses only an IMU and the servo
  commands. A MicroPython port for the Raspberry Pi Pico 2 W is included.
- The MuJoCo model and its contact settings, with a sensitivity study.
- The back-flipping variant: the flip budget, the flip program and how it catches the landing.
- Proposed hardware with prices (about $260 for the hopper, plus about $125 to $175 for the flip
  drive).

## Main results (simulation, controller using only an IMU and its own servo commands)

| Test | Result |
|---|---|
| 12 standard drops (6 and 9 in, leans up to 6°) | 12 of 12 stay up |
| 20 harder drops (3 to 12 in, larger leans) | 18 of 20 |
| 16 random push sequences | 14 of 16 |
| Travel, 24 runs in 6 directions | 24 of 24 |
| Hop height in place | 7.8 in |
| Back flip and catch, 11 starts with errors, exact motor (ideal sensing) | 10 of 11 |

None of this has been built yet.

## Collaborate

I would like to work with engineers who want to help design this machine, and the others on my
[faculty page](https://jebobrow.eng.uci.edu/#shop), as open-source robots. Collaborators would be full
co-authors on the papers and designs, and since the designs are open, anyone is free to build the
robots or sell kits. If you have a strong background in dynamics and control and this interests you,
email me at [jebobrow@uci.edu](mailto:jebobrow@uci.edu). You can be anywhere in the world.

## Repository layout

```
ServoMachine/   the hopper being built (design B4)
  model/          builds the MuJoCo model from config/robot.json
  control/        balance controller, string pump, servo model, estimators
  scripts/        drop tests, push tests, running, fitting the stance map
  pico/           MicroPython controller for the Raspberry Pi Pico 2 W
  doc/            full technical notes (every derivation and parameter) and the bow design note
  tests/          pytest checks
FlipMachine/    the back-flipping variant (design E), with its own notes in doc/
analysis/       the two runs and figures used in the paper's Results section
hardware/       parts list and costs (HopBot_BOM.xlsx)
paper/          the paper (LaTeX source, PDF and figures)
media/          GIF for this page
```

## Running the simulations

You need Python 3.10 or newer.

```
pip install -r requirements.txt

cd ServoMachine
python -m scripts.perturb          # hop in place; press X or Y in the window to push it
python -m scripts.drop_test        # drop test (see ServoMachine/README.md for options)
python -m scripts.check_drops      # the 12 standard drops, about a minute
python -m pytest tests

cd ../FlipMachine
python -m scripts.flip_demo        # compute a back flip from hopping, then replay it at 1/4 speed
```

To redraw the paper's two result figures:

```
python analysis/hop_runs.py place
python analysis/hop_runs.py travel
python analysis/hop_figs.py
```

## Building the paper

```
cd paper
latexmk -pdf hopper_paper.tex
```

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The paper, technical notes,
figures and media are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Citation

J. E. Bobrow and Claude (Anthropic), *A Bow-Leg Hopper: Models, Controllers and Simulation, with a Back-Flipping
Variant*, draft, University of California, Irvine, December 2026.
