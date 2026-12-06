#!/usr/bin/env python3
"""Run a fixed set of 12 drops and report how many stay up and how high they hop.

Run:
    python -m scripts.check_drops               # CM placement, with the hop string (about a minute on 4 cores)
    python -m scripts.check_drops --no-string
    python -m scripts.check_drops --duration 10

Drops from 6 and 9 in, each with six leans (deg toward +X, +Y):
(2, 0), (0, 2), (3, 3), (-4, 2), (0, -6), (5, -5).  Use it after any change
to the robot or the gains.
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import numpy as np

from config.robot import INCH_TO_M, load_config
from control.cm_placement import CMPlacement
from control.string_pump import StringPump, WithString
from model.builder import build_xml
from sim.drop_test import DropTest

DROPS_IN = (6.0, 9.0)
LEANS_DEG = ((2, 0), (0, 2), (3, 3), (-4, 2), (0, -6), (5, -5))
SETTLE_S = 4.0  # hop heights are averaged after this


def run_case(job):
    drop, lean, duration, string = job
    cfg = load_config()
    model = mujoco.MjModel.from_xml_string(build_xml(cfg, string=string))
    balance = CMPlacement(model, cfg)
    pump = StringPump(model, cfg) if string else None
    test = DropTest(model, cfg, WithString(balance, pump))
    log = test.run(drop * INCH_TO_M, duration, lean).arrays()
    if pump is not None:
        apexes = np.array([a for t, a, _ in pump.apexes if t > SETTLE_S]) / INCH_TO_M
    else:  # highest foot clearance in each flight after SETTLE_S
        c, t = log["in_contact"], log["t"]
        apexes, start = [], None
        for i in range(1, len(t)):
            if c[i - 1] and not c[i]:
                start = i
            elif start is not None and c[i] and not c[i - 1]:
                if t[start] > SETTLE_S:
                    apexes.append(log["clearance"][start:i].max() / INCH_TO_M)
                start = None
        apexes = np.array(apexes)
    lean_late = np.degrees(np.abs(log["lean"][log["t"] > SETTLE_S]).max()) if test.fall_time is None else np.nan
    return drop, lean, test.fall_time, apexes, lean_late


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-string", action="store_true")
    parser.add_argument("--duration", type=float, default=8.0)
    args = parser.parse_args(argv)
    jobs = [(d, lean, args.duration, not args.no_string) for d in DROPS_IN for lean in LEANS_DEG]
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        results = pool.map(run_case, jobs)
    print(f" drop(in)  lean X/Y (deg)  result              hops after {SETTLE_S:g} s (in)   largest lean after (deg)")
    for drop, lean, fall, apexes, lean_late in results:
        result = "stayed up" if fall is None else f"fell at {fall:.1f} s"
        hops = f"{apexes.mean():4.1f} +- {apexes.std():.1f}" if len(apexes) else "   -"
        print(f"  {drop:5.1f}    {lean[0]:+3d} / {lean[1]:+3d}      {result:18s}  {hops:16s}         {lean_late:5.1f}")
    up = sum(r[2] is None for r in results)
    print(f"Stayed up {up}/{len(results)} over {args.duration:g} s")


if __name__ == "__main__":
    main()
