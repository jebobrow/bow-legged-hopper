"""FlipMachine defaults (design E, masses +-2 in, MN4004 pitch drive).

The sim code reads a few settings from environment variables; this module gives each one its
FlipMachine value unless it is already set (so a run can still override it on the command line).
Imported first thing by config/robot.py, so every script sees the same robot.

  STRING_INPLANE  "3.9,-7.0"  outrigger tips in the bow plane (in): x out, z down from the block's bottom face
  PROG            "C"         flip program C (1200 deg/s-class drive, start from a level hop)
  S60             "0.05"      servo speed (s per 60 deg) used for the ROLL servo and the old linear motor line
  MOTOR_CURVE     MN4004      pitch drive torque-speed curve at the output: [[deg/s, N*m], ...]
                              (T-Motor MN4004 KV300, 2S, 10:1 belt, 8 A: 2.3 to 500, 1.8 at 750, 0.9 at 1000, 0 at 1260)
  CATCH_OVR       see below   landing-catch settings for the CM controller after the flip
"""
import os, json
MN4004 = [[0, 2.3], [500, 2.3], [750, 1.8], [1000, 0.9], [1260, 0]]
DEFAULTS = {
    "STRING_INPLANE": "3.9,-7.0",
    "PROG": "C",
    "S60": "0.05",
    "MOTOR_CURVE": json.dumps(MN4004),
    "CATCH_OVR": json.dumps({"catch_c_gain": 1.0, "catch_max": 75, "max_sweep": 40, "max_arm_td": 0.61}),
}
for k, v in DEFAULTS.items():
    os.environ.setdefault(k, v)
