"""Keep MuJoCo's own viewer shortcuts from firing on the keys our scripts use.

The MuJoCo viewer handles every key itself before (or as well as) our
key_callback: X turns textures off (the floor goes plain white), R turns floor
reflections off, Y toggles range-finder drawing, D hides static bodies, and so
on (mujoco.mjVISSTRING / mjRNDSTRING list them); digits 0-5 hide geom groups.
Every letter has such a shortcut, so instead of avoiding them, ``FlagPin``
remembers the viewer settings tied to our keys and puts them back each frame.
"""

from __future__ import annotations

from typing import Iterable

import mujoco


def _flags_for(keys: set[str], table) -> list[int]:
    return [i for i, (_name, _default, key) in enumerate(table) if key and key in keys]


class FlagPin:
    def __init__(self, viewer, keycodes: Iterable[int]):
        keys = {chr(k) for k in keycodes if 32 <= k < 127}
        self.viewer = viewer
        self.vis = _flags_for(keys, mujoco.mjVISSTRING)
        self.rnd = _flags_for(keys, mujoco.mjRNDSTRING)
        self.vis_values = [int(viewer.opt.flags[i]) for i in self.vis]
        self.rnd_values = [int(viewer.user_scn.flags[i]) for i in self.rnd]
        self.groups = [int(k) for k in keys if k in "012345"]
        self.group_values = [int(viewer.opt.geomgroup[i]) for i in self.groups]

    def restore(self) -> None:
        """Call once per frame, before viewer.sync()."""
        for i, v in zip(self.vis, self.vis_values):
            self.viewer.opt.flags[i] = v
        for i, v in zip(self.rnd, self.rnd_values):
            self.viewer.user_scn.flags[i] = v
        for i, v in zip(self.groups, self.group_values):
            self.viewer.opt.geomgroup[i] = v
