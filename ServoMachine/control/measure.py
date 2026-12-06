"""What the controller measures on the robot: arm deflection, body lean, foot contact, and the tail effectiveness."""

from __future__ import annotations

import mujoco
import numpy as np

from model.builder import full_mass_matrix


def arm_deflection(roll: float, alpha: float) -> np.ndarray:
    """Arm deflection a = [alpha, -beta] in the body frame, from the roll angle beta and arm angle alpha."""
    return np.array([alpha, -roll])


def body_lean(data: mujoco.MjData, body_id: int) -> np.ndarray:
    """Which way the body top leans, [toward body +x, toward body +y] (rad)."""
    up = data.xmat[body_id].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])
    return np.arcsin(np.clip(-up[:2], -1.0, 1.0))


def tail_effectiveness(model: mujoco.MjModel) -> np.ndarray:
    """Body turn per unit arm swing in the air, [along the bows, across them].

    From the mass matrix at the upright pose with the bows rigid: an arm rate
    turns the free body at  -M_rr^-1 M_ra  times it.
    """
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    M = full_mass_matrix(model, data)
    r0 = int(model.joint("root").dofadr[0])
    r = list(range(r0, r0 + 6))
    eps = []
    # a_x = alpha (arm hinge) turns the body about +y; a_y = -beta (roll hinge) about +x.
    for joint, k, sign in (("arm", 4, -1.0), ("roll", 3, -1.0)):
        j = int(model.joint(joint).dofadr[0])
        d_omega = -np.linalg.solve(M[np.ix_(r, r)], M[r, j])
        eps.append(sign * d_omega[k])
    return np.array(eps)


def foot_geoms(model: mujoco.MjModel) -> np.ndarray:
    """Which geoms belong to the foot: a bool per geom."""
    return model.geom_bodyid == model.body("foot").id


def foot_contact(data: mujoco.MjData, geoms: np.ndarray) -> bool:
    """True if any foot geom (``foot_geoms``) touches something.  Vectorized: this runs every step."""
    n = data.ncon
    if n == 0:
        return False
    c = data.contact
    return bool(np.any((c.dist[:n] < 0) & (geoms[c.geom1[:n]] | geoms[c.geom2[:n]])))


# A landing can bounce: the foot taps the ground for 3-10 ms, leaves it for 1-3 ms, then lands for good
# (seen with a lightly damped contact).  Taken raw, each tap is a whole hop.  So a contact that comes back
# this soon after a liftoff resumes the stance instead of starting a new hop; a real foot switch needs the same.
CONTACT_DEBOUNCE_S = 0.01


class ContactDebounce:
    """Foot contact events with the landing bounce taken out.  ``update`` returns "touchdown", "liftoff",
    "resume" (the foot is back within ``min_off_s`` of a liftoff: undo that liftoff, the stance goes on) or
    None.  Clean contacts give the same touchdowns and liftoffs as the raw contact, at the same times."""

    def __init__(self, min_off_s: float = CONTACT_DEBOUNCE_S, stance: bool = False):
        self.min_off = min_off_s
        self.reset(stance)

    def reset(self, stance: bool = False) -> None:
        self.stance = stance
        self.liftoff_time = -np.inf

    def update(self, raw: bool, t: float) -> str | None:
        if raw == self.stance:
            return None
        self.stance = raw
        if not raw:
            self.liftoff_time = t
            return "liftoff"
        return "resume" if t - self.liftoff_time < self.min_off else "touchdown"
