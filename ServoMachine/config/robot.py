"""Authoritative configuration for the two-bow pogo hopper.

``robot.json`` holds one set of dimensions in workbench units (inches and
pounds).  This module converts them to SI once and derives the bow geometry.

Body frame
----------
Origin: the middle of the bows' top attachments, on the bottom of the upper mass.
Axes: +X forward (the bows bulge toward -X and +X), +Y left (across the
bows), +Z up.  The foot center sits at ``(0, 0, -bow_span)`` when the bows are
unloaded.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import asin
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from config.solidworks_mass_properties import (
    INCH_TO_M,
    POUND_TO_KG,
    parse_solidworks_mass_properties,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(__file__).with_name("robot.json")
SOLIDWORKS_DIRECTORY = PROJECT_ROOT / "cad" / "solidworks"
MESH_DIRECTORY = PROJECT_ROOT / "model" / "meshes"


@dataclass(frozen=True)
class UpperMass:
    mass_kg: float
    size_m: tuple[float, float, float]
    com_m: tuple[float, float, float]
    inertia6: tuple[float, float, float, float, float, float]  # ixx iyy izz ixy ixz iyz at COM
    mesh_file: Optional[str]
    mesh_scale: float
    source: str


@dataclass(frozen=True)
class BowConfig:
    count: int
    bulge_m: float
    top_spread_m: float
    strips_per_bow: int
    width_m: float  # total width of the strips side by side in one bow
    thickness_m: float
    elastic_modulus_pa: float
    density_kg_m3: float
    segments: int
    loss_time_constant_s: float

    @property
    def bending_stiffness(self) -> float:
        """EI of one bow (all its strips side by side) in N*m^2."""
        return self.elastic_modulus_pa * self.width_m * self.thickness_m**3 / 12.0


@dataclass(frozen=True)
class ArmConfig:
    """Arm with a point mass at its tip, hanging from a gimbal on the upper mass (bottom or top face)."""

    length_m: float
    tip_mass_kg: float
    rod_mass_kg: float
    gimbal_mass_kg: float
    range_rad: float
    servo_wn_hz: float  # natural frequency with the robot in the air
    servo_zeta: float  # damping ratio with the robot in the air
    max_torque_nm: float
    mount: str = "bottom"  # gimbal on the "bottom" or "top" face of the upper mass
    servo_model: str = "pd"  # "pd": PD tuned to servo_wn_hz / servo_zeta; "hobby": stiff hobby servo (below)
    servo_stall_nm: float = 2.94
    servo_s_per_60deg: float = 0.13
    servo_full_torque_error_deg: float = 4.0  # error at which a hobby servo pushes its full stall torque
    servo_flight_zeta: float = 0.7  # damping ratio with the robot in the air
    servo_armature_kg_m2: float = 0.0  # motor rotor inertia through the gears, per gimbal joint
    servo_frame_s: float = 0.0  # commands are sampled at this period (PWM frame); 0 = every step
    servo_delay_s: float = 0.0  # and act this much later
    spring_hz: float = 6.0  # "series": torsion spring between servo horn and arm, arm-in-the-air frequency
    spring_zeta: float = 0.4  # "series": damping ratio of the spring's damper (acts between horn and arm)

    @property
    def hobby(self) -> bool:
        return self.servo_model == "hobby"

    @property
    def series(self) -> bool:
        """A stiff hobby servo driving the arm through a torsion spring (series elastic)."""
        return self.servo_model == "series"

    @property
    def mass_kg(self) -> float:
        return self.tip_mass_kg + self.rod_mass_kg + self.gimbal_mass_kg

    @property
    def pivot_inertia(self) -> float:
        """Arm inertia about its hinge, kg*m^2."""
        return self.tip_mass_kg * self.length_m**2 + self.rod_mass_kg * self.length_m**2 / 3.0


@dataclass(frozen=True)
class StringConfig:
    """Outrigger struts, the hop string and its winding servo."""

    strut_root_m: float
    strut_length_m: float
    strut_angle_rad: float
    strut_mass_kg: float  # each, with its pulley
    horn_radius_m: float
    servo_s_per_60deg: float
    stall_torque_nm: float
    max_horn_rad: float
    layout: str = "struts"           # "inplane" (outriggers in the bow plane, as on FlipMachine) or "struts"
    inplane_root_x_m: float = 0.0381  # in-plane outrigger root: the bow top end (x = +-1.5 in)
    inplane_tip_x_m: float = 0.09906  # in-plane outrigger tip (pulley), x = +-3.9 in
    inplane_tip_z_m: float = -0.1778  # z = -7.0 in

    def strut_root(self, side: int) -> np.ndarray:
        """Outrigger root in the body frame."""
        if self.layout == "inplane":
            return np.array([side * self.inplane_root_x_m, 0.0, 0.0])
        return np.array([0.0, side * self.strut_root_m, 0.0])

    def strut_tip(self, side: int) -> np.ndarray:
        """Outrigger tip (pulley) in the body frame. Struts: side +1 = +Y; in-plane: side +1 = +X."""
        if self.layout == "inplane":
            return np.array([side * self.inplane_tip_x_m, 0.0, self.inplane_tip_z_m])
        out = self.strut_root_m + self.strut_length_m * np.sin(self.strut_angle_rad)
        return np.array([0.0, side * out, -self.strut_length_m * np.cos(self.strut_angle_rad)])

    def outrigger_length_m(self) -> float:
        return float(np.linalg.norm(self.strut_tip(1) - self.strut_root(1)))


@dataclass(frozen=True)
class FootConfig:
    radius_m: float
    mass_kg: float
    friction: float
    torsion_m: float = 0.0  # twist friction: resisting torque per newton of foot force (0 = point foot)


@dataclass(frozen=True)
class GroundContact:
    stiffness: float
    damping: float
    max_deformation_m: float

    @property
    def solref(self) -> str:
        return f"-{self.stiffness:.12g} -{self.damping:.12g}"

    @property
    def solimp(self) -> str:
        return f"0 0.99 {self.max_deformation_m:.12g} 0.5 2"


@dataclass(frozen=True)
class BowGeometry:
    """Circular-arc bow from the attachment point down to the foot center."""

    span_m: float          # height of the attachment above the foot center
    bulge_m: float         # sagitta of the arc, square to its chord
    top_spread_m: float    # distance between the two bows' top attachments (x)
    chord_m: float         # straight-line distance attachment -> foot center
    radius_m: float
    half_angle_rad: float
    arc_length_m: float
    segment_length_m: float

    def nodes(self, side: int, segments: int) -> np.ndarray:
        """Return ``segments + 1`` arc points (x, z) from top to bottom.

        ``side = -1`` bulges toward -X, ``side = +1`` toward +X.  The bow starts
        at its top attachment (x = side * top_spread / 2, z = 0) and ends at the
        foot center (0, -span); the arc bulges outward, square to that chord.
        """
        phi = np.linspace(self.half_angle_rad, -self.half_angle_rad, segments + 1)
        center = self.radius_m - self.bulge_m
        out = self.radius_m * np.cos(phi) - center  # outward from the chord
        along = 0.5 * self.chord_m - self.radius_m * np.sin(phi)  # down the chord from the top
        top = np.array([side * 0.5 * self.top_spread_m, 0.0])
        down = (np.array([0.0, -self.span_m]) - top) / self.chord_m
        outward = side * np.array([-down[1], down[0]])
        return top + along[:, None] * down + out[:, None] * outward


@dataclass(frozen=True)
class HopperConfig:
    pogo_height_m: float
    upper: UpperMass
    arm: ArmConfig
    bows: BowConfig
    string: StringConfig
    foot: FootConfig
    contact: GroundContact
    geometry: BowGeometry

    @property
    def bow_mass_kg(self) -> float:
        b = self.bows
        return b.count * b.density_kg_m3 * b.width_m * b.thickness_m * self.geometry.arc_length_m

    def total_mass_kg(self, string: bool = True) -> float:
        struts = 2.0 * self.string.strut_mass_kg if string else 0.0
        return self.upper.mass_kg + self.arm.mass_kg + self.bow_mass_kg + self.foot.mass_kg + struts

    @property
    def standing_height_of_attachment_m(self) -> float:
        """Attachment-point height above ground with the foot just touching."""
        return self.foot.radius_m + self.geometry.span_m

    def string_rest_length(self) -> float:
        """String length (m) with the leg unloaded: strut tip -> foot center -> other strut tip."""
        tip = self.string.strut_tip(1)
        return 2.0 * float(np.sqrt(tip[0] ** 2 + tip[1] ** 2 + (self.geometry.span_m + tip[2]) ** 2))

    def summary(self, string: bool = True) -> str:
        g, a, s = self.geometry, self.arm, self.string
        lines = [
            "Two-bow pogo hopper",
            f"  Pogo height (unloaded):  {self.pogo_height_m / INCH_TO_M:.2f} in",
            f"  Upper mass:              {self.upper.mass_kg / POUND_TO_KG:.3f} lb ({self.upper.source})",
            (f"  Arm:                     {a.length_m / INCH_TO_M:.1f} in on a 2-axis gimbal ({a.mount} of the upper mass), "
             f"{a.tip_mass_kg / POUND_TO_KG:.2f} lb tip, "
             + (f"stiff hobby servos (full {a.servo_stall_nm:.2f} N*m at {a.servo_full_torque_error_deg:g} deg of error)"
                if a.hobby else f"servos {a.servo_wn_hz:g} Hz / zeta {a.servo_zeta:g} in the air, {a.max_torque_nm:g} N*m max")),
            f"  Bow span / bulge:        {g.span_m / INCH_TO_M:.2f} in / {g.bulge_m / INCH_TO_M:.2f} in",
            f"  Bow top spread:          {g.top_spread_m / INCH_TO_M:.2f} in",
            f"  Bow arc length:          {g.arc_length_m / INCH_TO_M:.2f} in each",
            f"  Strips per bow:          {self.bows.strips_per_bow} x {self.bows.width_m / self.bows.strips_per_bow / INCH_TO_M:.3f} in wide x {self.bows.thickness_m / INCH_TO_M:.3f} in thick",
            f"  Bow mass (all strips):   {self.bow_mass_kg / POUND_TO_KG:.3f} lb",
        ]
        if string:
            rig = (f"in-plane outriggers to ({s.inplane_tip_x_m / INCH_TO_M:g}, {s.inplane_tip_z_m / INCH_TO_M:g}) in"
                   if s.layout == "inplane" else
                   f"struts {s.strut_length_m / INCH_TO_M:g} in at {np.degrees(s.strut_angle_rad):g} deg")
            lines.append(f"  Hop string:              {rig}, {s.horn_radius_m * 100:g} cm horn, "
                         f"{s.servo_s_per_60deg:g} s/60 deg winding servo, wind up to {np.degrees(s.max_horn_rad):g} deg")
        else:
            lines.append("  Hop string:              none")
        lines.append(f"  Total mass:              {self.total_mass_kg(string) / POUND_TO_KG:.3f} lb")
        return "\n".join(lines)


def _box_inertia(mass: float, size: tuple[float, float, float]) -> tuple[float, ...]:
    sx, sy, sz = size
    return (
        mass * (sy**2 + sz**2) / 12.0,
        mass * (sx**2 + sz**2) / 12.0,
        mass * (sx**2 + sy**2) / 12.0,
        0.0,
        0.0,
        0.0,
    )


def _upper_mass(raw: Mapping[str, Any]) -> UpperMass:
    size = tuple(float(v) * INCH_TO_M for v in raw["size_in"])
    mesh = raw.get("mesh")
    mesh_scale = float(raw.get("mesh_scale", 0.001))
    report = raw.get("solidworks_report")
    if report:
        props = parse_solidworks_mass_properties(SOLIDWORKS_DIRECTORY / report)
        return UpperMass(
            mass_kg=props.mass_kg,
            size_m=size,
            com_m=props.com_m,
            inertia6=props.inertia6,
            mesh_file=mesh,
            mesh_scale=mesh_scale,
            source=f"SolidWorks report {report}",
        )
    mass = float(raw["mass_lb"]) * POUND_TO_KG
    com = raw.get("com_in")  # default: the box center
    return UpperMass(
        mass_kg=mass,
        size_m=size,
        com_m=tuple(float(v) * INCH_TO_M for v in com) if com else (0.0, 0.0, size[2] / 2.0),
        inertia6=_box_inertia(mass, size),
        mesh_file=mesh,
        mesh_scale=mesh_scale,
        source="placeholder box",
    )


def bow_geometry(span: float, bulge: float, segments: int, top_spread: float = 0.0) -> BowGeometry:
    chord = float(np.hypot(span, 0.5 * top_spread))
    if bulge <= 0.0 or bulge >= chord / 2.0:
        raise ValueError("Bow bulge must be positive and less than half the span.")
    radius = (chord**2 / 4.0 + bulge**2) / (2.0 * bulge)
    half_angle = asin(chord / (2.0 * radius))
    arc = 2.0 * radius * half_angle
    return BowGeometry(
        span_m=span,
        bulge_m=bulge,
        top_spread_m=top_spread,
        chord_m=chord,
        radius_m=radius,
        half_angle_rad=half_angle,
        arc_length_m=arc,
        segment_length_m=arc / segments,
    )


def load_config(path: str | Path = CONFIG_PATH, overrides: Optional[Mapping[str, Any]] = None) -> HopperConfig:
    """Load ``robot.json``.  ``overrides`` replaces top-level sections key by key,
    e.g. ``{"bows": {"strip_thickness_in": 0.05}}``."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    for section, values in (overrides or {}).items():
        if isinstance(values, Mapping):
            raw[section] = {**raw[section], **values}
        else:
            raw[section] = values

    upper = _upper_mass(raw["upper_mass"])
    ra = raw["arm"]
    arm = ArmConfig(
        length_m=float(ra["length_in"]) * INCH_TO_M,
        tip_mass_kg=float(ra["tip_mass_lb"]) * POUND_TO_KG,
        rod_mass_kg=float(ra.get("rod_mass_lb", 0.0)) * POUND_TO_KG,
        gimbal_mass_kg=float(ra.get("gimbal_mass_lb", 0.0)) * POUND_TO_KG,
        range_rad=np.radians(float(ra.get("range_deg", 100.0))),
        servo_wn_hz=float(ra.get("servo_wn_hz", 3.0)),
        servo_zeta=float(ra.get("servo_zeta", 0.4)),
        max_torque_nm=float(ra.get("max_torque_nm", 2.0)),
        mount=str(ra.get("mount", "bottom")),
        servo_model=str(ra.get("servo_model", "pd")),
        servo_stall_nm=float(ra.get("servo_stall_nm", 2.94)),
        servo_s_per_60deg=float(ra.get("servo_s_per_60deg", 0.13)),
        servo_full_torque_error_deg=float(ra.get("servo_full_torque_error_deg", 4.0)),
        servo_flight_zeta=float(ra.get("servo_flight_zeta", 0.7)),
        servo_armature_kg_m2=float(ra.get("servo_armature_kg_m2", 0.0)),
        spring_hz=float(ra.get("spring_hz", 6.0)),
        spring_zeta=float(ra.get("spring_zeta", 0.4)),
        servo_frame_s=float(ra.get("servo_frame_s", 0.0)),
        servo_delay_s=float(ra.get("servo_delay_s", 0.0)),
    )
    rb = raw["bows"]
    bows = BowConfig(
        count=int(rb["count"]),
        bulge_m=float(rb["bulge_in"]) * INCH_TO_M,
        top_spread_m=float(rb.get("top_spread_in", 0.0)) * INCH_TO_M,
        strips_per_bow=int(rb.get("strips_per_bow", 1)),
        width_m=int(rb.get("strips_per_bow", 1)) * float(rb["strip_width_in"]) * INCH_TO_M,
        thickness_m=float(rb["strip_thickness_in"]) * INCH_TO_M,
        elastic_modulus_pa=float(rb["elastic_modulus_gpa"]) * 1e9,
        density_kg_m3=float(rb["density_kg_m3"]),
        segments=int(rb["segments"]),
        loss_time_constant_s=float(rb["loss_time_constant_s"]),
    )
    if bows.count != 2:
        raise ValueError("The model supports exactly two bows (one each side).")
    rs = raw["string"]
    string = StringConfig(
        strut_root_m=float(rs["strut_root_in"]) * INCH_TO_M,
        strut_length_m=float(rs["strut_length_in"]) * INCH_TO_M,
        strut_angle_rad=np.radians(float(rs["strut_angle_deg"])),
        strut_mass_kg=float(rs["strut_mass_lb"]) * POUND_TO_KG,
        horn_radius_m=float(rs["horn_radius_cm"]) / 100.0,
        servo_s_per_60deg=float(rs["servo_s_per_60deg"]),
        stall_torque_nm=float(rs["stall_torque_nm"]),
        max_horn_rad=np.radians(float(rs["max_horn_deg"])),
        layout=str(__import__("os").environ.get("STRING_LAYOUT") or rs.get("layout", "struts")),  # env STRING_LAYOUT overrides
        inplane_root_x_m=float(rs.get("inplane_root_x_in", 1.5)) * INCH_TO_M,
        inplane_tip_x_m=float(rs.get("inplane_tip_in", [3.9, -7.0])[0]) * INCH_TO_M,
        inplane_tip_z_m=float(rs.get("inplane_tip_in", [3.9, -7.0])[1]) * INCH_TO_M,
    )
    rf = raw["foot"]
    foot = FootConfig(
        radius_m=float(rf["radius_in"]) * INCH_TO_M,
        mass_kg=float(rf["mass_lb"]) * POUND_TO_KG,
        friction=float(rf["friction"]),
        torsion_m=float(rf.get("torsion_friction_m", 0.0)),
    )
    rc = raw["ground_contact"]
    contact = GroundContact(
        stiffness=float(rc["stiffness"]),
        damping=float(rc["damping"]),
        max_deformation_m=float(rc["max_deformation_in"]) * INCH_TO_M,
    )
    pogo_height = float(raw["pogo_height_in"]) * INCH_TO_M
    span = pogo_height - upper.size_m[2] - foot.radius_m
    if span <= 0.0:
        raise ValueError("pogo_height_in is too small for the upper mass and foot sizes.")
    geometry = bow_geometry(span, bows.bulge_m, bows.segments, bows.top_spread_m)
    return HopperConfig(
        pogo_height_m=pogo_height,
        upper=upper,
        arm=arm,
        bows=bows,
        string=string,
        foot=foot,
        contact=contact,
        geometry=geometry,
    )
