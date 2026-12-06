"""Generate the MuJoCo XML for the 3D two-bow pogo hopper.

The robot
---------
The upper mass has a free joint: it can move and tip in any direction and
spin about the vertical.  Its body origin is the middle of the bows' top
attachments.  With the free joint at its start pose, the foot just touches
the ground and the bows are unloaded.

Arm: hangs straight down from a 2-axis gimbal at the bottom center of the upper
mass (``arm.mount`` "bottom", 2026-10-29, so the arm swings clear of the
block; "top" is the earlier mount).  The outer hinge "roll" is about the body x axis and swings the tip
toward +-y (across the bows); the inner hinge "arm" is about the body y axis
and swings the tip in the bows' plane (positive toward -x).  Both are hobby
servos (PD on the joint angle, ``arm.servo_wn_hz`` and ``arm.servo_zeta`` in
the air).

Bows: each bow is a chain of short rigid segments joined by hinges about the
body y axis.  Every hinge carries a torsional spring ``k = EI / segment_length``
whose rest angle is the as-built curvature, so the unloaded chain is a
circular arc.  The bows bend only in their own plane (x-z); across it the leg
is rigid.  The left bow ends rigidly in the foot.  The right bow's last segment
is pinned to the foot at both of its ends (two point constraints), which
closes the loop and clamps it.

Hop string (``string=True``): two outrigger struts run from the bottom edge
of the upper mass (y = +-strut_root) down and out across the bows to a pulley
at each tip; struts and string make a diamond around the lens of the bows.
One continuous string runs from one strut tip down through an eyelet at the
foot and up to the other tip (from the tips it runs back up the struts to the
winding servo; that part does not move the leg and is not modeled).  The
string is a frictionless tendon that can only pull: it goes slack when the
leg is shorter than the string.  The winding servo (control/string_pump.py)
sets its length.

The foot sphere touches the ground while hopping; the upper mass, the bow
strips and the arm tip touch it too once the robot falls over.  Ground
contact uses the same direct stiffness/damping form as WheelRobot's tires.
"""

from __future__ import annotations

from html import escape
from math import atan2, cos, sin
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

from config.robot import MESH_DIRECTORY, HopperConfig, load_config

STRING_SOLREF = "0.001 1"  # stiff braided line (Dyneema)
ROLL_ARMATURE = 2e-5  # rotor inertia of the roll servo, kg*m^2


def _n(value: float) -> str:
    return f"{float(value):.12g}"


def _v(values) -> str:
    return " ".join(_n(value) for value in values)


def _quat_y(angle: float) -> str:
    """Quaternion (w x y z) for a rotation of ``angle`` about +Y."""
    return _v((cos(angle / 2.0), 0.0, sin(angle / 2.0), 0.0))


def segment_angles(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (angle about Y, chord length) for each segment.

    A body rotated by ``beta`` about +Y maps its local +X to
    ``(cos beta, 0, -sin beta)``; each segment lies along its local +X.
    """
    delta = np.diff(nodes, axis=0)
    lengths = np.hypot(delta[:, 0], delta[:, 1])
    angles = np.array([atan2(-dz, dx) for dx, dz in delta])
    return angles, lengths


def _bow_chain_xml(cfg: HopperConfig, *, name: str, side: int, with_foot: bool, indent: str) -> str:
    bows = cfg.bows
    nodes = cfg.geometry.nodes(side, bows.segments)
    angles, lengths = segment_angles(nodes)
    seg_len = float(np.mean(lengths))

    hinge_stiffness = bows.bending_stiffness / seg_len
    hinge_damping = bows.loss_time_constant_s * hinge_stiffness
    seg_mass = bows.density_kg_m3 * bows.width_m * bows.thickness_m * seg_len
    w, t = bows.width_m, bows.thickness_m
    inertia = (
        seg_mass * (w**2 + t**2) / 12.0,        # about the strip's long axis
        seg_mass * (seg_len**2 + t**2) / 12.0,  # in-plane bending axis (Y)
        seg_mass * (seg_len**2 + w**2) / 12.0,
    )
    visual_half_thickness = max(t / 2.0, 0.002)  # drawn at least 4 mm thick

    xml = ""
    closing = ""
    for i in range(bows.segments):
        pad = indent + "  " * i
        if i == 0:
            pos = (nodes[0][0], 0.0, nodes[0][1])
            rel = angles[0]
        else:
            pos = (lengths[i - 1], 0.0, 0.0)
            rel = angles[i] - angles[i - 1]
        xml += f'{pad}<body name="{name}_{i}" pos="{_v(pos)}" quat="{_quat_y(rel)}">\n'
        xml += (
            f'{pad}  <joint name="{name}_j{i}" type="hinge" axis="0 1 0" '
            f'stiffness="{_n(hinge_stiffness)}" damping="{_n(hinge_damping)}" springref="0"/>\n'
        )
        xml += (
            f'{pad}  <inertial pos="{_n(lengths[i] / 2.0)} 0 0" mass="{_n(seg_mass)}" '
            f'diaginertia="{_v(inertia)}"/>\n'
        )
        half = (lengths[i] / 2.0, w / 2.0, visual_half_thickness)
        xml += (
            f'{pad}  <geom name="{name}_g{i}" type="box" pos="{_n(lengths[i] / 2.0)} 0 0" '
            f'size="{_v(half)}" mass="0" material="bow_mat" contype="0" conaffinity="2" '
            f'friction="{_n(cfg.foot.friction)} 0.005 0.001" solref="0.004 1"/>\n'
        )
        closing = f"{pad}</body>\n" + closing

    if with_foot:
        pad = indent + "  " * bows.segments
        foot = cfg.foot
        torsion = foot.torsion_m if foot.torsion_m > 0 else 0.005
        xml += (
            f'{pad}<body name="foot" pos="{_n(lengths[-1])} 0 0" quat="{_quat_y(-angles[-1])}">\n'
            f'{pad}  <inertial pos="0 0 0" mass="{_n(foot.mass_kg)}" '
            f'diaginertia="{_v([0.4 * foot.mass_kg * foot.radius_m**2] * 3)}"/>\n'
            f'{pad}  <geom name="foot_contact" type="sphere" size="{_n(foot.radius_m)}" mass="0" '
            f'condim="{4 if foot.torsion_m > 0 else 3}" '
            f'material="foot_mat" friction="{_n(foot.friction)} {_n(torsion)} 0.001" '
            f'solref="{cfg.contact.solref}" solimp="{cfg.contact.solimp}" '
            f'contype="1" conaffinity="1"/>\n'
            f'{pad}  <site name="foot_site" type="sphere" size="{_n(foot.radius_m * 1.05)}" rgba="0 0 0 0"/>\n'
            f'{pad}  <site name="foot_eye" pos="0 0 0" size="0.003"/>\n'
            f"{pad}</body>\n"
        )
    return xml + closing


def _upper_visual_xml(cfg: HopperConfig, indent: str) -> tuple[str, str]:
    """Return (asset xml, geom xml) for the upper mass."""
    upper = cfg.upper
    half = tuple(s / 2.0 for s in upper.size_m)
    box_center = (0.0, 0.0, half[2])
    contact = (
        f'{indent}<geom name="upper_contact" type="box" size="{_v(half)}" pos="{_v(box_center)}" '
        f'mass="0" rgba="0 0 0 0" solref="0.004 1" contype="1" conaffinity="1"/>\n'
    )
    mesh_path = MESH_DIRECTORY / upper.mesh_file if upper.mesh_file else None
    if mesh_path is not None and mesh_path.is_file():
        asset = (
            f'    <mesh name="upper_mesh" file="{escape(mesh_path.as_posix())}" '
            f'scale="{_v([upper.mesh_scale] * 3)}"/>\n'
        )
        visual = (
            f'{indent}<geom name="upper_visual" type="mesh" mesh="upper_mesh" mass="0" '
            f'material="upper_mat" contype="0" conaffinity="0"/>\n'
        )
        return asset, visual + contact
    visual = (
        f'{indent}<geom name="upper_visual" type="box" size="{_v(half)}" pos="{_v(box_center)}" '
        f'mass="0" material="upper_mat" contype="0" conaffinity="0"/>\n'
    )
    return "", visual + contact


def _gimbal_xml(cfg: HopperConfig, indent: str) -> str:
    """Gimbal (roll hinge about body x) carrying the arm (hinge about body y), hanging down."""
    arm = cfg.arm
    length = arm.length_m
    mass = arm.tip_mass_kg + arm.rod_mass_kg
    com = (arm.tip_mass_kg * length + arm.rod_mass_kg * length / 2.0) / mass  # below the pivot
    i_com = max(arm.pivot_inertia - mass * com**2, 1e-7)
    tip_radius = (3.0 * arm.tip_mass_kg / (4.0 * np.pi * 7850.0)) ** (1.0 / 3.0)  # steel ball
    limit = arm.range_rad
    g_i = max(arm.gimbal_mass_kg, 1e-4) * 0.01**2 / 6.0  # a 1 cm bracket
    import json as _j
    from config.robot import CONFIG_PATH as _CP
    import os as _os
    TW = float(_os.environ.get("TWIN_IN") or _j.loads(_CP.read_text()).get("arm", {}).get("twin_offset_in", 0.0)) * 0.0254  # parallelogram twin masses (env TWIN_IN overrides)
    tip_r2 = (3.0 * arm.tip_mass_kg / 2 / (4.0 * np.pi * 7850.0)) ** (1.0 / 3.0)
    if arm.mount not in ("bottom", "top"):
        raise ValueError(f"arm.mount must be 'bottom' or 'top', not {arm.mount!r}")
    pivot_z = 0.0 if arm.mount == "bottom" else cfg.upper.size_m[2]  # body origin is the bottom face
    p, q = indent + "  ", indent + "    "
    TIPS = (f'{q}<geom name="arm_tip" type="sphere" pos="0 0 {_n(-length)}" size="{_n(tip_radius)}" '
        f'mass="0" material="tip_mat" contype="0" conaffinity="2" solref="0.004 1"/>\n' if not TW else
        f'{q}<geom name="arm_tip" type="sphere" pos="0 {_n(TW)} {_n(-length)}" size="{_n(tip_r2)}" mass="0" material="tip_mat" contype="0" conaffinity="2" solref="0.004 1"/>\n'
        f'{q}<geom name="arm_tip2" type="sphere" pos="0 {_n(-TW)} {_n(-length)}" size="{_n(tip_r2)}" mass="0" material="tip_mat" contype="0" conaffinity="2" solref="0.004 1"/>\n'
        f'{q}<geom name="arm_bar" type="capsule" fromto="0 {_n(-TW)} 0 0 {_n(TW)} 0" size="0.003" mass="0" material="arm_mat" contype="0" conaffinity="0"/>\n'
        f'{q}<geom name="arm_rod2" type="capsule" fromto="0 {_n(-TW)} 0 0 {_n(-TW)} {_n(-length)}" size="0.004" mass="0" material="arm_mat" contype="0" conaffinity="0"/>\n')
    return (
        f'{indent}<body name="gimbal" pos="0 0 {_n(pivot_z)}">\n'
        f'{p}<joint name="roll" type="hinge" axis="1 0 0" range="{_n(-limit)} {_n(limit)}" '
        f'armature="{_n(arm.servo_armature_kg_m2 if arm.hobby else ROLL_ARMATURE)}" damping="0"/>\n'
        f'{p}<inertial pos="0 0 0" mass="{_n(max(arm.gimbal_mass_kg, 1e-4))}" diaginertia="{_v([g_i] * 3)}"/>\n'
        f'{p}<body name="arm" pos="0 0 0">\n'
        f'{q}<joint name="arm" type="hinge" axis="0 1 0" range="{_n(-limit)} {_n(limit)}" '
        f'armature="{_n(arm.servo_armature_kg_m2 if arm.hobby else 0.0)}" damping="0"/>\n'
        f'{q}<inertial pos="0 0 {_n(-com)}" mass="{_n(mass)}" diaginertia="{_n(i_com + mass * TW**2)} {_n(i_com)} {_n(1e-6 + mass * TW**2)}"/>\n'
        f'{q}<geom name="arm_rod" type="capsule" fromto="0 {_n(TW)} 0 0 {_n(TW)} {_n(-length)}" size="0.004" '
        f'mass="0" material="arm_mat" contype="0" conaffinity="0"/>\n'
        f'{TIPS}'
        f"{p}</body>\n"
        f"{indent}</body>\n"
    )


def _struts_xml(cfg: HopperConfig, indent: str) -> str:
    """The two outrigger struts (fixed to the upper mass) with a pulley site at each tip."""
    s = cfg.string
    xml = ""
    for side, name in ((1, "left"), (-1, "right")):
        root = np.array([0.0, side * s.strut_root_m, 0.0])
        import os as _o
        if _o.environ.get("STRING_INPLANE"): root = np.array([side * 1.5 * 0.0254, 0.0, 0.0])  # design E: outrigger in the bow plane from the bow top end
        tip = s.strut_tip(side)
        mid = 0.5 * (root + tip)
        import os
        mass = 1e-6 if os.environ.get("STRING_DIRECT") else max(s.strut_mass_kg, 1e-6)  # option C: no struts, just an anchor
        i_rod = mass * s.strut_length_m**2 / 12.0
        xml += (
            f'{indent}<body name="strut_{name}" pos="0 0 0">\n'
            f'{indent}  <inertial pos="{_v(mid)}" mass="{_n(mass)}" diaginertia="{_v([i_rod, i_rod, 0.01 * i_rod])}"/>\n'
            f'{indent}  <geom name="strut_{name}" type="capsule" fromto="{_v(root)} {_v(tip)}" size="0.0025" '
            f'mass="0" rgba="0.15 0.15 0.15 1" contype="0" conaffinity="0"/>\n'
            f'{indent}  <site name="strut_{name}" pos="{_v(tip)}" size="0.004" rgba="0.9 0.9 0.2 1"/>\n'
            f"{indent}</body>\n"
        )
    return xml


def full_mass_matrix(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    M = np.zeros((model.nv, model.nv))
    try:
        mujoco.mj_fullM(model, M, data.qM)  # MuJoCo up to 3.3
    except (TypeError, AttributeError):
        mujoco.mj_fullM(model, data, M)  # newer MuJoCo
    return M


def arm_flight_inertia(model: mujoco.MjModel) -> float:
    """Inertia the arm servo drives with the robot in the air, kg*m^2.

    The arm swings against a body that is free to turn and shift, so the servo
    sees less than the arm's inertia about its hinge:  I_eff = M_aa - M_ar M_rr^-1 M_ra,
    over the arm and the body's free joint (the bows are taken as rigid).
    """
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    M = full_mass_matrix(model, data)
    root = int(model.joint("root").dofadr[0])
    body = list(range(root, root + 6))
    a = int(model.joint("arm").dofadr[0])
    M_rr = M[np.ix_(body, body)]
    M_ra = M[body, a]
    return float(M[a, a] - M_ra @ np.linalg.solve(M_rr, M_ra))


def build_xml(
    cfg: Optional[HopperConfig] = None,
    dt: float = 0.0001,
    *,
    string: bool = True,
    servo_gains: Optional[tuple[float, float]] = None,
) -> str:
    """Return the MJCF string.  ``string=False`` leaves off the struts and the string."""
    cfg = cfg or load_config()
    if servo_gains is None:
        # kp and kv give servo_wn_hz and servo_zeta on the inertia the arm sees
        # in the air, so build once to measure it.  Both servos get these gains.
        # A "hobby" servo: kp from its stall torque and the error that brings it on, kv for servo_flight_zeta.
        trial = mujoco.MjModel.from_xml_string(build_xml(cfg, dt, string=string, servo_gains=(1.0, 0.0)))
        i_eff = arm_flight_inertia(trial)
        if cfg.arm.hobby:
            kp = cfg.arm.servo_stall_nm / np.radians(cfg.arm.servo_full_torque_error_deg)
            servo_gains = (kp, 2.0 * cfg.arm.servo_flight_zeta * np.sqrt(kp * i_eff))
        elif cfg.arm.series:  # the spring and its damper (control/servo.py SeriesServo moves the horn)
            wn = 2.0 * np.pi * cfg.arm.spring_hz
            servo_gains = (i_eff * wn**2, 2.0 * cfg.arm.spring_zeta * wn * i_eff)
        else:
            wn = 2.0 * np.pi * cfg.arm.servo_wn_hz
            servo_gains = (i_eff * wn**2, 2.0 * cfg.arm.servo_zeta * wn * i_eff)
    kp, kv = servo_gains
    upper = cfg.upper
    ixx, iyy, izz, ixy, ixz, iyz = upper.inertia6
    attach_z = cfg.standing_height_of_attachment_m
    weld_body = f"bow_right_{cfg.bows.segments - 1}"
    _, right_lengths = segment_angles(cfg.geometry.nodes(+1, cfg.bows.segments))
    last_len = float(right_lengths[-1])
    eq_solref = f"{_n(2.5 * dt)} 1"  # as stiff as the time step allows

    mesh_asset, upper_geoms = _upper_visual_xml(cfg, "      ")
    gimbal = _gimbal_xml(cfg, "      ")
    struts = _struts_xml(cfg, "      ") if string else ""
    left = _bow_chain_xml(cfg, name="bow_left", side=-1, with_foot=True, indent="      ")
    right = _bow_chain_xml(cfg, name="bow_right", side=+1, with_foot=False, indent="      ")
    limit = cfg.arm.range_rad
    max_torque = cfg.arm.max_torque_nm
    if cfg.arm.series:  # the actuator is the spring: its torque is not the servo's limit (the horn's motor is)
        limit, max_torque = 3.0, 50.0
    servo = (f'kp="{_n(kp)}" kv="{_n(kv)}" ctrlrange="{_n(-limit)} {_n(limit)}" '
             f'forcerange="{_n(-max_torque)} {_n(max_torque)}"')
    tendon = ""
    if string:
        tendon = (f'  <tendon>\n'
                  f'    <spatial name="string" limited="true" range="0 {_n(cfg.string_rest_length())}" '
                  f'solreflimit="{STRING_SOLREF}" width="0.002" rgba="1 0.45 0 1">\n'
                  f'      <site site="strut_left"/>\n      <site site="foot_eye"/>\n      <site site="strut_right"/>\n'
                  f'    </spatial>\n  </tendon>\n\n')
    camera_z = 0.5 * (attach_z + upper.size_m[2])
    return f"""<mujoco model="TwoBowPogo3D">

  <compiler angle="radian" inertiafromgeom="false" autolimits="true"/>

  <option timestep="{_n(dt)}" gravity="0 0 -9.81" integrator="implicitfast"/>

  <default>
    <geom condim="3" friction="0.8 {_n(cfg.foot.torsion_m if cfg.foot.torsion_m > 0 else 0.005)} 0.001" solref="0.005 1" solimp="0.95 0.99 0.001"/>
  </default>

  <visual>
    <headlight diffuse="0.35 0.35 0.35" ambient="0.12 0.12 0.12" specular="0.6 0.6 0.6"/>
    <map znear="0.01" zfar="50"/>
    <quality shadowsize="4096"/>
  </visual>

  <asset>
    <texture type="2d" name="grid" builtin="checker" width="512" height="512"
             rgb1="0.55 0.55 0.55" rgb2="0.32 0.32 0.32"/>
    <material name="ground_mat" texture="grid" texrepeat="8 8" texuniform="true" reflectance="0"/>
    <material name="upper_mat" rgba="0.62 0.65 0.68 1" specular="1.0" shininess="0.7"/>
    <material name="bow_mat" rgba="0.85 0.55 0.15 1" specular="0.4"/>
    <material name="foot_mat" rgba="0.12 0.12 0.12 1" specular="0.25"/>
    <material name="arm_mat" rgba="0.25 0.45 0.85 1" specular="0.4"/>
    <material name="tip_mat" rgba="0.85 0.2 0.2 1" specular="0.6"/>
{mesh_asset}  </asset>

  <worldbody>
    <light type="directional" dir="-0.3 0.3 -1" diffuse="0.85 0.85 0.85" castshadow="true"/>
    <light type="directional" dir="0.3 -0.3 -1" diffuse="0.45 0.45 0.45" castshadow="false"/>
    <geom name="floor" type="plane" size="5 5 0.01" material="ground_mat" contype="3" conaffinity="1"/>
    <camera name="follow" mode="trackcom" pos="0.9 -1.2 0.6" xyaxes="0.8 0.6 0 -0.25 0.33 0.91" fovy="40"/>
    <camera name="side" pos="0 -1.4 {_n(camera_z + 0.25)}" xyaxes="1 0 0 0 0.2 1" fovy="40"/>

    <body name="upper" pos="0 0 {_n(attach_z)}">
      <freejoint name="root"/>
      <inertial pos="{_v(upper.com_m)}" mass="{_n(upper.mass_kg)}"
                fullinertia="{_v((ixx, iyy, izz, ixy, ixz, iyz))}"/>
{upper_geoms}      <site name="imu" pos="0 0 {_n(upper.size_m[2] / 2.0)}" size="0.005"/>
{struts}{gimbal}{left}{right}    </body>
  </worldbody>

  <equality>
    <connect name="right_bow_end_to_foot" body1="{weld_body}" body2="foot" anchor="{_n(last_len)} 0 0" solref="{eq_solref}"/>
    <connect name="right_bow_clamp_to_foot" body1="{weld_body}" body2="foot" anchor="0 0 0" solref="{eq_solref}"/>
  </equality>

  <contact>
    <exclude body1="upper" body2="foot"/>
  </contact>

{tendon}  <actuator>
    <position name="arm_servo" joint="arm" {servo}/>
    <position name="roll_servo" joint="roll" {servo}/>
  </actuator>

  <sensor>
    <touch name="foot_touch" site="foot_site"/>
    <accelerometer name="imu_acc" site="imu"/>
    <gyro name="imu_gyro" site="imu"/>
    <framepos name="foot_pos" objtype="body" objname="foot"/>
    <framepos name="upper_pos" objtype="body" objname="upper"/>
    <jointpos name="arm_pos" joint="arm"/>
    <jointpos name="roll_pos" joint="roll"/>
    <actuatorfrc name="arm_torque" actuator="arm_servo"/>
    <actuatorfrc name="roll_torque" actuator="roll_servo"/>
  </sensor>

</mujoco>
"""


def write_xml(path: str | Path, cfg: Optional[HopperConfig] = None, dt: float = 0.0001, *, string: bool = True) -> Path:
    path = Path(path)
    path.write_text(build_xml(cfg, dt, string=string), encoding="utf-8")
    return path
