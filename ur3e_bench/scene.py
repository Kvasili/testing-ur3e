"""
    @Description: Builds the MuJoCo scene for the UR3e pick-and-place experiment: the
                  lab's UR3e on its mounting plate on the optical breadboard table, a
                  generic parallel gripper, a cube to pick and a target pad. The table is
                  empty: the clutter seen in the scan is left out on purpose.

                  World frame = work frame centred on the robot: origin at the centre of
                  the base's mounting face (top of the mounting plate), z up, x pointing
                  into the table (perpendicular to the near edge), y to the robot's left.
                  The UR controller's Base frame is this frame turned by BASE_YAW about z.

                  Table and base layout measured on the Scaniverse scan of 2026-12-08
                  (images/): see NOTES.md for how each number was obtained. Every number that must match the real
                  lab is collected at the top of this file.
"""

from pathlib import Path

import mujoco
import numpy as np

from ur3e_bench import ur3e

ROOT = Path(__file__).resolve().parents[1]   # repo root
# --- Lab layout (scan 2026-12-08). [scan] = measured on the scan (~1 cm), ---------------
# --- [estimated] = inferred, [verify] = unknown until checked on the real robot ---------
TABLE_TOP_ABOVE_FLOOR = 0.95     # m [scan] floor -> breadboard top
TABLE_SIZE = (2.44, 1.22)        # m [estimated] 8 x 4 ft breadboard. Scan: width 1.23 m,
                                 #   length > 1.9 m (the far end is outside the scan)
PLATE_SIZE = 0.20                # m [estimated] square mounting plate, side
PLATE_THICKNESS = 0.010          # m [estimated] scan says 5-10 mm; measure it
PLATE_YAW = np.radians(23.0)     # rad [scan] plate edges vs table edges
# [measured] 2026-12-15: 3 breadboard holes vs pendant readings, fit RMS 0.8 mm
# (calibration/measurements.csv, in holes, see HOLE_OFFSET_CM; check_frames.py --fit).
# The scan had 0.154 / 0.831 / 0.
BASE_FROM_NEAR_EDGE = 0.1493     # m [measured] base centre -> near table edge
BASE_FROM_RIGHT_EDGE = 0.8009    # m [measured] base centre -> right table edge (robot's right)
BASE_YAW = np.radians(21.82)     # rad [measured] UR Base frame vs work frame
TABLE_TOP_Z = -PLATE_THICKNESS   # table top in the work frame

BLOCK_HALF = 0.02                # m [design] 4 cm cube, as in testing-franka
BLOCK_MASS = 0.05                # kg [estimated]
FRICTION = (1.0, 0.005, 0.0001)  # sliding, torsional, rolling

# --- Table frame ------------------------------------------------------------------------
# Scenarios give positions on the breadboard in centimetres from its NEAR-RIGHT corner
# (the near edge is the short edge the robot stands at; right = robot's right when it
# faces into the table). Table x runs away from the robot (0-244 cm), table y to the
# robot's left (0-122 cm); the axes are parallel to the work frame, so converting is a
# shift.
TABLE_ORIGIN = (-BASE_FROM_NEAR_EDGE, -BASE_FROM_RIGHT_EDGE)  # work frame (m)

# Breadboard hole grid, the lab's ruler: hole (i, j) is the i-th hole counted from the near
# edge and the j-th from the right edge, starting at 0. Hole (0, 0) sits 12.5 mm from both
# edges [lab, 2026-12-15], so hole (i, j) = (1.25 + 2.5 i, 1.25 + 2.5 j) cm in the table frame.
HOLE_PITCH_CM = 2.5              # cm [lab] 25 mm grid
HOLE_OFFSET_CM = 1.25            # cm [lab] hole (0, 0) from the near and right edges


def hole_to_table(i: float, j: float) -> np.ndarray:
    """Hole numbers (from the near edge, from the right edge; 0 = first hole) -> table cm."""
    return HOLE_OFFSET_CM + HOLE_PITCH_CM * np.array([i, j], float)


def table_to_hole(x_cm: float, y_cm: float) -> np.ndarray:
    """Table cm -> hole numbers (fractional; round them to find the nearest hole)."""
    return (np.array([x_cm, y_cm], float) - HOLE_OFFSET_CM) / HOLE_PITCH_CM


def table_to_base(x_cm: float, y_cm: float) -> np.ndarray:
    """Table-frame point (cm) -> work-frame x, y (m)."""
    return np.array([TABLE_ORIGIN[0] + x_cm / 100, TABLE_ORIGIN[1] + y_cm / 100])


def base_to_table(x: float, y: float) -> np.ndarray:
    """Work-frame x, y (m) -> table-frame point (cm)."""
    return np.array([(x - TABLE_ORIGIN[0]) * 100, (y - TABLE_ORIGIN[1]) * 100])


def work_to_ur_base(p) -> np.ndarray:
    """Work-frame point -> UR controller Base frame (what RTDE / the pendant use)."""
    c, s = np.cos(-BASE_YAW), np.sin(-BASE_YAW)
    p = np.asarray(p, float)
    return np.array([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]])


# --- Robot ------------------------------------------------------------------------------
ARM_JOINTS = list(ur3e.JOINTS)
ARM_ACTUATORS = list(ur3e.JOINTS)
GRIPPER_ACTUATOR = ur3e.GRIPPER_ACTUATOR
GRIPPER_OPEN = ur3e.FINGER_STROKE
GRIPPER_CLOSED = 0.0
TCP_OFFSET = ur3e.TCP_OFFSET
# Ready pose: TCP 20 cm above the table at work (0.25, 0), pointing down, yaw 0 (from IK
# with BASE_YAW = 0). If the base is turned, joint 1 turns back by the same angle, so the
# TCP keeps its place and orientation in the work frame. These are the pendant's angles.
HOME_Q = np.radians([148.4, -110.6, 112.7, -92.1, -90.0, 58.4]) - np.array([1, 0, 0, 0, 0, 0]) * BASE_YAW


def build_spec(place_xy=None, block_xy=None, gripper: bool = True,
               tool_length: float = 0.0) -> mujoco.MjSpec:
    """place_xy: where to draw the green target pad; block_xy: initial cube position.
    gripper=False: the arm as it is in the lab today, with no gripper; the "tcp" site is at
    the flange, or at the tip of a pointer tool_length m long."""
    spec = mujoco.MjSpec()
    spec.modelname = "ur3e_bench"
    spec.compiler.degree = False  # all angles in this project are radians
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1600, 1200
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.4, 0.4, 0.4]
    wb = spec.worldbody
    G = mujoco.mjtGeom

    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[.32, .32, .3],
                     rgb2=[.28, .28, .27], width=300, height=300)
    spec.add_material(name="floor", textures=["", "grid"], texrepeat=[4, 4], texuniform=True)
    wb.add_light(pos=[0.5, 0, 2.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                 diffuse=[0.35, 0.35, 0.35], castshadow=False)
    floor_z = TABLE_TOP_Z - TABLE_TOP_ABOVE_FLOOR
    wb.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[0, 0, 0.05], pos=[0, 0, floor_z],
                material="floor")

    # Optical breadboard table, empty (brushed-steel grey, faint 25 mm hole grid).
    spec.add_texture(name="breadboard", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, mark=mujoco.mjtMark.mjMARK_EDGE,
                     rgb1=[0.62, 0.64, 0.67], markrgb=[0.5, 0.52, 0.55], width=64, height=64)
    spec.add_material(name="breadboard", textures=["", "breadboard"], texuniform=True,
                      texrepeat=[40, 40], specular=0.3, shininess=0.4)
    tx, ty = table_to_base(TABLE_SIZE[0] * 50, TABLE_SIZE[1] * 50)
    half = [TABLE_SIZE[0] / 2, TABLE_SIZE[1] / 2, TABLE_TOP_ABOVE_FLOOR / 2]
    wb.add_geom(name="table", type=G.mjGEOM_BOX, size=half, pos=[tx, ty, TABLE_TOP_Z - half[2]],
                material="breadboard", friction=FRICTION)
    wb.add_geom(name="mount_plate", type=G.mjGEOM_BOX,
                size=[PLATE_SIZE / 2, PLATE_SIZE / 2, PLATE_THICKNESS / 2],
                pos=[0, 0, -PLATE_THICKNESS / 2],
                quat=[np.cos(PLATE_YAW / 2), 0, 0, np.sin(PLATE_YAW / 2)],
                rgba=[0.18, 0.22, 0.32, 1])

    # Robot: UR Base frame turned by BASE_YAW in the work frame.
    w3 = ur3e.add_arm(wb, quat=[np.cos(BASE_YAW / 2), 0, 0, np.sin(BASE_YAW / 2)])
    if gripper:
        ur3e.add_gripper(w3)
    else:
        ur3e.add_tool(w3, tool_length)
    ur3e.add_actuators(spec, gripper)
    for body in spec.bodies:  # the UR controller compensates gravity itself
        if body.name.endswith("_link") or body.name in ("gripper", "tool") + ur3e.FINGER_JOINTS:
            body.gravcomp = 1.0

    if place_xy is not None:
        wb.add_geom(name="place_pad", type=G.mjGEOM_CYLINDER, size=[0.03, 0.0008, 0],
                    pos=[place_xy[0], place_xy[1], TABLE_TOP_Z + 0.0008],
                    rgba=[0.2, 0.85, 0.2, 0.7], contype=0, conaffinity=0)

    bxy = block_xy if block_xy is not None else (0.3, 0.0)
    block = wb.add_body(name="block", pos=[bxy[0], bxy[1], TABLE_TOP_Z + BLOCK_HALF])
    block.add_freejoint(name="block_joint")
    block.add_geom(name="block_geom", type=G.mjGEOM_BOX, size=[BLOCK_HALF] * 3, mass=BLOCK_MASS,
                   rgba=[0.9, 0.45, 0.1, 1], friction=FRICTION, condim=4,
                   solref=ur3e.GRASP_SOLREF, solimp=ur3e.GRASP_SOLIMP)

    wb.add_camera(name="overview", pos=[-0.55, -0.75, 0.75], xyaxes=[0.8, -0.6, 0, 0.3, 0.4, 0.87])
    wb.add_camera(name="top", pos=[0.3, 0.0, 1.6], xyaxes=[0, -1, 0, 1, 0, 0])
    return spec


def build_model(place_xy=None, block_xy=None, gripper: bool = True,
                tool_length: float = 0.0) -> mujoco.MjModel:
    return build_spec(place_xy, block_xy, gripper, tool_length).compile()


def reset(model: mujoco.MjModel, data: mujoco.MjData, block_xy=(0.3, 0.0), block_yaw=0.0,
          q=None) -> None:
    """Arm at HOME_Q (or q), gripper open, block resting at block_xy with yaw block_yaw."""
    mujoco.mj_resetData(model, data)
    q = HOME_Q if q is None else q
    for name, qi in zip(ARM_JOINTS, q):
        data.joint(name).qpos = qi
        data.actuator(name).ctrl = qi
    if model.nu > len(ARM_ACTUATORS):  # model has the gripper
        data.actuator(GRIPPER_ACTUATOR).ctrl = GRIPPER_OPEN
        for f in ur3e.FINGER_JOINTS:
            data.joint(f).qpos = GRIPPER_OPEN
    data.joint("block_joint").qpos = [block_xy[0], block_xy[1], TABLE_TOP_Z + BLOCK_HALF,
                                      np.cos(block_yaw / 2), 0, 0, np.sin(block_yaw / 2)]
    mujoco.mj_forward(model, data)
