"""
    @Description: UR3e arm + simple parallel-jaw gripper, built with MjSpec.

                  Menagerie has no UR3e, so the arm is built here. The kinematics come
                  from Universal Robots' published DH parameters for the UR3e (exact);
                  the body layout follows Menagerie's `universal_robots_ur5e` (same joint
                  axes and zero angles as the UR controller). The geometry is simple
                  cylinders and capsules sized like the real arm, not the CAD meshes.
                  `python ur3e.py` checks the forward kinematics against the DH model.

                  Frames: the body "ur_base" is the UR controller's Base frame (the frame
                  PolyScope/RTDE poses are reported in). The flange site "flange" is the
                  controller's tool0 (tool flange, z pointing out of the flange). The site
                  "tcp" sits between the fingertips; it is what IK and the policies control.

                  The gripper is a generic two-finger parallel gripper (the lab arm has no
                  gripper yet): a palm box and two sliding finger pads, both fingers driven
                  by one position actuator through an equality constraint, with a limited
                  grip force. Swap it for a real model (e.g. Menagerie `robotiq_2f85`)
                  once the lab picks a gripper.
"""

import mujoco
import numpy as np

# --- UR3e (Universal Robots datasheet / DH parameters) [verified: official values] ------
DH_D = (0.15185, 0.0, 0.0, 0.13105, 0.08535, 0.0921)      # m
DH_A = (0.0, -0.24355, -0.2132, 0.0, 0.0, 0.0)             # m
DH_ALPHA = (np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0)
# Lateral offsets along the shoulder/elbow axes. Only their sum (DH d4) changes the
# kinematics; the split only moves the collision shapes. [estimated from ur_description]
SHOULDER_OFFSET = 0.120
ELBOW_OFFSET = -0.093
WRIST1_OFFSET = DH_D[3] - SHOULDER_OFFSET - ELBOW_OFFSET     # = 0.10405
LINK_MASS = (2.0, 1.98, 3.4445, 1.437, 0.871, 0.805, 0.261)  # kg base..wrist3 [ur_description]
JOINT_TORQUE = (56, 56, 28, 12, 12, 12)                      # Nm [UR3e datasheet]
JOINT_SPEED = (np.pi, np.pi, np.pi, 2 * np.pi, 2 * np.pi, 2 * np.pi)  # rad/s [datasheet]

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]

# --- Gripper (generic, not the lab's) [design values, change when a gripper is chosen] --
PALM_HALF = (0.035, 0.045, 0.025)   # m, palm box half-sizes (x, y = finger travel, z)
FINGER_HALF = (0.010, 0.006, 0.025) # m, finger pad half-sizes
FINGER_STROKE = 0.04                # m per finger -> 0 to 8 cm opening
GRIP_FORCE = 20.0                   # N, max force per finger
# Hard contacts for the pads and the object: with MuJoCo's default (soft) impedance a
# squeezed cube creeps ~1 cm out of the fingers during fast moves; with these < 3 mm.
GRASP_SOLREF = [0.004, 1]
GRASP_SOLIMP = [0.99, 0.999, 0.0005, 0.5, 2]
GRIPPER_MASS = 0.5                  # kg total (palm + fingers)
# Flange -> TCP: palm (5 cm) + fingers (5 cm), TCP 1 cm above the fingertips.
TCP_OFFSET = 2 * PALM_HALF[2] + 2 * FINGER_HALF[2] - 0.01   # = 0.09 m
GRIPPER_ACTUATOR = "gripper"
FINGER_JOINTS = ("finger_left", "finger_right")

# UR colours
GREY = [0.55, 0.57, 0.6, 1]
CAP = [0.62, 0.78, 0.86, 1]
SILVER = [0.78, 0.8, 0.82, 1]
DARK = [0.15, 0.15, 0.17, 1]

ARM_CONTYPE, ARM_CONAFFINITY = 2, 1  # arm/gripper never collide with themselves


def _q(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis]


Y_CYL = _q([1, 0, 0], np.pi / 2)  # rotates a z-aligned cylinder onto the y axis


def dh_fk(q) -> np.ndarray:
    """Flange (tool0) pose in the UR base frame from the official DH model (4x4)."""
    T = np.eye(4)
    for th, d, a, al in zip(q, DH_D, DH_A, DH_ALPHA):
        ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        T = T @ np.array([[ct, -st * ca, st * sa, a * ct],
                          [st, ct * ca, -ct * sa, a * st],
                          [0, sa, ca, d],
                          [0, 0, 0, 1]])
    return T


def _geom(body, kind, size, pos=(0, 0, 0), quat=(1, 0, 0, 0), rgba=GREY, collide=True, **kw):
    t = {"cyl": mujoco.mjtGeom.mjGEOM_CYLINDER, "cap": mujoco.mjtGeom.mjGEOM_CAPSULE,
         "box": mujoco.mjtGeom.mjGEOM_BOX}[kind]
    return body.add_geom(type=t, size=list(size) + [0] * (3 - len(size)), pos=list(pos),
                         quat=list(quat), rgba=rgba,
                         contype=ARM_CONTYPE if collide else 0,
                         conaffinity=ARM_CONAFFINITY if collide else 0,
                         group=0 if collide else 2, **kw)


def _joint_housing(body, r, half_len, y0=0.0):
    """Joint cylinder along the body's y axis with a light-blue end cap."""
    _geom(body, "cyl", [r, half_len], pos=[0, y0, 0], quat=Y_CYL)
    _geom(body, "cyl", [r * 0.98, 0.006], pos=[0, y0 + half_len + 0.006, 0], quat=Y_CYL,
          rgba=CAP, collide=False)


def add_arm(parent: mujoco.MjsBody, pos=(0, 0, 0), quat=(1, 0, 0, 0)) -> mujoco.MjsBody:
    """Adds the UR3e under `parent`. Returns the wrist_3 body (where the flange is)."""
    base = parent.add_body(name="ur_base", pos=list(pos), quat=list(quat))
    base.mass, base.ipos = LINK_MASS[0], [0, 0, 0.04]
    base.inertia = [0.004, 0.004, 0.004]
    _geom(base, "cyl", [0.064, 0.045], pos=[0, 0, 0.045], rgba=SILVER)

    def link(parent, name, pos, quat, axis, mass, com, rng=2 * np.pi):
        b = parent.add_body(name=f"{name}_link", pos=list(pos), quat=list(quat))
        b.mass, b.ipos = mass, list(com)
        b.inertia = [mass * 0.002] * 3
        b.add_joint(name=name, axis=list(axis), range=[-rng, rng], armature=0.05, damping=1.0)
        return b

    # Menagerie's chain is written in ROS base_link, which is the UR Base frame turned
    # 180 deg about z; the turn here makes ur_base equal to the controller's Base frame.
    sh = link(base, "shoulder_pan", [0, 0, DH_D[0]], [0, 0, 0, 1], [0, 0, 1], LINK_MASS[1], [0, 0, 0])
    _geom(sh, "cyl", [0.045, 0.035], pos=[0, 0, -0.055])
    _joint_housing(sh, 0.045, 0.06, y0=0.04)

    ua = link(sh, "shoulder_lift", [0, SHOULDER_OFFSET, 0], _q([0, 1, 0], np.pi / 2), [0, 1, 0],
              LINK_MASS[2], [0, 0, 0.12])
    _geom(ua, "cap", [0.032, 0.075], pos=[0, 0, 0.12], rgba=SILVER)
    _joint_housing(ua, 0.045, 0.05, y0=-0.02)

    fa = link(ua, "elbow", [0, ELBOW_OFFSET, -DH_A[1]], [1, 0, 0, 0], [0, 1, 0],
              LINK_MASS[3], [0, 0, 0.1], rng=np.pi)
    _geom(fa, "cap", [0.027, 0.07], pos=[0, 0, 0.11], rgba=SILVER)
    _joint_housing(fa, 0.04, 0.045, y0=0.03)

    w1 = link(fa, "wrist_1", [0, 0, -DH_A[2]], _q([0, 1, 0], np.pi / 2), [0, 1, 0],
              LINK_MASS[4], [0, 0.05, 0])
    _geom(w1, "cyl", [0.032, 0.035], pos=[0, 0.055, 0], quat=Y_CYL)
    _joint_housing(w1, 0.032, 0.03, y0=-0.0)

    w2 = link(w1, "wrist_2", [0, WRIST1_OFFSET, 0], [1, 0, 0, 0], [0, 0, 1],
              LINK_MASS[5], [0, 0, 0.04])
    _geom(w2, "cyl", [0.032, 0.03], pos=[0, 0, 0.035])
    _geom(w2, "cyl", [0.032 * 0.98, 0.006], pos=[0, 0, 0.071], rgba=CAP, collide=False)

    w3 = link(w2, "wrist_3", [0, 0, DH_D[4]], [1, 0, 0, 0], [0, 1, 0], LINK_MASS[6], [0, 0.07, 0])
    _geom(w3, "cyl", [0.032, 0.03], pos=[0, 0.055, 0], quat=Y_CYL, rgba=GREY)
    _geom(w3, "cyl", [0.0315, 0.004], pos=[0, DH_D[5] - 0.004, 0], quat=Y_CYL, rgba=SILVER,
          collide=False)
    # tool0: z out of the flange (same convention as Menagerie's attachment_site)
    w3.add_site(name="flange", pos=[0, DH_D[5], 0], quat=_q([1, 0, 0], -np.pi / 2),
                size=[0.004] * 3, rgba=[0, 0, 1, 0.5], group=4)
    return w3


def add_gripper(wrist3: mujoco.MjsBody) -> mujoco.MjsBody:
    """Generic parallel gripper on the flange. Fingers open along the flange's y axis."""
    g = wrist3.add_body(name="gripper", pos=[0, DH_D[5], 0], quat=_q([1, 0, 0], -np.pi / 2))
    g.mass, g.ipos, g.inertia = GRIPPER_MASS * 0.8, [0, 0, PALM_HALF[2]], [5e-4] * 3
    _geom(g, "cyl", [0.0315, 0.005], pos=[0, 0, 0.005], rgba=DARK)  # adapter plate
    _geom(g, "box", PALM_HALF, pos=[0, 0, PALM_HALF[2]], rgba=DARK)
    z_f = 2 * PALM_HALF[2] + FINGER_HALF[2]
    for name, sign in zip(FINGER_JOINTS, (1, -1)):
        f = g.add_body(name=name, pos=[0, sign * FINGER_HALF[1], z_f])
        f.mass, f.ipos, f.inertia = GRIPPER_MASS * 0.1, [0, 0, 0], [1e-5] * 3
        f.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, sign, 0],
                    range=[0, FINGER_STROKE], armature=0.01, damping=5.0)
        _geom(f, "box", FINGER_HALF, rgba=[0.3, 0.3, 0.32, 1], friction=[1.5, 0.01, 0.0001],
              name=f"{name}_pad", condim=4, solref=GRASP_SOLREF, solimp=GRASP_SOLIMP)
    g.add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.004] * 3, rgba=[1, 0, 0, 0.6], group=1)
    return g


def add_tool(wrist3: mujoco.MjsBody, length: float = 0.0) -> mujoco.MjsBody:
    """No gripper (the real arm today): an optional pointer of `length` m on the flange, and
    the "tcp" site at its tip (at the flange itself for length 0)."""
    t = wrist3.add_body(name="tool", pos=[0, DH_D[5], 0], quat=_q([1, 0, 0], -np.pi / 2))
    t.mass, t.ipos, t.inertia = 0.01, [0, 0, 0], [1e-6] * 3
    if length > 0:
        _geom(t, "cyl", [0.004, length / 2], pos=[0, 0, length / 2], rgba=[0.9, 0.75, 0.1, 1],
              collide=False)
    t.add_site(name="tcp", pos=[0, 0, length], size=[0.006] * 3, rgba=[1, 0, 0, 0.8], group=1)
    return t


def add_actuators(spec: mujoco.MjSpec, gripper: bool = True) -> None:
    """Joint position servos (like UR servoj) and, with a gripper, its position actuator."""
    for i, name in enumerate(JOINTS):
        kp = 2000 if i < 3 else 500
        a = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=kp, dampratio=1.0)  # kv from the link inertia
        a.forcerange = [-JOINT_TORQUE[i], JOINT_TORQUE[i]]
        a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.ctrlrange = [-2 * np.pi, 2 * np.pi]
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
    if not gripper:
        return
    # Both fingers mirror the left one; one actuator sets the opening per finger (m).
    spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=FINGER_JOINTS[1], name2=FINGER_JOINTS[0],
                      objtype=mujoco.mjtObj.mjOBJ_JOINT,
                      data=[0, 1, 0, 0, 0] + [0] * 7, solref=[0.005, 1])
    g = spec.add_actuator(name=GRIPPER_ACTUATOR, target=FINGER_JOINTS[0],
                          trntype=mujoco.mjtTrn.mjTRN_JOINT)
    g.set_to_position(kp=2000, kv=100)
    g.ctrlrange = [0, FINGER_STROKE]
    g.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
    g.forcerange = [-GRIP_FORCE, GRIP_FORCE]
    g.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE


def check_fk(n: int = 200, seed: int = 0) -> float:
    """Max flange position error (m) of the MuJoCo chain vs the DH model, random poses."""
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    add_arm(spec.worldbody)
    m = spec.compile()
    d = mujoco.MjData(m)
    sid = m.site("flange").id
    rng = np.random.default_rng(seed)
    worst_p, worst_r = 0.0, 0.0
    for _ in range(n):
        q = rng.uniform(-np.pi, np.pi, 6)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        T = dh_fk(q)
        worst_p = max(worst_p, np.linalg.norm(d.site_xpos[sid] - T[:3, 3]))
        worst_r = max(worst_r, np.abs(d.site_xmat[sid].reshape(3, 3) - T[:3, :3]).max())
    return worst_p, worst_r


if __name__ == "__main__":
    p, r = check_fk()
    print(f"MuJoCo UR3e vs official DH, 200 random poses: max flange position error "
          f"{p * 1e3:.4f} mm, max rotation-matrix error {r:.2e}")
