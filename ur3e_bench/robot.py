"""
    @Description: The robot interface the policies talk to, and its backends.

                  Robot          - the commands a policy may use (abstract).
                  MujocoRobot    - backend that executes them in simulation.
                  URRobot        - the real UR3e over ur_rtde (no gripper yet: air demo).

                  Same interface as testing-franka/robot.py, so a policy written against
                  it runs in sim and on hardware. Poses are TCP positions in the work frame
                  (scene.py, m) plus a yaw about the vertical (rad); the gripper always
                  points straight down. Yaw 0 = fingers opening along the work-frame y axis.
"""

from abc import ABC, abstractmethod

import mujoco
import numpy as np

from ur3e_bench import scene

# TCP orientation "pointing down, yaw 0": z down, fingers (y) along work y, x = y cross z.
R_DOWN = np.array([[-1.0, 0, 0], [0, 1, 0], [0, 0, -1]])


def yaw_rot(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Robot(ABC):
    @abstractmethod
    def move_to(self, pos, yaw: float = 0.0, speed: float = 0.15) -> bool:
        """Move the TCP in a straight line to pos with gripper yaw. speed in m/s."""

    @abstractmethod
    def open_gripper(self) -> None: ...

    @abstractmethod
    def close_gripper(self) -> bool:
        """Close the gripper; return True if it stopped on an object (something grasped)."""

    @abstractmethod
    def get_object_pose(self, name: str) -> tuple[np.ndarray, float]:
        """Object position (m) and yaw (rad) in the work frame."""

    @abstractmethod
    def tcp_position(self) -> np.ndarray: ...


# ---------------------------------------------------------------------------------------
class Kinematics:
    """6-DoF damped-least-squares IK for the TCP site, on a scratch MjData."""

    DAMPING = 0.02
    TOL = 1e-4
    ITERS = 100
    MAX_STEP = 0.2  # rad per iteration

    def __init__(self, model):
        self.m = model
        self.d = mujoco.MjData(model)
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in scene.ARM_JOINTS])
        self.dadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in scene.ARM_JOINTS])
        jids = [model.joint(j).id for j in scene.ARM_JOINTS]
        self.lo = model.jnt_range[jids, 0] + 1e-3
        self.hi = model.jnt_range[jids, 1] - 1e-3
        self.tcp = model.site("tcp").id
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.tcp].copy(), self.d.site_xmat[self.tcp].reshape(3, 3).copy()

    def solve(self, pos, yaw, q0, iters=None) -> tuple[np.ndarray, float]:
        """IK for TCP at pos, pointing down with yaw. Returns (q, position error in m)."""
        R_t = yaw_rot(yaw) @ R_DOWN
        q = np.array(q0, float)
        for _ in range(iters or self.ITERS):
            p, R = self.fk(q)
            e_pos = pos - p
            e_rot = 0.5 * sum(np.cross(R[:, i], R_t[:, i]) for i in range(3))
            if np.linalg.norm(e_pos) < self.TOL and np.linalg.norm(e_rot) < 1e-3:
                break
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.tcp)
            J = np.vstack([self._jp[:, self.dadr], self._jr[:, self.dadr]])
            e = np.concatenate([e_pos, e_rot])
            dq = J.T @ np.linalg.solve(J @ J.T + self.DAMPING**2 * np.eye(6), e)
            dq *= min(1.0, self.MAX_STEP / np.abs(dq).max())  # no wild jumps near singularities
            q = np.clip(q + dq, self.lo, self.hi)
        p, _ = self.fk(q)
        return q, float(np.linalg.norm(pos - p))


class MujocoRobot(Robot):
    WAYPOINT_SPACING = 0.01  # m, Cartesian path resolution
    GRIPPER_TIME = 0.6       # s, time allowed for opening/closing
    GRASPED_MIN_OPENING = 0.004  # m per finger: fingers stopped before closing -> holding

    def __init__(self, model, data, viewer=None):
        self.m, self.d, self.viewer = model, data, viewer
        self.kin = Kinematics(model)
        self.arm_act = np.array([model.actuator(a).id for a in scene.ARM_ACTUATORS])
        self.grip_act = (model.actuator(scene.GRIPPER_ACTUATOR).id
                         if model.nu > len(scene.ARM_ACTUATORS) else None)  # None: no gripper
        self.tcp_id = model.site("tcp").id
        # Position servos: tau = kp (ctrl - q) - kv qdot. Velocity feedforward cancels the
        # -kv qdot lag, so the arm tracks a moving reference like the UR controller does.
        self.ff = -model.actuator_biasprm[self.arm_act, 2] / model.actuator_gainprm[self.arm_act, 0]

    def command(self, q, qd=None) -> None:
        """Joint position reference (and its velocity, for feedforward)."""
        self.d.ctrl[self.arm_act] = q if qd is None else q + self.ff * qd

    # --- simulation stepping ----------------------------------------------------------
    def running(self) -> bool:
        return self.viewer is None or self.viewer.is_running()

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
            if self.viewer is not None:
                self.viewer.sync()  # the runner throttles to real time

    # --- state ------------------------------------------------------------------------
    def tcp_position(self) -> np.ndarray:
        return self.d.site_xpos[self.tcp_id].copy()

    def tcp_yaw(self) -> float:
        R = self.d.site_xmat[self.tcp_id].reshape(3, 3) @ R_DOWN.T
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def gripper_opening(self) -> float:
        """Per-finger opening (m): 0 closed, scene.GRIPPER_OPEN fully open."""
        if self.grip_act is None:
            return 0.0
        return float(self.d.joint(scene.ur3e.FINGER_JOINTS[0]).qpos[0])

    # --- Robot interface --------------------------------------------------------------
    def move_to(self, pos, yaw: float = 0.0, speed: float = 0.15) -> bool:
        pos = np.asarray(pos, float)
        start, yaw0 = self.tcp_position(), self.tcp_yaw()
        dist = np.linalg.norm(pos - start)
        n_wp = max(2, int(np.ceil(dist / self.WAYPOINT_SPACING)) + 1)
        # Cosine-eased straight line in Cartesian space, IK at each waypoint.
        q = self.d.qpos[self.kin.qadr].copy()
        path = [q]
        for k in range(1, n_wp):
            s = (1 - np.cos(np.pi * k / (n_wp - 1))) / 2
            q, err = self.kin.solve(start + s * (pos - start), yaw0 + s * (yaw - yaw0), q)
            path.append(q)
        if err > 2e-3:
            print(f"    IK could not reach {np.round(pos, 3)} (miss {err * 1e3:.1f} mm)")
            return False
        duration = max(0.5, dist / speed, abs(yaw - yaw0) / 1.0)
        n_steps = int(duration / self.m.opt.timestep)
        path = np.array(path)
        seg_rate = (len(path) - 1) / (n_steps * self.m.opt.timestep)  # path segments per s
        for i in range(1, n_steps + 1):
            if not self.running():
                return False
            u = i / n_steps * (len(path) - 1)
            k = min(int(u), len(path) - 2)
            self.command(path[k] + (u - k) * (path[k + 1] - path[k]),
                         (path[k + 1] - path[k]) * seg_rate)
            self.step()
        self.command(path[-1])
        self.step(int(0.3 / self.m.opt.timestep))  # settle
        return True

    def _gripper(self, opening: float) -> None:
        if self.grip_act is None:
            return
        self.d.ctrl[self.grip_act] = opening
        self.step(int(self.GRIPPER_TIME / self.m.opt.timestep))

    def open_gripper(self) -> None:
        self._gripper(scene.GRIPPER_OPEN)

    def close_gripper(self) -> bool:
        self._gripper(scene.GRIPPER_CLOSED)
        return self.gripper_opening() > self.GRASPED_MIN_OPENING

    def get_object_pose(self, name: str) -> tuple[np.ndarray, float]:
        # Sim: ground truth. Real robot: the scenario's known position (or a camera).
        b = self.d.body(name)
        w, x, y, z = b.xquat
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return b.xpos.copy(), float(yaw)


# ---------------------------------------------------------------------------------------
def rotvec(R) -> np.ndarray:
    """Rotation matrix -> rotation vector (axis * angle), as UR poses use. Handles the
    half-turn case, which is exactly the 'tool pointing down' orientation."""
    R = np.asarray(R, float)
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))
    if ang < 1e-9:
        return np.zeros(3)
    if np.pi - ang < 1e-6:                      # near 180 deg: axis from R = 2 a a^T - I
        a = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        k = int(np.argmax(a))                   # fix signs relative to the largest component
        for j in range(3):
            if j != k:
                a[j] = np.copysign(a[j], R[k, j] + R[j, k])
        return a / np.linalg.norm(a) * ang
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return axis / (2 * np.sin(ang)) * ang


def ur_pose(pos, yaw: float = 0.0) -> list:
    """Work-frame TCP position + yaw (tool pointing down) -> UR Base pose [x, y, z, rx, ry, rz]
    (m, rad), as moveL() and getActualTCPPose() use. The sim TCP frame is the UR flange frame
    moved along the tool z axis, so the orientation carries over unchanged."""
    c, s = np.cos(-scene.BASE_YAW), np.sin(-scene.BASE_YAW)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ yaw_rot(yaw) @ R_DOWN
    return [float(v) for v in (*scene.work_to_ur_base(pos), *rotvec(R))]


def ur_to_work(pose) -> np.ndarray:
    """UR Base pose (first 3 values) -> work-frame position."""
    c, s = np.cos(scene.BASE_YAW), np.sin(scene.BASE_YAW)
    x, y, z = pose[:3]
    return np.array([c * x - s * y, s * x + c * y, z])


class URRobot(Robot):
    """Real UR3e over ur_rtde (pip install ur_rtde). Robot in Remote Control mode.

    No gripper is mounted yet: open/close only log, and close_gripper() reports success so a
    policy can run through all its moves ("air" demo). The TCP is set to the tip of whatever
    is on the flange (tool_length along the flange z axis; 0 = bare flange), so move_to()
    positions are that tip. Object poses come from the caller (the scenario's known start
    position); there is no camera.
    """

    def __init__(self, host: str, object_poses: dict, tool_length: float = 0.0,
                 speed_scale: float = 0.25, accel: float = 0.25, log=print):
        import rtde_control
        import rtde_receive
        self.log, self.speed_scale, self.accel = log, speed_scale, accel
        self.objects = object_poses
        self.rcv = rtde_receive.RTDEReceiveInterface(host)
        self.ctrl = rtde_control.RTDEControlInterface(host)
        self.ctrl.setTcp([0.0, 0.0, tool_length, 0.0, 0.0, 0.0])

    def ok(self) -> bool:
        """Robot in normal safety mode, no protective or emergency stop."""
        return (not self.rcv.isProtectiveStopped() and not self.rcv.isEmergencyStopped()
                and self.rcv.getSafetyMode() == 1)

    def move_joints(self, q, speed: float = 0.25, accel: float = 0.5) -> bool:
        return bool(self.ctrl.moveJ(list(map(float, q)), speed, accel)) and self.ok()

    def move_to(self, pos, yaw: float = 0.0, speed: float = 0.15) -> bool:
        if not self.ok():
            self.log("    robot not in normal safety mode - stopping")
            return False
        pose = ur_pose(pos, yaw)
        if not self.ctrl.isPoseWithinSafetyLimits(pose):
            self.log(f"    pose {np.round(pose, 4)} is outside the robot's safety limits - stopping")
            return False
        return bool(self.ctrl.moveL(pose, speed * self.speed_scale, self.accel)) and self.ok()

    def open_gripper(self) -> None:
        self.log("    (no gripper mounted: open skipped)")

    def close_gripper(self) -> bool:
        self.log("    (no gripper mounted: close skipped)")
        return True

    def get_object_pose(self, name: str) -> tuple[np.ndarray, float]:
        return self.objects[name]

    def tcp_position(self) -> np.ndarray:
        return ur_to_work(self.rcv.getActualTCPPose())

    def actual_pose(self) -> list:
        return list(self.rcv.getActualTCPPose())

    def stop(self) -> None:
        self.ctrl.stopL(1.0)

    def close(self) -> None:
        self.ctrl.stopScript()
