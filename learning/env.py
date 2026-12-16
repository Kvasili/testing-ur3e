"""
    @Description: Pick-and-place environment for learning a policy (Gymnasium-style API,
                  no gymnasium dependency).

                  Control at 10 Hz. Action (5 numbers in [-1, 1]):
                    dx, dy, dz  - TCP displacement this step, scaled by MAX_STEP (2 cm),
                    dyaw        - gripper turn this step, scaled by MAX_YAW_STEP (0.15 rad),
                    grip        - > 0 close the gripper, <= 0 open it.
                  The gripper always points down. The TCP target is integrated from the
                  actions, clipped to a safe box above the table, and turned into joint
                  targets by IK; the arm's servos then track it for 0.1 s.

                  Observation (19 numbers, work frame, m / rad):
                    tcp xyz, gripper yaw, gripper opening (0 closed .. 1 open), opening
                    speed (1/s), cube xyz, cube - tcp, cube yaw relative to the gripper
                    (wrapped to +-45 deg, a cube looks the same every 90 deg),
                    target xyz (cube centre when placed), cube - target.
                  On the real robot the cube position would come from the known start
                  position (then tcp + grasp offset while held) or from a camera.

                  expert_action(obs) is a scripted controller that decides from the
                  observation alone, so it can label any state (used by DAgger in
                  train_policy.py). reward() is a shaped reward for RL experiments.

    @Usage:  env = PickPlaceEnv(["s1_right_to_left"], randomize=True)
             obs, info = env.reset(seed=0)
             obs, reward, terminated, truncated, info = env.step(expert_action(obs))
"""

import mujoco
import numpy as np

from ur3e_bench import scenario
from ur3e_bench import scene
from ur3e_bench.robot import Kinematics

CONTROL_DT = 0.1        # s, 10 Hz
MAX_STEP = 0.02         # m per step at |action| = 1
MAX_YAW_STEP = 0.15     # rad per step at |action| = 1
YAW_LIMIT = np.pi / 2   # rad, gripper yaw range
MAX_STEPS = 200         # 20 s episodes
HOVER = 0.20            # m above the table: travel height
WORKSPACE = ((-0.13, 0.48), (-0.48, 0.40), (0.012, 0.26))  # TCP box (z above the table)
KEEP_OUT = 0.13         # m, TCP stays this far from the base axis
SUCCESS_TOL = 0.015     # m, cube centre to target
RANDOM_XY = 0.02        # m, +- start perturbation with randomize=True
RANDOM_YAW = np.radians(20)
OBS_DIM, ACT_DIM = 19, 5
# observation layout
TCP, YAW, OPEN, OPEN_V, CUBE, REL, CUBE_YAW, TGT, CUBE_TGT = (
    slice(0, 3), 3, 4, 5, slice(6, 9), slice(9, 12), 12, slice(13, 16), slice(16, 19))

HALF = scene.BLOCK_HALF
TABLE_Z = scene.TABLE_TOP_Z


class PickPlaceEnv:
    def __init__(self, scenarios=None, randomize=True, viewer=None):
        names = scenarios or scenario.available()
        self.scenarios = [scenario.load(n) for n in names]
        self.randomize = randomize
        self.model = scene.build_model(self.scenarios[0].target_xy)
        self.data = mujoco.MjData(self.model)
        self.kin = Kinematics(self.model)
        m = self.model
        self.arm_act = np.array([m.actuator(a).id for a in scene.ARM_ACTUATORS])
        self.grip_act = m.actuator(scene.GRIPPER_ACTUATOR).id
        self.ff = -m.actuator_biasprm[self.arm_act, 2] / m.actuator_gainprm[self.arm_act, 0]
        self.tcp_id = m.site("tcp").id
        self.pad_id = m.geom("place_pad").id
        self.n_sub = int(round(CONTROL_DT / m.opt.timestep))
        self.lo = np.array([WORKSPACE[0][0], WORKSPACE[1][0], TABLE_Z + WORKSPACE[2][0]])
        self.hi = np.array([WORKSPACE[0][1], WORKSPACE[1][1], TABLE_Z + WORKSPACE[2][1]])
        self.viewer = viewer
        self.rng = np.random.default_rng()

    # --- core API ---------------------------------------------------------------------
    def reset(self, seed=None, scenario_index=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        i = self.rng.integers(len(self.scenarios)) if scenario_index is None else scenario_index
        self.sc = self.scenarios[i]
        xy, yaw = self.sc.start_xy.copy(), self.sc.start_yaw
        if self.randomize:
            xy += self.rng.uniform(-RANDOM_XY, RANDOM_XY, 2)
            yaw += self.rng.uniform(-RANDOM_YAW, RANDOM_YAW)
        self.target = np.array([*self.sc.target_xy, TABLE_Z + HALF])
        self.model.geom_pos[self.pad_id][:2] = self.sc.target_xy
        scene.reset(self.model, self.data, xy, yaw)
        self.q = scene.HOME_Q.copy()
        self.tcp_cmd = self.kin.fk(self.q)[0]
        self.yaw_cmd = 0.0
        self.steps = 0
        for _ in range(int(0.3 / self.model.opt.timestep)):  # let the cube settle
            mujoco.mj_step(self.model, self.data)
        return self._obs(), {"scenario": self.sc.name}

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        cmd = np.clip(self.tcp_cmd + a[:3] * MAX_STEP, self.lo, self.hi)
        r = np.linalg.norm(cmd[:2])
        if r < KEEP_OUT:  # stay out of the column above the robot base
            cmd[:2] = cmd[:2] / max(r, 1e-6) * KEEP_OUT
        self.tcp_cmd = cmd
        self.yaw_cmd = float(np.clip(self.yaw_cmd + a[3] * MAX_YAW_STEP, -YAW_LIMIT, YAW_LIMIT))
        q_new, _ = self.kin.solve(self.tcp_cmd, self.yaw_cmd, self.q, iters=30)
        self.data.ctrl[self.grip_act] = scene.GRIPPER_CLOSED if a[4] > 0 else scene.GRIPPER_OPEN
        qd = (q_new - self.q) / CONTROL_DT
        for k in range(1, self.n_sub + 1):  # linear joint interpolation + velocity feedforward
            self.data.ctrl[self.arm_act] = self.q + (q_new - self.q) * k / self.n_sub + self.ff * qd
            mujoco.mj_step(self.model, self.data)
            if self.viewer is not None:
                self.viewer.sync()
        self.data.ctrl[self.arm_act] = q_new
        self.q = q_new
        self.steps += 1
        obs = self._obs()
        success = self.is_success(obs)
        info = {"success": success, "placement_error": self.placement_error()}
        return obs, self.reward(obs), success, self.steps >= MAX_STEPS, info

    # --- observation, success, reward -------------------------------------------------
    def _obs(self):
        d = self.data
        tcp = d.site_xpos[self.tcp_id].copy()
        R = d.site_xmat[self.tcp_id].reshape(3, 3)
        yaw = np.arctan2(-R[0, 1], R[1, 1])  # finger axis (tcp y) angle from work y
        finger = d.joint(scene.ur3e.FINGER_JOINTS[0])
        opening = finger.qpos[0] / scene.GRIPPER_OPEN
        opening_v = finger.qvel[0] / scene.GRIPPER_OPEN
        cube = d.body("block").xpos.copy()
        w, x, y, z = d.body("block").xquat
        cube_yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        rel_yaw = (cube_yaw - yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        return np.concatenate([tcp, [yaw, opening, opening_v], cube, cube - tcp, [rel_yaw],
                               self.target, cube - self.target])

    def placement_error(self) -> float:
        return float(np.linalg.norm(self.data.body("block").xpos[:2] - self.target[:2]))

    @staticmethod
    def is_success(obs) -> bool:
        tcp, opening, cube, tgt = obs[TCP], obs[OPEN], obs[CUBE], obs[TGT]
        return bool(np.linalg.norm(cube[:2] - tgt[:2]) < SUCCESS_TOL
                    and abs(cube[2] - tgt[2]) < 0.005     # resting on the table
                    and opening > 0.8                     # released
                    and tcp[2] - cube[2] > 0.05)          # gripper clear of the cube

    @staticmethod
    def reward(obs) -> float:
        """Shaped reward for RL (not used by behaviour cloning)."""
        tcp, cube, tgt = obs[TCP], obs[CUBE], obs[TGT]
        reach = np.linalg.norm(cube - tcp)
        lifted = cube[2] > tgt[2] + 0.01
        place = np.linalg.norm(cube - tgt)
        r = -reach + (0.5 if lifted else 0.0) - 2.0 * place
        return float(r + (10.0 if PickPlaceEnv.is_success(obs) else 0.0))


# ---------------------------------------------------------------------------------------
FINE_SCALE = 0.01  # m
FEATURE_DIM = OBS_DIM + 9


def features(obs) -> np.ndarray:
    """Network input: the observation plus the relative positions squashed at 1 cm scale,
    so millimetre differences near the cube and the target stand out after normalisation."""
    o = np.atleast_2d(obs)
    rel, cube_tgt = o[:, REL], o[:, CUBE_TGT]
    f = np.hstack([o, np.tanh(rel / FINE_SCALE), np.tanh(cube_tgt / FINE_SCALE),
                   np.tanh((rel - cube_tgt) / FINE_SCALE)])  # last: target - tcp
    return f[0] if np.ndim(obs) == 1 else f


MIN_ACTION = 0.25  # expert never creeps: small actions are hard for a network to imitate


def _toward(goal, tcp, gain=1.0):
    """Step straight toward goal (scaled as a whole, so the path stays a line)."""
    v = gain * (goal - tcp) / MAX_STEP
    peak = np.abs(v).max()
    if peak > 1.0:
        return v / peak
    if 1e-9 < peak < MIN_ACTION and np.linalg.norm(goal - tcp) > 0.0015:
        return v * (MIN_ACTION / peak)
    return v


FUNNEL = 4.0    # approach funnel: allowed height above the goal = FUNNEL * xy error
NEAR = 0.03     # m, xy distance below which the expert approaches through the funnel


def _approach(goal, tcp, hover):
    """Move to goal: travel at hover height when far, then descend through a funnel whose
    height grows with the xy error. Smooth in the state, so a network can imitate it."""
    d_xy = np.linalg.norm(goal[:2] - tcp[:2])
    if d_xy > NEAR:
        if tcp[2] < hover - 0.03 and tcp[2] < goal[2] + FUNNEL * d_xy:
            return _toward(np.array([tcp[0], tcp[1], hover]), tcp)   # too low: go up first
        return _toward(np.array([goal[0], goal[1], max(tcp[2], min(hover, goal[2] + FUNNEL * d_xy))]), tcp)
    z = min(hover, goal[2] + FUNNEL * d_xy)
    return _toward(np.array([goal[0], goal[1], min(tcp[2], z) if tcp[2] > z else z]), tcp)


def expert_action(obs) -> np.ndarray:
    """Scripted controller that decides from the observation alone (so it can label any
    state). Stages: go above the cube while turning to its yaw, descend, close, lift,
    carry at HOVER, lower, open, retreat."""
    tcp, opening, opening_v = obs[TCP], obs[OPEN], obs[OPEN_V]
    cube, rel, rel_yaw, tgt = obs[CUBE], obs[REL], obs[CUBE_YAW], obs[TGT]
    hover = TABLE_Z + HOVER
    stalled = abs(opening_v) < 0.05
    holding = 0.35 < opening < 0.65 and stalled and np.linalg.norm(rel) < 0.02
    placed = np.linalg.norm(cube[:2] - tgt[:2]) < SUCCESS_TOL and abs(cube[2] - tgt[2]) < 0.004
    a = np.zeros(ACT_DIM)

    if holding:
        a[4] = 1.0
        if placed and np.linalg.norm(tgt[:2] - tcp[:2]) < 0.008:
            a[4] = -1.0                                        # release
        else:                                                  # carry, then lower
            # aim 3 mm below resting height: the table stops the cube, the motion
            # signal stays clear until the expert sees it placed and opens
            a[:3] = _approach(np.array([tgt[0], tgt[1], tgt[2] - 0.003]), tcp, hover)
        return a

    a[4] = -1.0
    if placed:                                                 # retreat up, gripper open
        a[:3] = _toward(np.array([tcp[0], tcp[1], hover]), tcp)
        return a
    d_xy = np.linalg.norm(rel[:2])
    # aim 6 mm below the cube centre (the workspace floor stops the TCP 8 mm below it)
    grasp = cube - np.array([0, 0, 0.006])
    at_cube = d_xy < 0.006 and -0.006 < rel[2] < 0.010  # TCP from 6 mm above to 10 mm below
    if at_cube and (opening < 0.9 or abs(rel_yaw) < np.radians(4)):
        a[4] = 1.0                                             # close (and keep closing)
        a[:3] = _toward(grasp, tcp) if tcp[2] > grasp[2] + 0.0015 else 0.0
        return a
    if opening < 0.9:                                          # closed on nothing: open
        return a
    a[3] = np.clip(rel_yaw / MAX_YAW_STEP, -1, 1)              # turn to the cube's yaw
    a[:3] = _approach(grasp, tcp, hover)
    return a
