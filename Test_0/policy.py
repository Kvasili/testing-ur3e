"""The "policy": shared by the MuJoCo sim and the real robot.

Observation: current joint positions q (6,) in radians, same order as the robot:
    [shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3]
Action: next joint position target (6,).

This one just steps toward a fixed goal with a joint-speed limit. Swap the
body of `act` for your trained network (e.g. an ONNX/TorchScript model) and
keep the same inputs/outputs - nothing else in sim or deploy has to change.
"""
import numpy as np

POLICY_HZ = 25          # how often the policy is queried (sim and robot)
MAX_JOINT_SPEED = 0.5   # rad/s, keep low for first real-robot tests

HOME = np.array([0.0, -1.5708, 0.0, -1.5708, 0.0, 0.0])        # arm pointing straight up
GOAL = np.array([0.6, -1.2, 1.2, -1.6, -1.5708, 0.0])          # reaching forward/down

# Hard joint limits applied to every action (rad). Tighten for your cell.
Q_MIN = np.array([-2 * np.pi, -np.pi, -np.pi, -2 * np.pi, -2 * np.pi, -2 * np.pi])
Q_MAX = -Q_MIN


def act(q, goal=GOAL):
    q = np.asarray(q, dtype=float)
    max_step = MAX_JOINT_SPEED / POLICY_HZ
    step = np.clip(goal - q, -max_step, max_step)
    return np.clip(q + step, Q_MIN, Q_MAX)


def reached(q, goal=GOAL, tol=0.005):
    return np.max(np.abs(np.asarray(q) - goal)) < tol
