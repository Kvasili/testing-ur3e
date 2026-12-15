"""Run the policy on the simulated UR3 in MuJoCo.

    python simulate.py            # headless, writes sim_trajectory.csv
    python simulate.py --view     # opens the MuJoCo viewer (needs a display)
"""
import argparse
import time

import mujoco
import numpy as np

import policy

parser = argparse.ArgumentParser()
parser.add_argument("--view", action="store_true", help="show the MuJoCo viewer")
parser.add_argument("--seconds", type=float, default=8.0)
args = parser.parse_args()

model = mujoco.MjModel.from_xml_path("ur3.xml")
data = mujoco.MjData(model)
tcp = model.site("tcp").id

# Start at HOME
data.qpos[:6] = policy.HOME
data.ctrl[:6] = policy.HOME
mujoco.mj_forward(model, data)

# Show the goal TCP position with the green marker
goal_data = mujoco.MjData(model)
goal_data.qpos[:6] = policy.GOAL
mujoco.mj_kinematics(model, goal_data)
data.mocap_pos[0] = goal_data.site_xpos[tcp]

substeps = int(round(1.0 / (policy.POLICY_HZ * model.opt.timestep)))
n_steps = int(args.seconds * policy.POLICY_HZ)
log = []

viewer = None
if args.view:
    import mujoco.viewer
    viewer = mujoco.viewer.launch_passive(model, data)

for k in range(n_steps):
    q = data.qpos[:6].copy()                 # observation
    target = policy.act(q)                   # action
    data.ctrl[:6] = target
    for _ in range(substeps):
        mujoco.mj_step(model, data)
    log.append([k / policy.POLICY_HZ, *q, *target, *data.site_xpos[tcp]])
    if viewer:
        viewer.sync()
        time.sleep(1.0 / policy.POLICY_HZ)
        if not viewer.is_running():
            break

q_final = data.qpos[:6]
print("final q   :", np.round(q_final, 4))
print("goal q    :", policy.GOAL)
print("max error : %.4f rad" % np.max(np.abs(q_final - policy.GOAL)))
x, y, z = data.site_xpos[tcp]
print("TCP as getActualTCPPose() should report (m):", np.round([-x, -y, z], 4))

header = "t," + ",".join(f"q{i}" for i in range(6)) + "," + \
         ",".join(f"target{i}" for i in range(6)) + ",tcp_x,tcp_y,tcp_z"
np.savetxt("sim_trajectory.csv", np.array(log), delimiter=",", header=header, comments="")
print("saved sim_trajectory.csv")

if viewer:
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.02)
