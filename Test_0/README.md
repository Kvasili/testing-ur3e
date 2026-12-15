# UR3 MuJoCo -> ur_rtde starter

Files
- `ur3.xml`       Simple UR3 model. Kinematics match the official UR3 DH parameters exactly
                  (checked to 1e-15 at 200 random poses), so sim joint angles = robot joint angles.
- `policy.py`     The policy (observation q -> next joint target). Replace `act()` with your network.
- `simulate.py`   Runs the policy in MuJoCo, writes `sim_trajectory.csv`. `--view` opens the viewer.
- `run_on_robot.py` Runs the same policy on the UR3/UR3e or URSim with ur_rtde (servoJ streaming).
- `compare.py`    Overlays sim vs robot joint trajectories -> `compare.png`.
- `preview.gif`   What the motion looks like.

Setup:  pip install mujoco ur_rtde numpy matplotlib

Order of testing
1. python simulate.py --view
2. python run_on_robot.py --ip <URSim IP> --dry-run      (nothing moves)
3. python run_on_robot.py --ip <URSim IP>
4. Real robot: speed slider 10-20 %, e-stop in hand, path clear:
   python run_on_robot.py --ip <robot IP> --robot-hz 125   (CB3)  or 500 (UR3e)
5. python compare.py

Notes
- HOME = arm straight up, GOAL = reaching forward/down; edit both in policy.py.
  Joint speed is limited to 0.5 rad/s (MAX_JOINT_SPEED).
- The MuJoCo world frame is the UR DH frame ("base_link"). getActualTCPPose() uses the
  controller base frame, which is rotated 180 deg about z: x_robot = -x_sim, y_robot = -y_sim.
- The script stops on protective/emergency stop, on tracking error > 0.15 rad, on Ctrl+C,
  or after --max-seconds, and always calls servoStop() + stopScript().
