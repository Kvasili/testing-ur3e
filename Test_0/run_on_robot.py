"""Run the same policy on a real UR3 / UR3e (or URSim) with ur_rtde.

    python run_on_robot.py --ip 127.0.0.1 --dry-run      # read-only check, nothing moves
    python run_on_robot.py --ip 127.0.0.1                # URSim
    python run_on_robot.py --ip 192.168.1.10 --robot-hz 500   # real UR3e

Before running on hardware:
  * Robot in Remote Control mode, speed slider LOW (10-20%), e-stop in reach.
  * Check that the path from HOME to GOAL is clear in your cell (watch preview.gif).
  * Run the --dry-run and URSim steps first.
"""
import argparse
import sys
import time

import numpy as np
import rtde_control
import rtde_receive

import policy

p = argparse.ArgumentParser()
p.add_argument("--ip", required=True, help="robot or URSim IP")
p.add_argument("--robot-hz", type=int, default=125, help="125 for CB3, up to 500 for e-Series")
p.add_argument("--lookahead", type=float, default=0.1, help="servoJ lookahead_time [0.03, 0.2]")
p.add_argument("--gain", type=float, default=300, help="servoJ gain [100, 2000]")
p.add_argument("--max-seconds", type=float, default=15.0)
p.add_argument("--dry-run", action="store_true", help="only read state and print the first actions")
args = p.parse_args()

if args.robot_hz % policy.POLICY_HZ:
    sys.exit(f"--robot-hz must be a multiple of POLICY_HZ ({policy.POLICY_HZ})")
SUB = args.robot_hz // policy.POLICY_HZ          # servoJ commands per policy step
DT = 1.0 / args.robot_hz
MAX_TRACKING_ERR = 0.15                          # rad: abort if robot lags this far behind


def robot_ok(r):
    return (not r.isProtectiveStopped() and not r.isEmergencyStopped()
            and r.getSafetyMode() == 1)          # 1 = NORMAL


# ---------- 1. Read-only checks ----------
rcv = rtde_receive.RTDEReceiveInterface(args.ip)
q = np.array(rcv.getActualQ())
print("connected. robot mode:", rcv.getRobotMode(), " safety mode:", rcv.getSafetyMode())
print("current q :", np.round(q, 4))
print("TCP pose  :", np.round(rcv.getActualTCPPose(), 4))
print("HOME      :", policy.HOME)
print("GOAL      :", policy.GOAL)
if not robot_ok(rcv):
    sys.exit("Robot is not in a normal safety state - clear stops first.")

if args.dry_run:
    qq = q.copy()
    for k in range(5):
        qq = policy.act(qq)
        print(f"action {k}: {np.round(qq, 4)}")
    print("dry run done - nothing was sent to the robot.")
    sys.exit(0)

ctrl = rtde_control.RTDEControlInterface(args.ip, args.robot_hz)
log = []

try:
    # ---------- 2. Go to the sim start pose with a slow moveJ ----------
    if np.max(np.abs(q - policy.HOME)) > 0.01:
        ans = input(f"Robot is not at HOME. Move there with a slow moveJ? [y/N] ")
        if ans.strip().lower() != "y":
            sys.exit("aborted.")
        ctrl.moveJ(policy.HOME.tolist(), 0.3, 0.3)   # 0.3 rad/s, 0.3 rad/s^2

    input("Ready to run the policy. Press Enter to start (Ctrl+C to abort)...")

    # ---------- 3. Closed-loop policy with servoJ streaming ----------
    prev_target = np.array(rcv.getActualQ())
    t_start = time.time()
    k = 0
    while time.time() - t_start < args.max_seconds:
        q = np.array(rcv.getActualQ())               # observation
        if not robot_ok(rcv):
            print("protective/emergency stop detected - stopping.")
            break
        if np.max(np.abs(q - prev_target)) > MAX_TRACKING_ERR:
            print("tracking error too large - stopping.")
            break

        target = policy.act(q)                       # action
        log.append([k / policy.POLICY_HZ, *q, *target, *rcv.getActualTCPPose()[:3]])

        # interpolate between policy outputs at the robot's control rate
        for i in range(1, SUB + 1):
            t_cycle = ctrl.initPeriod()
            q_cmd = prev_target + (target - prev_target) * i / SUB
            ctrl.servoJ(q_cmd.tolist(), 0.0, 0.0, DT, args.lookahead, args.gain)
            ctrl.waitPeriod(t_cycle)
        prev_target = target
        k += 1

        if policy.reached(q):
            print(f"goal reached after {k / policy.POLICY_HZ:.2f} s")
            break
    else:
        print("time limit reached.")

except KeyboardInterrupt:
    print("interrupted by user.")
finally:
    ctrl.servoStop()
    ctrl.stopScript()
    if log:
        header = "t," + ",".join(f"q{i}" for i in range(6)) + "," + \
                 ",".join(f"target{i}" for i in range(6)) + ",tcp_x,tcp_y,tcp_z"
        np.savetxt("robot_trajectory.csv", np.array(log), delimiter=",", header=header, comments="")
        print("saved robot_trajectory.csv")
    print("final q:", np.round(rcv.getActualQ(), 4))
