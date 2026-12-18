"""
    @Description: return_to_origin(): brings the arm back to the origin from wherever it is,
                  in MuJoCo or on the real UR3e. The origin is the start pose every run uses
                  (scene.HOME_Q): tool pointing down, flange at pendant X 232.0, Y -92.7,
                  Z 280 mm (with BASE_YAW 21.82 deg; HOME_Q puts the simulated gripper's tip
                  20 cm above the table, so the bare flange is 9 cm higher).

                  The path (policy.return_to_origin): rise straight up to at least the
                  travel height (pendant Z 190 mm) keeping the tool's yaw, then one joint move (moveJ) to
                  the origin's joint angles, so every joint ends in the same place each time.

                  Where the arm is: with --execute, read from the robot (joint angles and
                  tool pose). Without it (dry run, --sim) there is no robot to read, so the
                  arm is assumed to be at --from X_CM Y_CM Z_MM (default: above P4, hole
                  (17, 20), at pendant Z 60 mm), tool pointing down.

                  Checked before anything moves; if a check fails it says why, nothing moves:
                    1. the tool points down (within 5 deg) and the arm is over the table,
                       within reach (the rise is refused otherwise: jog it from the pendant);
                    2. the rise: inverse kinematics every 5 mm, within 1 mm, elbow at least
                       30 deg from straight, no joint jumps;
                    3. the joint move: no joint turns more than --max-turn-deg (default 180,
                       e.g. a wrist that would wind its cables), and the arm stays at least
                       2 cm above the table along the whole move;
                    4. with --execute: the robot's own safety limits for the rise pose and
                       the origin joints, and normal safety mode.

    @Usage:  python return_to_origin.py                              # dry run from above P4
             mjpython return_to_origin.py --sim                      # watch it in MuJoCo
             mjpython return_to_origin.py --sim --from 18.75 41.25 60    # from above P3
             python return_to_origin.py --execute                    # real robot: from where it is
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # repo root: ur3e_bench, run_on_robot

import argparse
import time

import mujoco
import numpy as np

from move_to_xyz import IK_STEP, IK_TOL, MAX_JUMP_DEG, MIN_ELBOW_DEG, PARK_CM, GotoGuard
from run_on_robot import ROBOT_IP, PlanRobot, SimURRobot, print_plan, save_log
from ur3e_bench import scene
from ur3e_bench.policy import APPROACH_HEIGHT, return_to_origin
from ur3e_bench.robot import R_DOWN, Kinematics, URRobot, ur_pose

ORIGIN_Q = np.array(scene.HOME_Q, float)
TRAVEL_Z = scene.TABLE_TOP_Z + APPROACH_HEIGHT    # pendant Z 190 mm
MAX_TILT_DEG = 5.0          # tool must point down within this
MIN_ARM_CLEARANCE = 0.02    # m, lowest arm point above the table during the joint move
JOINT_SPEED = 0.25          # rad/s for the joint move, as run_on_robot.py's move to the start pose


def rotvec_to_matrix(v) -> np.ndarray:
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def tool_yaw_tilt(pose):
    """UR Base pose -> (yaw in the work frame, tilt of the tool axis from straight down), rad."""
    c, s = np.cos(scene.BASE_YAW), np.sin(scene.BASE_YAW)
    M = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ rotvec_to_matrix(pose[3:]) @ R_DOWN.T
    return float(np.arctan2(M[1, 0], M[0, 0])), float(np.arccos(np.clip(M[2, 2], -1, 1)))


class ReturnGuard(GotoGuard):
    """GotoGuard (checks every Cartesian move) plus the joint move, recorded for the log."""

    STEP_NAMES = ["up"]

    def __init__(self, backend, origin_pose, log=print):
        super().__init__(backend, min_z=0.0, min_clearance=0.03, log=log)
        self.origin_pose = origin_pose

    def tcp_yaw(self):
        return self.b.tcp_yaw()

    def move_joints(self, q):
        ok = self.b.move_joints(q)
        actual = self.b.actual_pose() if ok and hasattr(self.b, "actual_pose") else None
        self.moves.append({"step": "home", "pos": self.origin_pose[0], "yaw": 0.0, "speed": 0.0,
                           "pose": ur_pose(*self.origin_pose), "actual": actual})
        return ok


class PlanReturnRobot(PlanRobot):
    def __init__(self, pos, yaw):
        super().__init__({})
        self.pos, self.yaw = np.asarray(pos, float), yaw

    def tcp_yaw(self):
        return self.yaw

    def move_to(self, pos, yaw=0.0, speed=0.15):
        self.yaw = yaw
        return super().move_to(pos, yaw, speed)

    def move_joints(self, q):
        return True


class SimReturnRobot(SimURRobot):
    """SimURRobot plus a joint move like the UR moveJ: all joints start and stop together."""

    def move_joints(self, q, speed=JOINT_SPEED):
        q0 = self.d.qpos[self.kin.qadr].copy()
        dq = np.asarray(q, float) - q0
        duration = max(1.0, 1.5 * np.abs(dq).max() / speed)   # eased: peak speed ~ speed
        n = int(duration / self.m.opt.timestep)
        for i in range(1, n + 1):
            if not self.running():
                return False
            u = i / n
            s, ds = (1 - np.cos(np.pi * u)) / 2, np.pi / 2 * np.sin(np.pi * u) / duration
            self.command(q0 + s * dq, ds * dq)
            self.step()
        self.command(np.asarray(q, float))
        self.step(int(0.3 / self.m.opt.timestep))
        return True


def check_return(model, q_start, args, log_q=True):
    """Checks 1-3 for a return from joint pose q_start. Returns a list of problems."""
    kin = Kinematics(model)
    start, R = kin.fk(q_start)
    M = R @ R_DOWN.T
    tilt = np.degrees(np.arccos(np.clip(M[2, 2], -1, 1)))
    yaw = float(np.arctan2(M[1, 0], M[0, 0]))
    problems = []
    if tilt > MAX_TILT_DEG:
        return [f"the tool is tilted {tilt:.0f} deg from straight down (max {MAX_TILT_DEG:.0f}): "
                f"jog it upright from the pendant first"]
    # 2. the rise, every IK_STEP
    q = np.array(q_start, float)
    top = np.array([start[0], start[1], max(start[2], TRAVEL_Z)])
    n = max(1, int(np.ceil((top[2] - start[2]) / IK_STEP)))
    for k in range(1, n + 1):
        p = start + (top - start) * k / n
        q_new, err = kin.solve(p, yaw, q)
        where = f"rise at UR Base Z {1000 * p[2]:.0f} mm"
        if err > IK_TOL:
            return problems + [f"{where}: out of reach (IK misses by {1000 * err:.1f} mm)"]
        if abs(np.degrees(q_new[2])) < MIN_ELBOW_DEG:
            return problems + [f"{where}: elbow {np.degrees(q_new[2]):.0f} deg, too close to straight"]
        if np.degrees(np.abs(q_new - q)).max() > MAX_JUMP_DEG:
            return problems + [f"{where}: a joint jumps more than {MAX_JUMP_DEG:.0f} deg"]
        q = q_new
    # 3. the joint move from the top of the rise to the origin (linear in joint space)
    turn = np.degrees(np.abs(ORIGIN_Q - q))
    if turn.max() > args.max_turn_deg:
        j = int(turn.argmax())
        problems.append(f"joint {j + 1} ({scene.ARM_JOINTS[j]}) would turn {turn[j]:.0f} deg "
                        f"(max {args.max_turn_deg:.0f}): bring it closer from the pendant first")
    d = mujoco.MjData(model)
    arm_bodies = [model.body(f"{b}_link").id                     # raises if a name is wrong
                  for b in ("elbow", "wrist_1", "wrist_2", "wrist_3")]
    lowest = np.inf
    for u in np.linspace(0, 1, 200):
        d.qpos[kin.qadr] = q + u * (ORIGIN_Q - q)
        mujoco.mj_kinematics(model, d)
        zs = [d.site_xpos[kin.tcp][2]] + [d.xpos[b][2] for b in arm_bodies]
        lowest = min(lowest, min(zs))
    if lowest - scene.TABLE_TOP_Z < MIN_ARM_CLEARANCE:
        problems.append(f"the joint move takes the arm {1000 * (lowest - scene.TABLE_TOP_Z):.0f} mm "
                        f"above the table (min {1000 * MIN_ARM_CLEARANCE:.0f} mm)")
    if log_q:
        print("Joints now (deg):        ", np.round(np.degrees(q_start), 2))
        print("Joints at origin (deg):  ", np.round(np.degrees(ORIGIN_Q), 2),
              f"  largest turn {turn.max():.0f} deg")
    return problems


def start_q_from(model, args):
    """Joint pose of an arm assumed at --from (tool down, yaw 0), solved from the origin."""
    kin = Kinematics(model)
    p = np.array([*scene.table_to_base(*args.from_pt[:2]), args.from_pt[2] / 1000])
    q, err = kin.solve(p, 0.0, ORIGIN_Q)
    if err > IK_TOL:
        sys.exit(f"--from point is out of reach (IK misses by {1000 * err:.1f} mm).")
    return q


def plan_from(model, q_start, args):
    """All checks from joint pose q_start; prints the plan or exits with the reasons."""
    kin = Kinematics(model)
    start, R = kin.fk(q_start)
    yaw = float(np.arctan2(*(R @ R_DOWN.T)[[1, 0], 0]))
    origin_pose = (kin.fk(ORIGIN_Q)[0], 0.0)
    problems = check_return(model, q_start, args)
    refusals = []
    plan = ReturnGuard(PlanReturnRobot(start, yaw), origin_pose, log=refusals.append)
    return_to_origin(plan, ORIGIN_Q, TRAVEL_Z, log=lambda *a: None)
    problems += [r.strip() for r in refusals]
    if problems:
        print("CAN'T RETURN SAFELY:")
        for p in problems:
            print("  -", p)
        sys.exit("Nothing was sent to the robot.")
    print("Return check passed (rise reachable, joint move clear of the table).")
    print_plan(plan.moves, args.speed_scale)
    return plan, origin_pose


def build(args):
    origin_xy = Kinematics(scene.build_model(gripper=False)).fk(ORIGIN_Q)[0][:2]
    return scene.build_model(place_xy=origin_xy, block_xy=scene.table_to_base(*PARK_CM),
                             gripper=False, tool_length=args.tool_length_mm / 1000)


def run_sim(args, model, q_start, origin_pose):
    data = mujoco.MjData(model)
    scene.reset(model, data, scene.table_to_base(*PARK_CM), 0.0, q=q_start)   # arm at --from

    def go(viewer):
        sim = SimReturnRobot(model, data, viewer, {}, args.speed_scale)
        sim.step(int(1.0 / model.opt.timestep))
        run = ReturnGuard(sim, origin_pose)
        t0 = data.time
        ok = return_to_origin(run, ORIGIN_Q, TRAVEL_Z)
        q_err = np.degrees(np.abs(data.qpos[sim.kin.qadr] - ORIGIN_Q)).max()
        print(f"{'finished' if ok else 'STOPPED'}: {data.time - t0:.1f} s of robot time, "
              f"joints within {q_err:.2f} deg of the origin")
        if run.moves:
            save_log(run.moves, "sim_robot_run_return")

    if args.no_viewer:
        go(None)
        return
    from mujoco import viewer as mj_viewer
    from run_experiment import RealTimeViewer
    with mj_viewer.launch_passive(model, data) as v:
        v.cam.lookat[:] = [0.2, -0.05, 0.1]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.3, 25, -25
        go(RealTimeViewer(v, model))
        print("Done. Close the viewer to exit.")
        while v.is_running():
            time.sleep(0.05)


class URReturnRobot(URRobot):
    """URRobot (ur_rtde is imported only when it connects) plus tcp_yaw(); its move_joints()
    is the moveJ that run_on_robot.py already uses to reach the start pose (0.25 rad/s)."""

    def tcp_yaw(self):
        return tool_yaw_tilt(self.rcv.getActualTCPPose())[0]


def run_robot(args, model):
    print(f"\nConnecting to {args.ip} ...")
    ur = URReturnRobot(args.ip, {}, tool_length=args.tool_length_mm / 1000, speed_scale=args.speed_scale)
    run = None
    try:
        if not ur.ok():
            sys.exit("Robot is not in normal safety mode - clear stops first.")
        q_now = np.array(ur.rcv.getActualQ(), float)
        pose_now = ur.actual_pose()
        print("current TCP pose (UR Base):", np.round(pose_now, 4))
        plan, origin_pose = plan_from(model, q_now, args)
        if not all(ur.ctrl.isPoseWithinSafetyLimits(m["pose"]) for m in plan.moves if m["step"] == "up"):
            sys.exit("The robot's safety limits reject the rise. Nothing moved.")
        if not ur.ctrl.isJointsWithinSafetyLimits(list(map(float, ORIGIN_Q))):
            sys.exit("The robot's safety limits reject the origin joints. Nothing moved.")
        print("Robot safety limits: OK.")
        if input("Return to the origin now? [y/N] ").strip().lower() != "y":
            sys.exit("aborted.")
        run = ReturnGuard(ur, origin_pose)
        t0 = time.time()
        ok = return_to_origin(run, ORIGIN_Q, TRAVEL_Z)
        print(f"{'finished' if ok else 'STOPPED'} after {time.time() - t0:.1f} s")
    except KeyboardInterrupt:
        print("interrupted - stopping the arm.")
        ur.stop()
    finally:
        ur.close()
        if run is not None and run.moves:
            save_log(run.moves, "robot_run_return")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="from_pt", type=float, nargs=3, default=[43.75, 51.25, 60.0],
                    metavar=("X_CM", "Y_CM", "Z_MM"),
                    help="dry run / --sim only: where the arm is assumed to be (table cm, pendant Z mm)")
    ap.add_argument("--sim", action="store_true", help="play it in MuJoCo (viewer needs mjpython)")
    ap.add_argument("--no-viewer", action="store_true", help="with --sim: run headless")
    ap.add_argument("--execute", action="store_true", help="move the real robot (default: dry run)")
    ap.add_argument("--ip", default=ROBOT_IP, help=f"robot or URSim IP (default {ROBOT_IP})")
    ap.add_argument("--tool-length-mm", type=float, default=0.0, help="tool on the flange (0 = flange)")
    ap.add_argument("--max-turn-deg", type=float, default=180.0,
                    help="largest allowed rotation of any joint during the joint move")
    ap.add_argument("--speed-scale", type=float, default=0.25,
                    help="scales the rise speed (0.06 m/s); the pendant slider applies too")
    args = ap.parse_args()

    model = build(args)
    origin = Kinematics(model).fk(ORIGIN_Q)[0]
    o = scene.base_to_table(*origin[:2])
    print(f"Origin: table ({o[0]:.1f}, {o[1]:.1f}) cm, pendant X/Y/Z "
          f"{np.round(np.array(ur_pose(origin)[:3]) * 1000, 1)} mm (the start pose of every run)")
    if args.execute:
        run_robot(args, model)
        return
    q_start = start_q_from(model, args)
    print(f"Arm assumed at --from: table ({args.from_pt[0]:g}, {args.from_pt[1]:g}) cm, "
          f"pendant Z {args.from_pt[2]:g} mm, tool pointing down")
    _, origin_pose = plan_from(model, q_start, args)
    if args.sim:
        print("\nSIMULATION: the arm starts at --from and returns to the origin.")
        run_sim(args, model, q_start, origin_pose)
        return
    print("\nDRY RUN: nothing was sent to the robot. Add --sim to watch it, --execute to run it.")


if __name__ == "__main__":
    main()
