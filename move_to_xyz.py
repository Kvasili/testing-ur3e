"""
    @Description: Parametric move: takes the tool to one point given on the command line,
                  in MuJoCo or on the real UR3e, with move_to_xyz() from policy.py (up to
                  the travel height, across, down; tool pointing straight down).

                  The path starts at the start pose (pendant Z 280 mm) and travels at
                  that height, or at 190 mm or the target Z if the tool starts lower.

                  The point: x, y in cm on the bench (TABLE frame: from the near-right
                  corner, x away from the robot, y to its left, as in the scenarios and
                  calibration/frame_map.pdf), and Z in mm exactly as the teach pendant shows
                  it (UR Base frame, Feature = Base). There is no air gap: Z is what you give.

                  Before anything runs, in sim or on the robot, the point is checked:
                    1. geometry: over the table, within the 0.19-0.46 m top-down reach,
                       Z at least --min-z-mm, tool tip at least --min-clearance above the table;
                    2. reachability: inverse kinematics from the start pose (HOME_Q) along the
                       whole path, every 5 mm: each sample reached within 1 mm, the elbow at
                       least 30 deg from straight (no singularity), no joint jumps > 10 deg;
                    3. with --execute, after connecting: the robot's own safety limits for
                       every pose, and the robot in normal safety mode.
                  If any check fails it says why and nothing moves.

                  Default = DRY RUN: checks and prints the moves (compare with the pendant).
                  --sim plays them in MuJoCo; --execute drives the real arm (same flow as
                  run_on_robot.py: slow moveJ to the start pose after confirmation, Enter
                  to start, Ctrl+C stops). Every run is logged in logs/.

                  BEFORE --execute: Remote Control mode, speed slider 10-20 %, e-stop in hand,
                  the path clear. The table height is not calibrated yet (about +-1 cm), so
                  keep Z at or above the 53 mm used at P1-P5 with the pin on the flange.

    @Usage:  python move_to_xyz.py 43.75 51.25 60                 # dry run: P4 = hole (17, 20)
             mjpython move_to_xyz.py 43.75 51.25 60 --sim         # watch it in MuJoCo
             python move_to_xyz.py 43.75 51.25 60 --sim --no-viewer
             python move_to_xyz.py 43.75 51.25 60 --execute       # real robot (IP below)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # repo root: ur3e_bench, run_on_robot

import argparse
import time

import numpy as np

from run_on_robot import ROBOT_IP, AirDemo, PlanRobot, SimURRobot, print_plan, save_log
from ur3e_bench import scenario
from ur3e_bench import scene
from ur3e_bench.policy import APPROACH_HEIGHT, move_to_xyz
from ur3e_bench.robot import Kinematics

PARK_CM = (10.0, 10.0)     # table cm: the sim cube is parked here, out of reach and out of the way
IK_STEP = 0.005            # m between reachability samples along the path
IK_TOL = 1e-3              # m, largest allowed IK position error
MIN_ELBOW_DEG = 30.0       # elbow at least this far from straight (straight-arm singularity)
MAX_JUMP_DEG = 10.0        # largest joint change between neighbouring samples


class GotoGuard(AirDemo):
    """The run_on_robot.py safety wrapper without an air gap, plus a minimum Z."""

    STEP_NAMES = ["up", "across", "down"]

    def __init__(self, backend, min_z, min_clearance, log=print):
        super().__init__(backend, 0.0, min_clearance, log)
        self.min_z = min_z

    def check(self, pos):
        problems = super().check(pos)
        if pos[2] < self.min_z - 1e-9:
            problems.append(f"Z {1000 * pos[2]:.1f} mm is below the minimum {1000 * self.min_z:.0f} mm")
        return problems


def path_samples(start, target, travel_z):
    """The up / across / down path of move_to_xyz, sampled every IK_STEP."""
    travel_z = max(travel_z, start[2])          # as move_to_xyz: never down before the target
    corners = [np.asarray(start, float), np.array([start[0], start[1], travel_z]),
               np.array([target[0], target[1], travel_z]), np.asarray(target, float)]
    names = ["up", "across", "down"]
    for name, a, b in zip(names, corners[:-1], corners[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / IK_STEP)))
        for k in range(1, n + 1):
            yield name, a + (b - a) * k / n


def check_reachable(model, target, yaw, travel_z, q_start=None):
    """IK along the whole path from q_start (default HOME_Q, where every run starts).
    Returns (problems, joint angles at the target)."""
    kin = Kinematics(model)
    q = np.array(scene.HOME_Q if q_start is None else q_start, float)
    start, _ = kin.fk(q)
    problems = []
    for name, p in path_samples(start, target, travel_z):
        q_new, err = kin.solve(p, yaw, q)
        where = f"{name} at UR Base Z {1000 * p[2]:.0f} mm"
        if err > IK_TOL:
            problems.append(f"{where}: out of reach (IK misses by {1000 * err:.1f} mm)")
            break
        if abs(np.degrees(q_new[2])) < MIN_ELBOW_DEG:
            problems.append(f"{where}: elbow {np.degrees(q_new[2]):.0f} deg, too close to straight "
                            f"(minimum {MIN_ELBOW_DEG:.0f} deg)")
            break
        jump = np.degrees(np.abs(q_new - q)).max()
        if jump > MAX_JUMP_DEG:
            problems.append(f"{where}: a joint jumps {jump:.0f} deg between two path samples")
            break
        q = q_new
    return problems, q


def home_tcp(model):
    return Kinematics(model).fk(np.array(scene.HOME_Q, float))[0]


def plan_and_check(args):
    """All checks; exits with the reasons if the point can't be reached safely."""
    target = np.array([*scene.table_to_base(args.x_cm, args.y_cm), args.z_mm / 1000])
    yaw = np.radians(args.yaw_deg)
    travel_z = max(scene.TABLE_TOP_Z + APPROACH_HEIGHT, target[2])
    model = scene.build_model(place_xy=target[:2], block_xy=scene.table_to_base(*PARK_CM),
                              gripper=False, tool_length=args.tool_length_mm / 1000)

    problems = []
    try:
        scenario.check_position("target", (args.x_cm, args.y_cm))
    except ValueError as e:
        problems.append(str(e))
    refusals = []
    plan_robot = PlanRobot({})
    plan_robot.pos = home_tcp(model)
    plan = GotoGuard(plan_robot, args.min_z_mm / 1000, args.min_clearance, log=refusals.append)
    move_to_xyz(plan, target, yaw, travel_z, scene.TABLE_TOP_Z, log=lambda *a: None)
    problems += [r.strip() for r in refusals]
    if not problems:
        ik_problems, q_target = check_reachable(model, target, yaw, travel_z)
        problems += ik_problems
    if problems:
        print("NOT REACHABLE / NOT SAFE:")
        for p in problems:
            print("  -", p)
        sys.exit("Nothing was sent to the robot.")
    print("Reachability check passed (IK along the whole path, elbow away from straight).")
    print("Joint angles at the target (deg, as on the pendant):",
          np.round(np.degrees(q_target), 2))
    print_plan(plan.moves, args.speed_scale)
    return model, target, yaw, travel_z, plan


def run_sim(args, model, target, yaw, travel_z):
    import mujoco
    data = mujoco.MjData(model)
    scene.reset(model, data, scene.table_to_base(*PARK_CM), 0.0)   # arm at HOME_Q

    def go(viewer):
        sim = SimURRobot(model, data, viewer, {}, args.speed_scale)
        sim.step(int(0.5 / model.opt.timestep))
        run = GotoGuard(sim, args.min_z_mm / 1000, args.min_clearance)
        t0 = data.time
        ok = move_to_xyz(run, target, yaw, travel_z, scene.TABLE_TOP_Z)
        miss = 1000 * np.linalg.norm(sim.tcp_position() - target)
        print(f"{'finished' if ok else 'STOPPED'}: {data.time - t0:.1f} s of robot time, "
              f"tool {miss:.2f} mm from the target")
        if run.moves:
            save_log(run.moves, "sim_robot_run_goto")

    if args.no_viewer:
        go(None)
        return
    import mujoco.viewer
    from run_experiment import RealTimeViewer
    with mujoco.viewer.launch_passive(model, data) as v:
        v.cam.lookat[:] = [0.2, -0.05, 0.1]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.3, 25, -25
        go(RealTimeViewer(v, model))
        print("Done. Close the viewer to exit.")
        while v.is_running():
            time.sleep(0.05)


def run_robot(args, target, yaw, travel_z, plan):
    from ur3e_bench.robot import URRobot
    print(f"\nConnecting to {args.ip} ...")
    ur = URRobot(args.ip, {}, tool_length=args.tool_length_mm / 1000, speed_scale=args.speed_scale)
    run = GotoGuard(ur, args.min_z_mm / 1000, args.min_clearance)
    try:
        if not ur.ok():
            sys.exit("Robot is not in normal safety mode - clear stops first.")
        outside = [m["step"] for m in plan.moves if not ur.ctrl.isPoseWithinSafetyLimits(m["pose"])]
        if outside:
            sys.exit(f"The robot's safety limits reject: {', '.join(outside)}. Nothing moved.")
        print("Robot safety limits: all poses OK.")
        print("current TCP pose (UR Base):", np.round(ur.actual_pose(), 4))
        home = list(scene.HOME_Q)
        print("start pose (joints, deg):", np.round(np.degrees(home), 1))
        if input("Move to the start pose with a slow moveJ? [y/N] ").strip().lower() != "y":
            sys.exit("aborted.")
        if not ur.move_joints(home):
            sys.exit("moveJ to the start pose failed.")
        input("Ready. Press Enter to move to the point (Ctrl+C to stop)...")
        t0 = time.time()
        ok = move_to_xyz(run, target, yaw, travel_z, scene.TABLE_TOP_Z)
        print(f"{'finished' if ok else 'STOPPED'} after {time.time() - t0:.1f} s")
    except KeyboardInterrupt:
        print("interrupted - stopping the arm.")
        ur.stop()
    finally:
        ur.close()
        if run.moves:
            save_log(run.moves, "robot_run_goto")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("x_cm", type=float, help="table x: cm from the NEAR edge (away from the robot)")
    ap.add_argument("y_cm", type=float, help="table y: cm from the RIGHT edge (to the robot's left)")
    ap.add_argument("z_mm", type=float, help="Z in mm as on the pendant (UR Base frame)")
    ap.add_argument("--sim", action="store_true", help="play the move in MuJoCo (viewer needs mjpython)")
    ap.add_argument("--no-viewer", action="store_true", help="with --sim: run headless")
    ap.add_argument("--execute", action="store_true", help="move the real robot (default: dry run)")
    ap.add_argument("--ip", default=ROBOT_IP, help=f"robot or URSim IP (default {ROBOT_IP})")
    ap.add_argument("--tool-length-mm", type=float, default=0.0,
                    help="tool on the flange (0 = Z is the flange, as in the calibration readings)")
    ap.add_argument("--yaw-deg", type=float, default=0.0, help="tool rotation about the vertical")
    ap.add_argument("--min-z-mm", type=float, default=50.0,
                    help="lowest allowed Z (default 50 mm; P1-P5 were reached at 53 mm with the pin on)")
    ap.add_argument("--min-clearance", type=float, default=0.03,
                    help="m, lowest allowed tool tip height above the (estimated) table top")
    ap.add_argument("--speed-scale", type=float, default=0.25,
                    help="scales the policy speeds (0.20 / 0.06 m/s); the pendant slider applies too")
    args = ap.parse_args()

    h = scene.table_to_hole(args.x_cm, args.y_cm)
    print(f"Target: table ({args.x_cm:g}, {args.y_cm:g}) cm (hole {h[0]:.1f}, {h[1]:.1f}), "
          f"pendant Z {args.z_mm:g} mm, tool length {args.tool_length_mm:g} mm")
    model, target, yaw, travel_z, plan = plan_and_check(args)
    if args.sim:
        print("\nSIMULATION: the same moves in MuJoCo, arm without a gripper, robot speeds.")
        run_sim(args, model, target, yaw, travel_z)
        return
    if not args.execute:
        print("\nDRY RUN: nothing was sent to the robot. Add --sim to watch it, --execute to run it.")
        return
    run_robot(args, target, yaw, travel_z, plan)


if __name__ == "__main__":
    main()
