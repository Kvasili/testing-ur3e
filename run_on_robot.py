"""
    @Description: Runs the scripted pick-and-place policy (policy.py, unchanged) on the real
                  UR3e with ur_rtde, as an "air" demo: there is no gripper yet, so the arm
                  goes through every move of a scenario (above the cube start, down, up,
                  carry, down at the target, up) with all heights raised by --air-gap, and
                  the gripper steps only print a message.

                  Default = DRY RUN: plans the moves, checks them and prints them in UR Base
                  coordinates (what the pendant shows with Feature = Base). Nothing connects
                  to the robot. Add --execute to move the real arm, or --sim to watch the
                  exact same moves in MuJoCo (the arm without a gripper, same speeds).

                  Safety: every move is checked before anything moves (tool tip at least
                  --min-clearance above the table, within reach, over the table); slow
                  moveL (policy speeds x --speed-scale) plus the pendant speed slider; the
                  robot's own safety limits are checked per pose; stops on protective or
                  emergency stop, on Ctrl+C, and always ends with stopScript().

                  BEFORE --execute: robot in Remote Control mode, speed slider 10-20 %, e-stop
                  in hand, the start and target spots and the path between them clear (the
                  real bench is not empty like the simulation). Until the frame check
                  (calibration/CHECK_FRAMES.md) has measured BASE_YAW, positions on the table
                  can be several cm off: keep the air gap.

    @Usage:  python run_on_robot.py                              # dry run, scenario s1
             mjpython run_on_robot.py --sim                      # same moves in the MuJoCo viewer
             python run_on_robot.py --scenario s3                # dry run, another scenario
             python run_on_robot.py --execute                    # real robot (IP below)
             python run_on_robot.py --execute --tool-length-mm 120   # pointer 120 mm long
             python run_on_robot.py --execute --ip 127.0.0.1    # URSim on this computer
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

from ur3e_bench import scenario
from ur3e_bench import scene
from ur3e_bench.policy import pick_and_place
from ur3e_bench.robot import MujocoRobot, Robot, ur_pose

ROBOT_IP = "192.168.1.142"   # the lab's UR3e (override with --ip, e.g. 127.0.0.1 for URSim)
REACH = (0.15, 0.48)         # m, allowed horizontal distance of the tool tip from the base axis
LOG_DIR = Path(__file__).resolve().parent / "logs"   # robot_run_<scenario>_<time>.csv per run


class PlanRobot(Robot):
    """Stand-in that only records the moves (dry run, and the check before executing)."""

    def __init__(self, object_poses):
        self.objects, self.pos = object_poses, None

    def move_to(self, pos, yaw=0.0, speed=0.15):
        self.pos = np.asarray(pos, float)
        return True

    def open_gripper(self):
        pass

    def close_gripper(self):
        return True

    def get_object_pose(self, name):
        return self.objects[name]

    def tcp_position(self):
        return self.pos


class AirDemo(Robot):
    """Wraps a backend: raises every move by air_gap, refuses unsafe targets, records moves."""

    STEP_NAMES = ["approach", "descend", "lift", "carry", "lower", "retreat"]

    def __init__(self, backend, air_gap, min_clearance, log=print):
        self.b, self.gap, self.min_clear, self.log = backend, air_gap, min_clearance, log
        self.moves = []

    def check(self, pos):
        tab = scene.base_to_table(*pos[:2])
        r = np.hypot(*pos[:2])
        problems = []
        if pos[2] - scene.TABLE_TOP_Z < self.min_clear - 1e-9:
            problems.append(f"tool tip {1000 * (pos[2] - scene.TABLE_TOP_Z):.0f} mm above the table "
                            f"(minimum {1000 * self.min_clear:.0f} mm)")
        if not REACH[0] <= r <= REACH[1]:
            problems.append(f"{r:.2f} m from the base axis (allowed {REACH[0]}-{REACH[1]} m)")
        if not (0 <= tab[0] <= scene.TABLE_SIZE[0] * 100 and 0 <= tab[1] <= scene.TABLE_SIZE[1] * 100):
            problems.append(f"not over the table (table cm {tab[0]:.0f}, {tab[1]:.0f})")
        return problems

    def move_to(self, pos, yaw=0.0, speed=0.15):
        pos = np.asarray(pos, float) + [0, 0, self.gap]
        name = self.STEP_NAMES[len(self.moves)] if len(self.moves) < len(self.STEP_NAMES) else "move"
        problems = self.check(pos)
        if problems:
            self.log(f"    REFUSED {name}: " + "; ".join(problems))
            return False
        ok = self.b.move_to(pos, yaw, speed)
        actual = self.b.actual_pose() if ok and hasattr(self.b, "actual_pose") else None
        self.moves.append({"step": name, "pos": pos, "yaw": yaw, "speed": speed,
                           "pose": ur_pose(pos, yaw), "actual": actual})
        return ok

    def open_gripper(self):
        self.b.open_gripper()

    def close_gripper(self):
        return self.b.close_gripper()

    def get_object_pose(self, name):
        return self.b.get_object_pose(name)

    def tcp_position(self):
        return self.b.tcp_position()


class SimURRobot(MujocoRobot):
    """MuJoCo stand-in for URRobot: same calls, same speeds, arm without a gripper."""

    def __init__(self, model, data, viewer, object_poses, speed_scale):
        super().__init__(model, data, viewer)
        self.objects, self.speed_scale = object_poses, speed_scale

    def move_to(self, pos, yaw=0.0, speed=0.15):
        return super().move_to(pos, yaw, speed * self.speed_scale)

    def open_gripper(self):
        print("    (no gripper mounted: open skipped)")

    def close_gripper(self):
        print("    (no gripper mounted: close skipped)")
        return True

    def get_object_pose(self, name):
        return self.objects[name]

    def actual_pose(self):
        return ur_pose(self.tcp_position(), self.tcp_yaw())


def run_sim(args, sc, cube):
    """Play the air demo in MuJoCo: the arm as it is today (no gripper, optional pointer)."""
    import mujoco
    model = scene.build_model(sc.target_xy, gripper=False, tool_length=args.tool_length_mm / 1000)
    data = mujoco.MjData(model)
    scene.reset(model, data, sc.start_xy, sc.start_yaw)   # arm at the start pose (HOME_Q)

    def demo(viewer):
        sim = SimURRobot(model, data, viewer, cube, args.speed_scale)
        sim.step(int(0.5 / model.opt.timestep))
        run = AirDemo(sim, args.air_gap, args.min_clearance)
        t0 = data.time
        ok = pick_and_place(run, "block", sc.target_xy, scene.BLOCK_HALF, scene.TABLE_TOP_Z)
        print(f"{'finished' if ok else 'STOPPED'}: {data.time - t0:.1f} s of robot time")
        if run.moves:
            save_log(run.moves, f"sim_robot_run_{sc.name}")

    if args.no_viewer:
        demo(None)
        return
    import mujoco.viewer
    from run_experiment import RealTimeViewer
    with mujoco.viewer.launch_passive(model, data) as v:
        v.cam.lookat[:] = [0.2, -0.05, 0.1]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.3, 25, -25
        demo(RealTimeViewer(v, model))
        print("Done. Close the viewer to exit.")
        while v.is_running():
            time.sleep(0.05)


def print_plan(moves, speed_scale):
    print(f"\n{'step':<9}{'table x, y (cm)':>17}{'hole':>12}{'height (mm)':>13}   "
          f"{'UR Base X, Y, Z (mm)':>24}   {'Rx, Ry, Rz (rad)':>22}{'speed (mm/s)':>14}")
    for m in moves:
        t = scene.base_to_table(*m["pos"][:2])
        p = m["pose"]
        h = scene.table_to_hole(*t)
        print(f"{m['step']:<9}{t[0]:>9.1f},{t[1]:>6.1f}{h[0]:>6.1f},{h[1]:>5.1f}"
              f"{1000 * (m['pos'][2] - scene.TABLE_TOP_Z):>13.0f}   "
              f"{1000 * p[0]:>8.1f},{1000 * p[1]:>7.1f},{1000 * p[2]:>7.1f}   "
              f"{p[3]:>7.3f},{p[4]:>6.3f},{p[5]:>6.3f}{1000 * m['speed'] * speed_scale:>12.0f}")


def save_log(moves, name):
    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "planned_x", "planned_y", "planned_z", "planned_rx", "planned_ry",
                    "planned_rz", "actual_x", "actual_y", "actual_z", "error_mm"])
        for m in moves:
            a = m["actual"] or [np.nan] * 6
            err = 1000 * np.linalg.norm(np.array(a[:3]) - m["pose"][:3]) if m["actual"] else np.nan
            w.writerow([m["step"], *np.round(m["pose"], 5), *np.round(a[:3], 5), round(err, 2)])
    print(f"saved logs/{path.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", default=ROBOT_IP, help=f"robot or URSim IP (default {ROBOT_IP})")
    ap.add_argument("--scenario", default="s1", help="scenario name or prefix (default s1)")
    ap.add_argument("--execute", action="store_true", help="move the real robot (default: dry run)")
    ap.add_argument("--sim", action="store_true",
                    help="play the same moves in MuJoCo instead (viewer; needs mjpython on macOS)")
    ap.add_argument("--no-viewer", action="store_true", help="with --sim: run headless")
    ap.add_argument("--tool-length-mm", type=float, default=0.0,
                    help="length of the pointer/tool on the flange (0 = bare flange)")
    ap.add_argument("--air-gap", type=float, default=0.05,
                    help="m added to every height: the tip stays this far above the grasp heights")
    ap.add_argument("--min-clearance", type=float, default=0.03,
                    help="m, lowest allowed tool tip height above the table")
    ap.add_argument("--speed-scale", type=float, default=0.25,
                    help="scales the policy speeds (0.20 / 0.06 m/s); the pendant slider applies too")
    args = ap.parse_args()

    sc = scenario.load(args.scenario)
    cube = {"block": (np.array([*sc.start_xy, scene.TABLE_TOP_Z + scene.BLOCK_HALF]), sc.start_yaw)}
    print(f"Scenario {sc.name}: start {sc.start_cm} cm -> target {sc.target_cm} cm on the table")
    print(f"Air demo: heights raised by {args.air_gap * 1000:.0f} mm, tool tip never below "
          f"{args.min_clearance * 1000:.0f} mm, tool length {args.tool_length_mm:.0f} mm")
    if scene.BASE_YAW == 0.0:
        print("NOTE: BASE_YAW is still the unverified 0 deg. Positions on the table can be several "
              "cm off until the frame check is done (calibration/CHECK_FRAMES.md).")

    # 1. Plan and check every move without touching the robot.
    plan = AirDemo(PlanRobot(cube), args.air_gap, args.min_clearance)
    if not pick_and_place(plan, "block", sc.target_xy, scene.BLOCK_HALF, scene.TABLE_TOP_Z,
                          log=lambda *a: None):
        sys.exit("The plan breaks a safety check (see above). Nothing was sent to the robot.")
    print_plan(plan.moves, args.speed_scale)
    print("\nCompare a few of these with the pendant (Move tab, Feature = Base) before executing.")
    if args.sim:
        print("\nSIMULATION: the same moves in MuJoCo, arm without a gripper, robot speeds.")
        run_sim(args, sc, cube)
        return
    if not args.execute:
        print("DRY RUN: nothing was sent to the robot. Add --execute to run it.")
        return

    # 2. Real robot.
    from ur3e_bench.robot import URRobot
    print(f"\nConnecting to {args.ip} ...")
    ur = URRobot(args.ip, cube, tool_length=args.tool_length_mm / 1000, speed_scale=args.speed_scale)
    run = AirDemo(ur, args.air_gap, args.min_clearance)
    try:
        if not ur.ok():
            sys.exit("Robot is not in normal safety mode - clear stops first.")
        print("current TCP pose (UR Base):", np.round(ur.actual_pose(), 4))
        home = list(scene.HOME_Q)
        print("start pose (joints, deg):", np.round(np.degrees(home), 1))
        if input("Move to the start pose with a slow moveJ? [y/N] ").strip().lower() != "y":
            sys.exit("aborted.")
        if not ur.move_joints(home):
            sys.exit("moveJ to the start pose failed.")
        input("Ready to run the air demo. Press Enter to start (Ctrl+C to stop)...")
        t0 = time.time()
        ok = pick_and_place(run, "block", sc.target_xy, scene.BLOCK_HALF, scene.TABLE_TOP_Z)
        print(f"{'finished' if ok else 'STOPPED'} after {time.time() - t0:.1f} s")
    except KeyboardInterrupt:
        print("interrupted - stopping the arm.")
        ur.stop()
    finally:
        ur.close()
        if run.moves:
            save_log(run.moves, f"robot_run_{sc.name}")


if __name__ == "__main__":
    main()
