"""
    @Description: Chained MuJoCo demo of the two parametric policies, simulation only. In
                  one session the arm visits points with move_to_xyz() (random reachable
                  points, or the ones given with --goto), then return_to_origin() brings it
                  back to the start pose from wherever the last move left it. There's no
                  --from: the return reads the arm's simulated state, as it reads the real
                  robot's state with return_to_origin.py --execute.

                  Before every move the same checks as move_to_xyz.py / return_to_origin.py
                  run from the arm's current joint state (reach, IK along the path, elbow
                  away from straight, joint turns, table clearance). A point that fails is
                  skipped and the reason printed.

                  Markers: red spheres = the points (with a disc on the table below each),
                  green sphere = the origin. Speeds are the robot's (--speed-scale 0.25).

    @Usage:  mjpython chain_demo.py                                 # 3 random points, then home
             mjpython chain_demo.py --random 5 --seed 2              # 5 other random points
             mjpython chain_demo.py --goto 43.75 51.25 60 --goto 18.75 41.25 80
             python chain_demo.py --no-viewer                        # headless
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # repo root: ur3e_bench and the scripts

import argparse
import time

import mujoco
import numpy as np

from move_to_xyz import PARK_CM, GotoGuard, check_reachable
from return_to_origin import ORIGIN_Q, TRAVEL_Z, ReturnGuard, SimReturnRobot, check_return
from run_on_robot import save_log
from ur3e_bench import scenario
from ur3e_bench import scene
from ur3e_bench.policy import APPROACH_HEIGHT, move_to_xyz, return_to_origin
from ur3e_bench.robot import Kinematics

MIN_Z_MM = 50.0            # as move_to_xyz.py --min-z-mm
RANDOM_Z_MM = (60.0, 150.0)
MIN_SPACING = 0.10         # m between random points, so the moves are visible
HOLD_S = 1.0               # s pause at each point


def target_of(pt):
    x_cm, y_cm, z_mm = pt
    return np.array([*scene.table_to_base(x_cm, y_cm), z_mm / 1000])


def travel_of(target):
    return max(scene.TABLE_TOP_Z + APPROACH_HEIGHT, target[2])


def goto_check(model, q_now, pt):
    """move_to_xyz.py's checks, from joint pose q_now. Returns (problems, joints at the point)."""
    problems = []
    try:
        scenario.check_position("point", pt[:2])
    except ValueError as e:
        problems.append(str(e))
    if pt[2] < MIN_Z_MM:
        problems.append(f"Z {pt[2]:.0f} mm is below the minimum {MIN_Z_MM:.0f} mm")
    if problems:
        return problems, None
    target = target_of(pt)
    return check_reachable(model, target, 0.0, travel_of(target), q_start=q_now)


def random_points(model, n, rng):
    """n points (table cm, pendant Z mm), spaced out, each reachable from the previous one
    (a straight 'across' move can't pass close to the base column), and the last one able
    to return to the origin."""
    args = argparse.Namespace(max_turn_deg=180.0)
    pts, q_prev, tries = [], ORIGIN_Q, 0
    while len(pts) < n and tries < 2000:
        tries += 1
        r = rng.uniform(scenario.REACH_MIN + 0.03, scenario.REACH_MAX - 0.02)
        th = rng.uniform(-np.pi, np.pi)
        x_cm, y_cm = scene.base_to_table(r * np.cos(th), r * np.sin(th))
        pt = (round(float(x_cm), 2), round(float(y_cm), 2), round(float(rng.uniform(*RANDOM_Z_MM))))
        if any(np.linalg.norm(target_of(pt)[:2] - target_of(p)[:2]) < MIN_SPACING for p in pts):
            continue
        problems, q = goto_check(model, q_prev, pt)
        if problems:
            continue
        if len(pts) == n - 1 and check_return(model, q, args, log_q=False):
            continue
        pts.append(pt)
        q_prev = q
    return pts


def build(points, tool_length):
    spec = scene.build_spec(place_xy=None, block_xy=scene.table_to_base(*PARK_CM), gripper=False,
                            tool_length=tool_length)
    for pt in points:
        t = target_of(pt)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.012, 0, 0], pos=list(t),
                                rgba=[0.85, 0.15, 0.15, 0.6], contype=0, conaffinity=0, group=2)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.015, 0.0008, 0],
                                pos=[t[0], t[1], scene.TABLE_TOP_Z + 0.0008],
                                rgba=[0.85, 0.15, 0.15, 0.9], contype=0, conaffinity=0, group=2)
    model = spec.compile()
    origin = Kinematics(model).fk(ORIGIN_Q)[0]
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0, 0], pos=list(origin),
                            rgba=[0.1, 0.75, 0.2, 0.6], contype=0, conaffinity=0, group=2)
    return spec.compile(), origin


def run(args, points, viewer_cls=None):
    model, origin = build(points, args.tool_length_mm / 1000)
    data = mujoco.MjData(model)
    scene.reset(model, data, scene.table_to_base(*PARK_CM), 0.0)       # arm at the start pose
    result = {}

    def go(viewer):
        sim = SimReturnRobot(model, data, viewer, {}, args.speed_scale)
        sim.step(int(0.5 / model.opt.timestep))
        log_moves, visited = [], 0
        for i, pt in enumerate(points, 1):
            q_now = data.qpos[sim.kin.qadr].copy()
            h = scene.table_to_hole(*pt[:2])
            print(f"\nPoint {i}: table ({pt[0]:g}, {pt[1]:g}) cm (hole {h[0]:.1f}, {h[1]:.1f}), "
                  f"pendant Z {pt[2]:g} mm")
            problems, _ = goto_check(model, q_now, pt)
            if problems:
                print("  skipped, not reachable/safe from here:", "; ".join(problems))
                continue
            target = target_of(pt)
            guard = GotoGuard(sim, MIN_Z_MM / 1000, 0.03)
            ok = move_to_xyz(guard, target, 0.0, travel_of(target), scene.TABLE_TOP_Z)
            miss = 1000 * np.linalg.norm(sim.tcp_position() - target)
            print(f"  {'reached' if ok else 'STOPPED'}, tool {miss:.2f} mm from the point")
            for m in guard.moves:
                m["step"] = f"p{i}_{m['step']}"
            log_moves += guard.moves
            if not ok:
                break
            visited += 1
            sim.step(int(HOLD_S / model.opt.timestep))

        here = scene.base_to_table(*sim.tcp_position()[:2])
        print(f"\nReturn to origin from where the arm is now: table ({here[0]:.1f}, {here[1]:.1f}) cm, "
              f"pendant Z {1000 * sim.tcp_position()[2]:.0f} mm")
        problems = check_return(model, data.qpos[sim.kin.qadr].copy(), args)
        if problems:
            print("  can't return safely:", "; ".join(problems))
            ok = False
        else:
            guard = ReturnGuard(sim, (origin, 0.0))
            ok = return_to_origin(guard, ORIGIN_Q, TRAVEL_Z)
            log_moves += guard.moves
        q_err = np.degrees(np.abs(data.qpos[sim.kin.qadr] - ORIGIN_Q)).max()
        print(f"\n{'Back at the origin' if ok else 'NOT back at the origin'}: joints within "
              f"{q_err:.2f} deg; {visited}/{len(points)} points visited, {data.time:.0f} s of robot time")
        result.update(ok=ok, visited=visited, q_err=q_err)
        if log_moves:
            save_log(log_moves, "sim_robot_run_chain")

    if viewer_cls is None:
        go(None)
    else:
        from mujoco import viewer as mj_viewer
        with mj_viewer.launch_passive(model, data) as v:
            v.cam.lookat[:] = [0.15, 0.0, 0.1]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.5, 25, -30
            go(viewer_cls(v, model))
            print("Done. Close the viewer to exit.")
            while v.is_running():
                time.sleep(0.05)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goto", type=float, nargs=3, action="append", metavar=("X_CM", "Y_CM", "Z_MM"),
                    help="a point to visit (table cm, pendant Z mm); repeat for several")
    ap.add_argument("--random", type=int, default=3, help="without --goto: this many random points")
    ap.add_argument("--seed", type=int, default=0, help="random seed for the points")
    ap.add_argument("--no-viewer", action="store_true", help="run headless")
    ap.add_argument("--tool-length-mm", type=float, default=0.0, help="tool on the flange (0 = flange)")
    ap.add_argument("--max-turn-deg", type=float, default=180.0,
                    help="largest allowed joint rotation in the return's joint move")
    ap.add_argument("--speed-scale", type=float, default=0.25,
                    help="scales the policy speeds as on the robot (0.25); raise it to watch faster")
    args = ap.parse_args()

    if args.goto:
        points = [tuple(p) for p in args.goto]
    else:
        model, _ = build([], args.tool_length_mm / 1000)
        points = random_points(model, args.random, np.random.default_rng(args.seed))
    print("Points (table cm x, y; pendant Z mm):", points)
    if args.no_viewer:
        run(args, points)
    else:
        from run_experiment import RealTimeViewer
        run(args, points, RealTimeViewer)


if __name__ == "__main__":
    main()
