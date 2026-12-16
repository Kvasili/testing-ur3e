"""
    @Description: UR3e pick-and-place on the simulated (empty) lab table.
                  Runs N trials of a scenario (scenarios/*.json, table-frame cm) with
                  either policy and reports success rate and placement error:
                    --policy scripted  the primitive-based policy in policy.py (default)
                    --policy learned   the neural network trained by train_policy.py
                  With --randomize the cube start (+-2 cm) and yaw (+-20 deg) are
                  perturbed each trial. Success = cube resting on the table within 1.5 cm
                  of the target (and, for the learned policy, released with the gripper
                  clear of it).

    @Usage:  mjpython run_experiment.py                         # 1 trial, viewer, scripted
             mjpython run_experiment.py --policy learned --scenario s2
             python run_experiment.py --no-viewer --trials 20 --randomize --policy learned
             python run_experiment.py --list-scenarios
             python run_experiment.py --render bench.png       # picture of the scene
"""

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from ur3e_bench import scenario
from ur3e_bench import scene
from ur3e_bench.policy import pick_and_place
from ur3e_bench.robot import MujocoRobot

SUCCESS_TOL = 0.015   # m, same as env.SUCCESS_TOL
SCENARIO = "s1_right_to_left"  # default: a name in scenarios/, a unique prefix, or a .json path
WEIGHTS = Path(__file__).resolve().parent / "learning" / "policies" / "ur3e_pick_place.npz"


class RealTimeViewer:
    """Wraps the passive viewer so sync() also throttles to wall-clock time."""

    def __init__(self, viewer, model):
        self.v, self.dt, self.t0 = viewer, model.opt.timestep, None

    def is_running(self):
        return self.v.is_running()

    def sync(self):
        now = time.perf_counter()
        if self.t0 is not None and now - self.t0 < self.dt:
            time.sleep(self.dt - (now - self.t0))
        self.t0 = time.perf_counter()
        self.v.sync()


def perturb(sc, rng, randomize):
    xy, yaw = sc.start_xy.copy(), sc.start_yaw
    if randomize:
        xy += rng.uniform(-0.02, 0.02, 2)
        yaw += rng.uniform(-np.radians(20), np.radians(20))
    return xy, yaw


def scripted_trial(model, data, viewer, rng, randomize, sc) -> dict:
    xy, yaw = perturb(sc, rng, randomize)
    scene.reset(model, data, xy, yaw)
    robot = MujocoRobot(model, data, viewer)
    robot.step(int(0.3 / model.opt.timestep))  # let the block settle
    completed = pick_and_place(robot, "block", sc.target_xy, scene.BLOCK_HALF, scene.TABLE_TOP_Z)
    robot.step(int(0.5 / model.opt.timestep))
    final = data.body("block").xpos.copy()
    err = float(np.linalg.norm(final[:2] - sc.target_xy))
    on_table = abs(final[2] - (scene.TABLE_TOP_Z + scene.BLOCK_HALF)) < 0.005
    return {"start": xy, "yaw": yaw, "err": err, "steps": None,
            "success": completed and on_table and err < SUCCESS_TOL}


def learned_trial(env, net, seed) -> dict:
    from learning.env import features
    obs, _ = env.reset(seed=seed)
    start = env.data.body("block").xpos[:2].copy()
    w, x, y, z = env.data.body("block").xquat
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    while True:
        if env.viewer is not None and not env.viewer.is_running():
            break
        obs, _, term, trunc, info = env.step(net(features(obs)))
        if term or trunc:
            break
    return {"start": start, "yaw": yaw, "err": env.placement_error(), "steps": env.steps,
            "success": bool(term)}


def render(path: str, sc) -> None:
    model = scene.build_model(sc.target_xy)
    data = mujoco.MjData(model)
    scene.reset(model, data, sc.start_xy, sc.start_yaw)
    r = mujoco.Renderer(model, 900, 1200)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.25, 0.0, 0.08]  # roughly where the lab photos were taken from
    cam.distance, cam.azimuth, cam.elevation = 1.3, 25, -28
    r.update_scene(data, cam)
    import PIL.Image
    PIL.Image.fromarray(r.render()).save(path)
    print(f"Wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=["scripted", "learned"], default="scripted")
    ap.add_argument("--weights", default=str(WEIGHTS), help="learned policy file (.npz)")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--randomize", action="store_true")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scenario", default=SCENARIO,
                    help=f"scenario name, unique prefix or .json path (default: {SCENARIO})")
    ap.add_argument("--list-scenarios", action="store_true", help="list scenarios and exit")
    ap.add_argument("--render", metavar="PNG", help="save a picture of the scene and exit")
    args = ap.parse_args()

    if args.list_scenarios:
        for name in scenario.available():
            sc = scenario.load(name)
            print(f"{name:<22} start {sc.start_cm} cm, yaw {sc.start_yaw_deg:g} deg -> "
                  f"target {sc.target_cm} cm   {sc.description}")
        return

    sc = scenario.load(args.scenario)
    if args.render:
        render(args.render, sc)
        return
    print(f"Scenario {sc.name}: {sc.description}")
    print(f"  start  {sc.start_cm} cm on the table = {np.round(sc.start_xy, 3)} m in the work frame,"
          f" yaw {sc.start_yaw_deg:g} deg")
    print(f"  target {sc.target_cm} cm on the table = {np.round(sc.target_xy, 3)} m in the work frame")
    print(f"  policy: {args.policy}")

    if args.policy == "learned":
        from learning.env import PickPlaceEnv
        from learning.mlp import MLP
        if not Path(args.weights).exists():
            raise SystemExit(f"No trained policy at {args.weights}. Run: python learning/train_policy.py")
        net = MLP.load(args.weights)
        print(f"  weights: {args.weights} (trained on {', '.join(net.meta.get('scenarios', []))})")
        env = PickPlaceEnv([sc.name], randomize=args.randomize)
        model, data = env.model, env.data
    else:
        model = scene.build_model(sc.target_xy)
        data = mujoco.MjData(model)
    rng = np.random.default_rng(args.seed)
    results = []

    def trials(viewer):
        for i in range(args.trials):
            if viewer is not None and not viewer.is_running():
                break
            print(f"Trial {i + 1}/{args.trials}")
            if args.policy == "learned":
                env.viewer = viewer
                r = learned_trial(env, net, args.seed * 1000 + i)
            else:
                r = scripted_trial(model, data, viewer, rng, args.randomize, sc)
            print(f"  -> {'SUCCESS' if r['success'] else 'FAIL'}, placement error {r['err'] * 1e3:.1f} mm")
            results.append(r)

    if args.no_viewer:
        trials(None)
    else:
        scene.reset(model, data, sc.start_xy, sc.start_yaw)
        with mujoco.viewer.launch_passive(model, data) as v:
            trials(RealTimeViewer(v, model))
            print("Done. Close the viewer to exit.")
            while v.is_running():
                time.sleep(0.05)

    if results:
        ok = [r for r in results if r["success"]]
        errs = np.array([r["err"] for r in results]) * 1e3
        print(f"\n{'#':<4}{'start x,y (m)':<18}{'yaw (deg)':>10}{'error (mm)':>12}  result")
        for i, r in enumerate(results, 1):
            print(f"{i:<4}{r['start'][0]:+.3f}, {r['start'][1]:+.3f}{'':<4}{np.degrees(r['yaw']):>10.1f}"
                  f"{r['err'] * 1e3:>12.1f}  {'ok' if r['success'] else 'FAIL'}")
        print(f"\nSuccess rate: {len(ok)}/{len(results)}   "
              f"placement error mean {errs.mean():.1f} mm, max {errs.max():.1f} mm")


if __name__ == "__main__":
    main()
