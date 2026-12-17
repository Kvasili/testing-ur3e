"""Regression checks for testing-ur3e. Run with: python -m pytest (from the repo root)"""

import mujoco
import numpy as np
import pytest

from ur3e_bench import scenario
from ur3e_bench import scene
from ur3e_bench import ur3e
from learning.env import PickPlaceEnv, expert_action
from ur3e_bench.policy import pick_and_place
from ur3e_bench.robot import Kinematics, MujocoRobot


@pytest.fixture(scope="module")
def model():
    return scene.build_model()


def test_kinematics_match_official_dh():
    pos_err, rot_err = ur3e.check_fk(n=100)
    assert pos_err < 1e-9 and rot_err < 1e-9


def test_home_pose_points_down_in_front(model):
    p, R = Kinematics(model).fk(scene.HOME_Q)
    np.testing.assert_allclose(p, [0.25, 0.0, scene.TABLE_TOP_Z + 0.20], atol=2e-3)
    assert R[2, 2] < -0.999  # TCP z axis points straight down


def test_table_frame_round_trip():
    for xy_cm in [(0, 0), (20, 53), (53, 101)]:
        np.testing.assert_allclose(scene.base_to_table(*scene.table_to_base(*xy_cm)), xy_cm)
    np.testing.assert_allclose(scene.base_to_table(0, 0),
                               [scene.BASE_FROM_NEAR_EDGE * 100, scene.BASE_FROM_RIGHT_EDGE * 100])


def test_all_scenarios_load():
    names = scenario.available()
    assert names
    for n in names:
        scenario.load(n)


def test_table_is_empty(model):
    world_geoms = {model.geom(i).name for i in range(model.ngeom) if model.geom_bodyid[i] == 0}
    assert world_geoms == {"floor", "table", "mount_plate"}  # place_pad only with a target


def test_scenario_rejects_unreachable():
    with pytest.raises(ValueError, match="top-down grasps"):
        scenario.check_position("start", scene.base_to_table(0.60, 0.0))


def test_scripted_policy_places_cube():
    sc = scenario.load("s1")
    m = scene.build_model(sc.target_xy)
    d = mujoco.MjData(m)
    scene.reset(m, d, sc.start_xy, sc.start_yaw)
    robot = MujocoRobot(m, d)
    robot.step(150)
    assert pick_and_place(robot, "block", sc.target_xy, scene.BLOCK_HALF, scene.TABLE_TOP_Z, log=lambda *a: None)
    robot.step(250)
    assert np.linalg.norm(d.body("block").xpos[:2] - sc.target_xy) < 0.01


def test_expert_solves_randomised_episodes():
    env = PickPlaceEnv(randomize=True)
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        for _ in range(200):
            obs, _, done, trunc, info = env.step(expert_action(obs))
            if done or trunc:
                break
        assert done, f"seed {seed}: expert did not finish"
        assert info["placement_error"] < 0.005


def test_frame_fit_recovers_base_pose():
    from tools import check_frames as cf
    yaw, base = np.radians(23.4), np.array([0.158, 0.826])     # "true" robot placement
    T = np.array(list(cf.CHECK_POINTS.values())) / 100
    meas = (T - base) @ cf.rot2(-yaw).T                        # UR Base = Rz(-yaw)(table - base)
    R, c, mirrored = cf.fit_planar(T, meas)
    assert not mirrored
    assert np.isclose(-np.arctan2(R[1, 0], R[0, 0]), yaw)
    np.testing.assert_allclose(-R.T @ c, base, atol=1e-9)
    assert cf.fit_planar(T, meas * [1, -1])[2]                 # flipped y is flagged


def test_check_points_are_reachable():
    from tools import check_frames as cf
    for t in cf.CHECK_POINTS.values():
        scenario.check_position("check point", t)


def test_ur_pose_tool_down():
    from ur3e_bench.robot import R_DOWN, rotvec, ur_pose, yaw_rot
    pose = ur_pose([0.3, 0.0, 0.1])
    psi = scene.BASE_YAW                       # UR Base = Rz(-BASE_YAW) * work
    np.testing.assert_allclose(pose, [0.3 * np.cos(psi), -0.3 * np.sin(psi), 0.1,
                                      np.pi * np.sin(psi / 2), np.pi * np.cos(psi / 2), 0.0],
                               atol=1e-9)
    for yaw in np.radians([0, 20, -45, 90]):                   # round trip through Rodrigues
        R = yaw_rot(yaw) @ R_DOWN
        v = rotvec(R)
        th = np.linalg.norm(v)
        k = v / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        np.testing.assert_allclose(np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K, R, atol=1e-9)


def test_robot_air_demo_plan_is_safe():
    from run_on_robot import AirDemo, PlanRobot
    for name in scenario.available():
        sc = scenario.load(name)
        cube = {"block": (np.array([*sc.start_xy, scene.TABLE_TOP_Z + scene.BLOCK_HALF]), sc.start_yaw)}
        plan = AirDemo(PlanRobot(cube), air_gap=0.05, min_clearance=0.03, log=lambda *a: None)
        assert pick_and_place(plan, "block", sc.target_xy, scene.BLOCK_HALF, scene.TABLE_TOP_Z,
                              log=lambda *a: None)
        assert len(plan.moves) == 6
        assert min(m["pos"][2] for m in plan.moves) - scene.TABLE_TOP_Z >= 0.05


def test_air_demo_refuses_low_target():
    from run_on_robot import AirDemo, PlanRobot
    demo = AirDemo(PlanRobot({}), air_gap=0.0, min_clearance=0.03, log=lambda *a: None)
    assert not demo.move_to([0.3, 0.0, scene.TABLE_TOP_Z + 0.01])


def test_hole_grid():
    np.testing.assert_allclose(scene.hole_to_table(0, 0), [1.25, 1.25])
    np.testing.assert_allclose(scene.hole_to_table(16, 43), [41.25, 108.75])
    np.testing.assert_allclose(scene.table_to_hole(*scene.hole_to_table(7, 16)), [7, 16])
    sc = scenario.load("s4")                     # written in holes
    np.testing.assert_allclose(sc.start_cm, scene.hole_to_table(16, 43))


def test_calibration_points_match_pendant():
    """The measured holes, through scene.py's calibration, land on the pendant readings."""
    import csv
    from pathlib import Path
    from ur3e_bench.robot import ur_pose
    path = Path(__file__).resolve().parents[1] / "calibration" / "measurements.csv"
    for r in csv.DictReader(open(path)):
        if not r["X_mm"].strip():                # point planned, no pendant reading yet
            continue
        w = scene.table_to_base(*scene.hole_to_table(float(r["hole_x"]), float(r["hole_y"])))
        pose = ur_pose([w[0], w[1], float(r["Z_mm"]) / 1000])
        assert np.hypot(pose[0] * 1000 - float(r["X_mm"]), pose[1] * 1000 - float(r["Y_mm"])) < 3
