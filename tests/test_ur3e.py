"""Regression checks for testing-ur3e. Run with: python -m pytest (from the repo root)"""

import mujoco
import numpy as np
import pytest

import scenario
import scene
import ur3e
from env import PickPlaceEnv, expert_action
from policy import pick_and_place
from robot import Kinematics, MujocoRobot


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
    import check_frames as cf
    yaw, base = np.radians(23.4), np.array([0.158, 0.826])     # "true" robot placement
    T = np.array(list(cf.CHECK_POINTS.values())) / 100
    meas = (T - base) @ cf.rot2(-yaw).T                        # UR Base = Rz(-yaw)(table - base)
    R, c, mirrored = cf.fit_planar(T, meas)
    assert not mirrored
    assert np.isclose(-np.arctan2(R[1, 0], R[0, 0]), yaw)
    np.testing.assert_allclose(-R.T @ c, base, atol=1e-9)
    assert cf.fit_planar(T, meas * [1, -1])[2]                 # flipped y is flagged


def test_check_points_are_reachable():
    import check_frames as cf
    for t in cf.CHECK_POINTS.values():
        scenario.check_position("check point", t)
