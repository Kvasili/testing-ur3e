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


# --- move_to_xyz (parametric move, move_to_xyz.py) ---------------------------------------
P4_CM = (43.75, 51.25)            # hole (17, 20)


def _goto_args(x_cm, y_cm, z_mm, **kw):
    import argparse
    a = dict(x_cm=x_cm, y_cm=y_cm, z_mm=z_mm, yaw_deg=0.0, tool_length_mm=0.0, min_z_mm=50.0,
             min_clearance=0.03, speed_scale=0.25)
    a.update(kw)
    return argparse.Namespace(**a)


def test_goto_plan_ends_at_target():
    import move_to_xyz as goto
    from ur3e_bench.robot import ur_pose
    _, target, _, travel_z, plan = goto.plan_and_check(_goto_args(*P4_CM, 53))
    assert [m["step"] for m in plan.moves] == ["up", "across", "down"]
    np.testing.assert_allclose(plan.moves[-1]["pose"], ur_pose(target), atol=1e-9)
    home_z = goto.home_tcp(scene.build_model(gripper=False))[2]
    assert plan.moves[0]["pos"][2] == pytest.approx(max(travel_z, home_z))   # "up" never goes down
    assert plan.moves[1]["pos"][2] == pytest.approx(max(travel_z, home_z))
    # the lab's P4 pendant reading (2026-12-17) at the same pose
    np.testing.assert_allclose(np.array(plan.moves[-1]["pose"][:3]) * 1000, [160.35, -374.84, 52.99], atol=0.1)


@pytest.mark.parametrize("x_cm, y_cm, z_mm", [(53.75, 41.25, 60),   # lab's first P4, 0.55 m out
                                              (43.75, 51.25, 20),   # below --min-z-mm
                                              (5.0, 5.0, 100)])     # near-right corner, off reach
def test_goto_refuses_unsafe_targets(x_cm, y_cm, z_mm):
    import move_to_xyz as goto
    with pytest.raises(SystemExit):
        goto.plan_and_check(_goto_args(x_cm, y_cm, z_mm))


def test_goto_ik_check_catches_straight_arm():
    """The IK check on its own: the lab's first P4 can't be reached at travel height."""
    import move_to_xyz as goto
    m = scene.build_model(gripper=False)
    far = np.array([*scene.table_to_base(53.75, 41.25), 0.06])
    problems, _ = goto.check_reachable(m, far, 0.0, travel_z=0.19)
    assert problems
    near = np.array([*scene.table_to_base(*P4_CM), 0.053])
    problems, q = goto.check_reachable(m, near, 0.0, travel_z=0.19)
    assert not problems
    # joint angles match the lab's P4 pendant photo within 0.5 deg
    np.testing.assert_allclose(np.degrees(q), [94.29, -43.24, 97.84, -144.69, -90.02, 26.24], atol=0.5)


def test_goto_sim_reaches_target():
    from run_on_robot import SimURRobot
    import move_to_xyz as goto
    from ur3e_bench.policy import move_to_xyz
    model, target, yaw, travel_z, _ = goto.plan_and_check(_goto_args(*P4_CM, 60))
    data = mujoco.MjData(model)
    scene.reset(model, data, scene.table_to_base(*goto.PARK_CM), 0.0)
    sim = SimURRobot(model, data, None, {}, speed_scale=1.0)
    assert move_to_xyz(sim, target, yaw, travel_z, scene.TABLE_TOP_Z, log=lambda *a: None)
    assert np.linalg.norm(sim.tcp_position() - target) < 1e-3


# --- return_to_origin (return_to_origin.py) ----------------------------------------------
LAB_Q_DEG = {"P3": [54.31, -45.64, 103.87, -148.45, -90.03, 328.32],     # pendant readings
             "P4": [94.29, -43.24, 97.84, -144.69, -90.02, 26.24]}


def _ret_args():
    import argparse
    return argparse.Namespace(tool_length_mm=0.0, max_turn_deg=180.0, speed_scale=0.25,
                              from_pt=[18.75, 41.25, 60.0])


def test_return_plan_rises_then_goes_home():
    import return_to_origin as ret
    from ur3e_bench.robot import ur_pose
    args = _ret_args()
    m = ret.build(args)
    plan, origin_pose = ret.plan_from(m, ret.start_q_from(m, args), args)
    assert [mv["step"] for mv in plan.moves] == ["up", "home"]
    up = plan.moves[0]["pos"]
    np.testing.assert_allclose(scene.base_to_table(*up[:2]), [18.75, 41.25], atol=0.05)  # straight up
    assert up[2] == pytest.approx(ret.TRAVEL_Z)
    np.testing.assert_allclose(plan.moves[1]["pose"], ur_pose(*origin_pose), atol=1e-9)


def test_return_check_refuses_wound_wrist_and_tilted_tool():
    import return_to_origin as ret
    args = _ret_args()
    m = ret.build(args)
    assert not ret.check_return(m, np.radians(LAB_Q_DEG["P4"]), args, log_q=False)
    wound = ret.check_return(m, np.radians(LAB_Q_DEG["P3"]), args, log_q=False)   # wrist 3 at 328 deg
    assert wound and "wrist_3" in wound[0]
    tilted = np.radians(LAB_Q_DEG["P4"]) + np.radians([0, 0, 0, 20, 0, 0])
    assert "tilted" in ret.check_return(m, tilted, args, log_q=False)[0]


def test_return_sim_reaches_origin():
    import return_to_origin as ret
    from ur3e_bench.policy import return_to_origin
    args = _ret_args()
    m = ret.build(args)
    q0 = ret.start_q_from(m, args)
    data = mujoco.MjData(m)
    scene.reset(m, data, scene.table_to_base(*ret.PARK_CM), 0.0, q=q0)
    sim = ret.SimReturnRobot(m, data, None, {}, speed_scale=1.0)
    assert return_to_origin(sim, ret.ORIGIN_Q, ret.TRAVEL_Z, log=lambda *a: None)
    assert np.degrees(np.abs(data.qpos[sim.kin.qadr] - ret.ORIGIN_Q)).max() < 0.1


def test_chain_demo_returns_from_last_point():
    import argparse
    import chain_demo
    args = argparse.Namespace(tool_length_mm=0.0, max_turn_deg=180.0, speed_scale=1.0)
    res = chain_demo.run(args, [(43.75, 51.25, 60.0), (56.25, 71.25, 80.0)])   # P4, then P2
    assert res["ok"] and res["visited"] == 2 and res["q_err"] < 0.1


def test_chain_check_catches_move_past_the_base():
    """Straight 'across' moves can't pass close to the base column: from the right side of
    the robot to behind-left of it is refused even though both points are reachable."""
    import chain_demo
    m, _ = chain_demo.build([], 0.0)
    _, q1 = chain_demo.goto_check(m, chain_demo.ORIGIN_Q, (19.4, 44.35, 64))
    assert not chain_demo.goto_check(m, chain_demo.ORIGIN_Q, (6.27, 100.71, 142))[0]   # from origin: fine
    assert chain_demo.goto_check(m, q1, (6.27, 100.71, 142))[0]                         # from the right: no
