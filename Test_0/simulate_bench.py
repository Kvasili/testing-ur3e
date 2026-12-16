"""Run Test_0's policy (policy.py, unchanged) on the lab UR3e in the testing-ur3e bench scene.

Differences from simulate.py:
  * Arm = testing-ur3e's UR3e model (official UR3e DH; ur3.xml is a UR3, whose tool position is
    up to ~3 cm off). Joint angles mean the same on both, so the policy runs unchanged.
  * The arm stands on the measured table, so contacts with the table / mounting plate are
    reported, and where the flange goes relative to the table edges.
  * The logged TCP is the flange in the UR controller's Base frame, i.e. what
    getActualTCPPose() reports with the pendant TCP at the flange. No sign flip is needed.
  * The robot's servoJ smooths the commands (lookahead_time 0.1 s in run_on_robot.py). Because
    act() steps from the MEASURED q, that lag sets the speed: the logged run moved every joint
    at ~0.15 rad/s, not the policy's 0.5. --servo-lag models it as a first-order lag; 0.11 s
    (the default) reproduces robot_trajectory.csv to ~0.02 rad at every instant.
    --speed-scale mimics the pendant speed slider on top of that.
The sim arm carries the generic sim gripper (the real arm has none), so contact checks are
conservative near the table.

    python simulate_bench.py                      # headless, writes sim_trajectory_ur3e.csv
    python simulate_bench.py --servo-lag 0        # MuJoCo servos only, like simulate.py
    mjpython simulate_bench.py --view             # viewer (macOS needs mjpython)
    python simulate_bench.py --compare            # + plot vs robot -> compare_ur3e.png
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))            # testing-ur3e modules (scene, ur3e)
from ur3e_bench import scene  # noqa: E402

# Load Test_0/policy.py explicitly: testing-ur3e has its own, different policy.py.
_spec = importlib.util.spec_from_file_location("test0_policy", HERE / "policy.py")
policy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(policy)

ap = argparse.ArgumentParser()
ap.add_argument("--view", action="store_true", help="show the MuJoCo viewer (use mjpython)")
ap.add_argument("--seconds", type=float, default=None,
                help="duration (default: 12 s / speed-scale)")
ap.add_argument("--servo-lag", type=float, default=0.11,
                help="time constant (s) of the robot's servoJ smoothing, modelled as a first-order "
                     "lag on the command (0 = MuJoCo servos alone, like simulate.py)")
ap.add_argument("--speed-scale", type=float, default=1.0,
                help="scale MAX_JOINT_SPEED like the pendant speed slider (e.g. 0.31)")
ap.add_argument("--out", default="sim_trajectory_ur3e.csv")
ap.add_argument("--compare", action="store_true",
                help="plot sim vs robot_trajectory.csv joint by joint -> compare_ur3e.png")
args = ap.parse_args()

policy.MAX_JOINT_SPEED *= args.speed_scale
seconds = args.seconds or 12.0 / args.speed_scale

model = scene.build_model()
data = mujoco.MjData(model)
# Cube parked far away on the table, out of the arm's reach.
scene.reset(model, data, block_xy=scene.table_to_base(150, 20), q=policy.HOME)
flange = model.site("flange").id

robot_bodies = {model.body(n).id for n in
                ["shoulder_pan_link", "shoulder_lift_link", "elbow_link", "wrist_1_link",
                 "wrist_2_link", "wrist_3_link", "gripper", "finger_left", "finger_right"]}
fixed = {model.geom(n).id: n for n in ["table", "mount_plate", "floor"]}


def arm_q():
    return np.array([data.joint(n).qpos[0] for n in scene.ARM_JOINTS])


# Velocity feedforward gain per servo (kv / kp): with it the MuJoCo servos follow a moving
# reference almost exactly, so the only lag left is the modelled servoJ smoothing.
act_ids = [model.actuator(n).id for n in scene.ARM_ACTUATORS]
ff = -model.actuator_biasprm[act_ids, 2] / model.actuator_gainprm[act_ids, 0]
ref = np.array(policy.HOME, dtype=float)


def command(target):
    """One physics step toward the policy target, through the optional servoJ lag."""
    global ref
    if args.servo_lag > 0:
        rate = (target - ref) / args.servo_lag
        ref = ref + rate * model.opt.timestep
        data.ctrl[act_ids] = ref + ff * rate
    else:
        data.ctrl[act_ids] = target


def flange_in_ur_base():
    return scene.work_to_ur_base(data.site_xpos[flange])


substeps = int(round(1.0 / (policy.POLICY_HZ * model.opt.timestep)))
viewer = None
if args.view:
    import mujoco.viewer
    viewer = mujoco.viewer.launch_passive(model, data)

log, hits, min_z = [], {}, np.inf
for k in range(int(seconds * policy.POLICY_HZ)):
    q = arm_q()                                   # observation
    target = policy.act(q)                        # action
    for _ in range(substeps):
        command(target)
        mujoco.mj_step(model, data)
        for c in data.contact[:data.ncon]:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in fixed and model.geom_bodyid[b] in robot_bodies:
                    key = (model.body(model.geom_bodyid[b]).name, fixed[a])
                    hits.setdefault(key, data.time)
    min_z = min(min_z, data.site_xpos[flange][2] - scene.TABLE_TOP_Z)
    log.append([k / policy.POLICY_HZ, *q, *target, *flange_in_ur_base()])
    if viewer:
        viewer.sync()
        time.sleep(1.0 / policy.POLICY_HZ)
        if not viewer.is_running():
            break

q_final = arm_q()
p_base = flange_in_ur_base()
p_tab = scene.base_to_table(*data.site_xpos[flange][:2])
on_table = 0 <= p_tab[0] <= scene.TABLE_SIZE[0] * 100 and 0 <= p_tab[1] <= scene.TABLE_SIZE[1] * 100
print(f"speed scale {args.speed_scale} (policy limit {policy.MAX_JOINT_SPEED:.3f} rad/s), "
      f"servoJ lag {args.servo_lag:.2f} s")
print("final q          :", np.round(q_final, 4), f"(max error {np.max(np.abs(q_final - policy.GOAL)):.4f} rad)")
print("flange, UR Base  :", np.round(p_base, 4), "m  (= getActualTCPPose() with TCP at the flange)")
real = HERE / "robot_trajectory.csv"
if real.exists():
    r = np.genfromtxt(real, delimiter=",", names=True)
    p_real = np.array([r["tcp_x"][-1], r["tcp_y"][-1], r["tcp_z"][-1]])
    print("robot log, last  :", np.round(p_real, 4), f"m  -> difference {np.linalg.norm(p_real - p_base) * 1000:.1f} mm")
print(f"flange on the bench (BASE_YAW = {np.degrees(scene.BASE_YAW):.0f} deg, not yet verified): "
      f"table x {p_tab[0]:.0f} cm, y {p_tab[1]:.0f} cm -> "
      f"{'over the table' if on_table else 'OUTSIDE the table footprint (past an edge)'}")
print(f"lowest flange height above the table top: {min_z * 1000:.0f} mm")
if hits:
    for (body, geom), t in sorted(hits.items(), key=lambda x: x[1]):
        print(f"CONTACT: {body} touches {geom} at t = {t:.2f} s")
else:
    print("no contact between the arm and the table, plate or floor")

header = "t," + ",".join(f"q{i}" for i in range(6)) + "," + \
         ",".join(f"target{i}" for i in range(6)) + ",tcp_x,tcp_y,tcp_z"
np.savetxt(HERE / args.out, np.array(log), delimiter=",", header=header, comments="")
print(f"saved {args.out}")

if args.compare and real.exists():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sim = np.array(log)
    names = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    worst = 0.0
    for i, ax in enumerate(axes.flat):
        ax.plot(sim[:, 0], sim[:, 1 + i], label=f"MuJoCo UR3e (lag {args.servo_lag} s, speed x{args.speed_scale})")
        ax.plot(r["t"], r[f"q{i}"], "--", label="robot")
        ax.set_title(names[i]); ax.set_ylabel("rad"); ax.grid(alpha=0.3)
        worst = max(worst, np.max(np.abs(np.interp(r["t"], sim[:, 0], sim[:, 1 + i]) - r[f"q{i}"])))
    for ax in axes[1]:
        ax.set_xlabel("time [s]")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "compare_ur3e.png", dpi=120)
    print(f"max joint difference sim vs robot at equal times: {worst:.4f} rad -> compare_ur3e.png")

if viewer:
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.02)
