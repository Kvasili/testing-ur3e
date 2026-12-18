# CLAUDE.md

Guidance for Claude Code in this repository.

## Start here
- **Read [HANDOFF.md](HANDOFF.md) first.** It has the current status, what the lab still has to send, and the next steps. Keep it updated when something changes.
- [README.md](README.md) explains how to run things. [NOTES.md](NOTES.md) holds the measurements, lab findings and their history.
- **Goal (user's decision):** calibrate the MuJoCo model of the lab's UR3e bench to the real robot as accurately as possible, and run the **scripted** policy on the hardware. The learned policy (`learning/`) is a side experiment: don't push retraining.

## Repository rules
- **Public repo:** github.com/Kvasili/testing-ur3e, branch `main`. Commit or push only when the user asks.
- **Never commit `images/`, `assets/scan/` or `media/private/`.** They hold GPS data in the scan's `.obj` header and people in photos and videos. `.gitignore` excludes them; don't publish them anywhere without asking.
- **`Test_0/` is the lab's ur_rtde starter kit.** It isn't ours: don't edit their files. `Test_0/simulate_bench.py` is ours.
- **`run_on_robot.py`:** the lab runs it by this name from the top level, so keep its name and place. Keep its default IP `192.168.1.142` unless the user says otherwise.
- **The simulated table is deliberately empty** (user's choice): don't add the scan's clutter back.

## Environment
- **Machine:** macOS on Apple Silicon. Conda env `claude-work` (Python 3.11); packages pinned in `requirements.txt` (`mujoco==3.17.0`).
- **Interpreter:** in non-interactive runs, use `~/miniconda3/envs/claude-work/bin/python`.
- **Viewer:** anything that opens the interactive viewer needs `mjpython` (in the same `bin/`). Headless runs (`--no-viewer`, `--render`, dry runs) work with `python`.
- **Showing a simulation to the user:** open it in a new Terminal window: `osascript -e 'tell application "Terminal" to do script "cd ~/Documents/postdoc/Claude_tutorial/testing-ur3e && ~/miniconda3/envs/claude-work/bin/mjpython run_on_robot.py --sim --scenario s4"'`.
- **Conda:** don't accept Anaconda's ToS or edit `~/.condarc` without asking. Create envs with `--override-channels -c conda-forge`.
- **Robot PC:** `ur_rtde` is needed only on the PC that drives the robot (`pip install ur_rtde`).

## Commands (from the repo root)
```
python -m pytest                                  # 26 checks, < 1 s
python run_on_robot.py --scenario s4              # dry run of the real-robot air demo
mjpython run_on_robot.py --sim --scenario s4      # the same moves in the viewer
python run_on_robot.py --execute --scenario s4    # real robot (only the lab does this)
mjpython move_to_xyz.py 43.75 51.25 60 --sim      # parametric move: table cm x y + pendant Z mm (dry run without --sim)
mjpython return_to_origin.py --sim --from 18.75 41.25 60   # back to the start pose (HOME_Q); --execute reads where the robot is
mjpython chain_demo.py                            # sim only: move_to_xyz through random points, then return_to_origin
mjpython run_experiment.py --scenario s2          # scripted pick-and-place with the sim gripper
python run_experiment.py --no-viewer --trials 20 --randomize --scenario s1
python tools/check_frames.py --fit calibration/measurements.csv   # calibration fit
python tools/make_table_map.py; python tools/make_frame_map.py     # redraw maps after layout changes
python tools/replay_run.py --log logs/<run>.csv --side-by-side media/private/<video>.mp4
python tools/make_video.py                        # offscreen MP4 into media/
python learning/train_policy.py                   # optional learned policy
python -m ur3e_bench.ur3e                         # MuJoCo chain vs official DH check
```

## Structure
- **Top level:** `run_on_robot.py` (real robot), `run_experiment.py` (simulation trials) `move_to_xyz.py` (parametric move to one point, with a reachability check) and `return_to_origin.py` (back to `HOME_Q` from wherever the arm is). Both reuse `run_on_robot.py`'s safety wrapper without changing it; `policy.py` has the matching `move_to_xyz` / `return_to_origin` primitives.
- **`ur3e_bench/` (core package):** modules import each other as `from ur3e_bench import scene`.
  - `ur3e.py`: the UR3e is not in MuJoCo Menagerie, so it is built with `MjSpec` from UR's official DH parameters (exact to 1e-15), with primitive geometry. It adds either a generic parallel gripper or, with `gripper=False`, the bare flange or a pointer (`add_tool`), as on the real arm today.
    - The layout follows Menagerie's UR5e (ROS `base_link`), turned 180° so body `ur_base` is the UR controller's Base frame.
    - Specs must set `spec.compiler.degree = False` (MjSpec defaults to degrees).
  - `scene.py`: the bench. **All lab values are at the top, tagged [measured] / [scan] / [estimated] / [lab]; keep new ones there.**
    - World = work frame at the base centre on top of the mounting plate: x into the table (perpendicular to the near edge), y left. The table top is at `TABLE_TOP_Z` = −0.010, still an estimate.
    - UR Base frame = work frame turned by `BASE_YAW` = +21.82°. The base centre is 149.3 / 800.9 mm from the near / right edge. Both were measured 2026-12-15 from 3 holes, fit RMS 0.8 mm.
    - `HOME_Q` is defined for `BASE_YAW = 0` and compensates joint 1 automatically.
  - `robot.py`: the `Robot` interface, implemented by `MujocoRobot` and `URRobot`.
    - `MujocoRobot`: DLS IK, cosine-eased straight-line moves.
    - `URRobot`: ur_rtde `moveL`, safety-mode checks, no gripper yet.
    - `ur_pose()` turns a work-frame TCP + yaw into a UR Base pose `[x, y, z, rx, ry, rz]`. The sim TCP is the UR flange frame shifted along tool z, verified against the real robot (joint angles → pendant X/Y/Z within 1 mm).
  - `policy.py`: the scripted pick-and-place. It uses only the `Robot` interface (no MuJoCo calls), so the same code runs in sim and on hardware.
  - `scenario.py`: loads `scenarios/*.json` in the TABLE frame: cm from the breadboard's near-right corner, axes parallel to the work frame. Positions can also be given as breadboard holes (`"units": "holes"`): hole (0, 0) is 12.5 mm from both edges, pitch 25 mm (`scene.hole_to_table`). The lab measures in holes.
- **`run_on_robot.py`:** runs the scripted policy as an **air demo**: no gripper, every height +5 cm (`--air-gap`), every pose checked before anything moves.
  - Dry run unless `--execute`; `--sim` previews the same moves in MuJoCo.
  - One log per run: `logs/robot_run_<scenario>_<time>.csv`. Sim logs (`logs/sim_*`) are git-ignored.
- **`tools/` and `learning/`:** scripts that put the repo root on `sys.path` themselves, so they run from anywhere.
  - `tools/check_frames.py`: expected pendant readings, 2D fit of measured points → `BASE_YAW` and base position, and a kinematics check from the joint angles. Procedure in `calibration/CHECK_FRAMES.md`.
  - `tools/replay_run.py`: replays the UR Base commands of a real run in the calibrated scene, and makes side-by-side videos (`--offset` = when the replay starts in the real video).
  - `learning/`: behaviour cloning + DAgger with a NumPy MLP. Changing the observation, `features` or the expert invalidates `learning/policies/*.npz`. It only generalises near the scenarios it was trained on.
- **Simulation physics:**
  - Arm servos are critically damped position actuators with velocity feedforward (`MujocoRobot.command()`, `learning/env.py`); without it the arm lags behind fast paths.
  - Pads and cube use hard `solimp`, otherwise a grasped cube creeps out of the fingers.
- **`Test_0/simulate_bench.py`:** runs the lab's joint-space `policy.py` on our bench with the measured servoJ lag (0.11 s) and matches their real-robot log.
