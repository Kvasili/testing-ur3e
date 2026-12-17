# testing-ur3e

A MuJoCo simulation of the lab's **UR3e** on its optical breadboard bench, calibrated to the real robot, and a simple **scripted pick-and-place policy** that runs unchanged in simulation and on the real arm (over ur_rtde).

The approach: make the simulated bench match the real one as closely as possible (robot position and rotation measured on the real robot, fit RMS 0.8 mm), develop and check a simple policy in MuJoCo, then run the same policy on the robot. There's no gripper on the real arm yet, so the robot runs an **air demo**: every move of the pick-and-place, with the gripper steps skipped and all heights raised.

**Status and next steps:** [HANDOFF.md](HANDOFF.md). **Technical notes and lab findings:** [NOTES.md](NOTES.md).

![simulated bench](scenarios/table_map.png)

## Folder layout

```
testing-ur3e/
├── run_on_robot.py      real UR3e: dry run / --execute / --sim preview  (the command the lab uses)
├── run_experiment.py    simulation trials of a scenario, viewer or headless
├── ur3e_bench/          core package
│   ├── ur3e.py            UR3e model from the official DH parameters + generic gripper / pointer
│   ├── scene.py           the bench; ALL lab measurements and the calibration are at the top
│   ├── robot.py           Robot interface, MujocoRobot (sim), URRobot (real arm, ur_rtde)
│   ├── policy.py          scripted pick-and-place (only uses the Robot interface)
│   └── scenario.py        loads scenarios/*.json (cm or breadboard holes)
├── scenarios/           s1-s3 (cm), s4-s5 (measured holes), s6 (proposed control holes), table_map.png
├── calibration/         frame-check procedure, printable map, measurements.csv, lab's raw notes
├── tools/               check_frames.py (calibration fit), make_frame_map.py, make_table_map.py,
│                        make_video.py (sim MP4), replay_run.py (replay a real run / side by side)
├── learning/            optional learned policy (BC + DAgger): env.py, mlp.py, train_policy.py, policies/
├── logs/                one CSV per robot run (planned vs actual poses); sim runs are git-ignored
├── media/               demo video and pictures; media/private/ = lab recordings (git-ignored)
├── Test_0/              the lab's ur_rtde starter kit (theirs) + simulate_bench.py
└── tests/               pytest checks (python -m pytest)
```
`images/` and `assets/scan/` (raw photos and the Scaniverse scan) are git-ignored: they contain GPS data and people.

## 1. Install

Python 3.11 with the packages pinned in `requirements.txt`:
```
git clone https://github.com/Kvasili/testing-ur3e.git
cd testing-ur3e
conda create -n ur3e-sim --override-channels -c conda-forge python=3.11 pip
conda activate ur3e-sim
pip install -r requirements.txt
pip install ur_rtde          # only on the PC that drives the real robot
python -m pytest             # 15 checks, a few seconds
```
Run commands from the repository folder (scripts in `tools/` and `learning/` also work from elsewhere). **macOS:** commands that open the 3D viewer need `mjpython` instead of `python`.

## 2. Run on the real UR3e (air demo)

```
python run_on_robot.py --scenario s4                  # DRY RUN: prints the planned poses, nothing moves
mjpython run_on_robot.py --sim --scenario s4          # watch the exact same moves in MuJoCo
python run_on_robot.py --execute --scenario s4        # real robot (default IP 192.168.1.142)
python run_on_robot.py --execute --ip 127.0.0.1       # URSim on this computer
python run_on_robot.py --execute --tool-length-mm 60 --air-gap 0.01   # tip of a 60 mm pin, 3 cm above the spots
```
- **What it does:** the arm visits the scenario's start spot and target spot: above, down, up, carry, down, up. Heights are raised by `--air-gap` (default 5 cm). The tool tip never goes below `--min-clearance` (3 cm). Gripper steps only print a message.
- **Dry run:** prints each move in UR Base coordinates (mm, Rx Ry Rz), i.e. what the pendant shows with Feature = Base, and the breadboard hole under it.
- **With `--execute`:**
  - it asks before a slow `moveJ` to the start pose, then waits for Enter;
  - moves are `moveL` at 50 mm/s for travel and 15 mm/s up and down, plus the pendant speed slider;
  - every pose is checked first: clearance, reach 0.15-0.48 m, over the table, robot safety limits;
  - it stops on a protective or emergency stop or on Ctrl+C;
  - each run writes `logs/robot_run_<scenario>_<time>.csv` with planned and actual poses.
- **Before running:**
  - Remote Control mode, speed slider 10-20 %, e-stop in hand;
  - the spots and the path between them clear (the real bench isn't empty like the simulation).

## 3. Simulation

```
python run_experiment.py --list-scenarios
mjpython run_experiment.py --scenario s4              # scripted pick-and-place with the sim gripper
python run_experiment.py --no-viewer --trials 20 --randomize --scenario s1
python run_experiment.py --render bench.png           # picture of the scene
python tools/make_video.py --policy scripted          # MP4 into media/
```
A trial succeeds if the cube ends up resting on the table within 1.5 cm of the target. `--randomize` moves the cube start by up to ±2 cm and turns it by up to ±20°.

| Scenario | Start | Target | Purpose |
|---|---|---|---|
| `s1_right_to_left` | (20, 53) cm | (53, 101) cm | long move across the front of the robot |
| `s2_left_to_right` | (53, 101) cm | (20, 53) cm | s1 reversed |
| `s3_right_to_front` | (13, 45) cm, cube turned 20° | (34, 76) cm | short move with a turned cube |
| `s4_p1_to_p3` | hole (16, 43) = P1 | hole (7, 16) = P3 | **verification on measured holes** |
| `s5_p2_to_p3` | hole (22, 28) = P2 | hole (7, 16) = P3 | **verification on measured holes** |
| `s6_p4_to_p5` | hole (17, 20) = P4 | hole (21, 37) = P5 | **independent check on proposed control holes (not in the fit)** |

**Your own scenario:** copy a file in `scenarios/` and change the numbers (`"units": "cm"` or `"holes"`). Redraw the map with `python tools/make_table_map.py`. The loader refuses positions off the table or outside the arm's top-down reach (0.19-0.46 m from the base axis).

## 4. Coordinates and calibration

- **Table frame (scenarios, cm):** origin at the breadboard's **near-right corner**. Near = the short edge the robot stands at; right = the robot's right when it faces into the table. **x** runs away from the robot, **y** to the robot's left.
- **Breadboard holes:** hole (i, j) = (1.25 + 2.5 i, 1.25 + 2.5 j) cm. The first hole is 12.5 mm from both edges, and the pitch is 25 mm (`scene.HOLE_OFFSET_CM`, `HOLE_PITCH_CM`, `hole_to_table`). The lab measures in holes.
- **Work frame (sim, m):** origin at the centre of the robot base on top of the mounting plate, x into the table, y to the left, z up. The base centre is 149.3 mm from the near edge and 800.9 mm from the right edge (measured).
- **UR Base frame** (what the pendant and RTDE report) = work frame turned by `BASE_YAW` = **+21.82°** (measured).

**Calibration:**
- The lab jogs the tool over breadboard holes and records the pendant X/Y/Z (and the joint angles). These go into `calibration/measurements.csv`.
- `python tools/check_frames.py --fit calibration/measurements.csv` gives `BASE_YAW` and the base position for `ur3e_bench/scene.py`. It also checks the readings against the official kinematics.
- The full procedure is in [calibration/CHECK_FRAMES.md](calibration/CHECK_FRAMES.md). After changing `scene.py`, rerun `python -m pytest`, `python tools/make_table_map.py` and `python tools/make_frame_map.py`.

**Comparing with a real run:** `python tools/replay_run.py --log logs/<run>.csv --render out.mp4` replays a run's commands in the calibrated scene. `--side-by-side <video>` puts it next to a video of the real robot.

## 5. Optional: learned policy

`learning/` holds a small neural network trained by imitation of the scripted policy (behaviour cloning + DAgger, NumPy only):
```
python learning/train_policy.py                   # all scenarios, 1-2 minutes on a laptop CPU
mjpython run_experiment.py --policy learned --scenario s2
```
It only works near the positions it was trained on (s1-s3 ±2 cm: 28/30 successes; on s4/s5 without retraining 2-3/10), so retrain after adding scenarios. The robot runs the scripted policy, not this one.
