# testing-ur3e

A MuJoCo simulation of the lab's **UR3e** on its optical breadboard bench, with a simple two-finger gripper. The arm picks a 4 cm cube up at one place and puts it down at another. Start and end positions are **scenarios** in centimetres on the breadboard, so the same numbers can be marked on the real table.

Two policies do the job:
- **scripted** (`policy.py`): fixed steps (approach, descend, grasp, lift, carry, lower, release, retreat). This is the baseline.
- **learned** (`train_policy.py`): a small neural network trained by imitation learning (behaviour cloning + DAgger) to output gripper motion and open/close commands 10 times a second.

The table is **empty**: only the breadboard, the robot on its mounting plate, the cube and the target pad. The table size and where the robot stands on it were measured on the Scaniverse scan in `images/`. The objects on the real bench are deliberately left out, so clear the start and target areas on the real table. For how the layout was measured, what's estimated and the sim-to-real gaps, see [NOTES.md](NOTES.md).

![simulated bench](scenarios/table_map.png)

## 1. Install

Python 3.11 with `mujoco`, `numpy` and `matplotlib` (plus `imageio`, `imageio-ffmpeg` and `pillow` for videos and pictures), pinned in `requirements.txt`. With conda:
```
git clone https://github.com/Kvasili/testing-ur3e.git
cd testing-ur3e
conda create -n ur3e-sim --override-channels -c conda-forge python=3.11 pip
conda activate ur3e-sim
pip install -r requirements.txt
python -m pytest            # 10 checks, a few seconds
```
(A plain `python -m venv` works too.) The UR3e isn't in MuJoCo Menagerie; it's built in `ur3e.py`, so nothing else needs downloading.

Run all commands from the repository folder. **macOS:** commands that open the 3D viewer need `mjpython` instead of `python`.

## 2. Run

```
python run_experiment.py --list-scenarios
mjpython run_experiment.py                                   # scenario s1, scripted, viewer
mjpython run_experiment.py --policy learned --scenario s2    # the trained network
python run_experiment.py --no-viewer --trials 20 --randomize --policy learned --scenario s3
python run_experiment.py --render bench.png                  # picture of the scene
python make_video.py                                         # MP4 of s1-s3 with the learned policy (~25 s, <1 MB)
```
- `--trials N` repeats the scenario; `--randomize` moves the cube start by up to ±2 cm and turns it by up to ±20° each trial.
- A trial succeeds if the cube ends up resting on the table within 1.5 cm of the target.

| Scenario | Cube start (cm) | Target (cm) | What it tests |
|---|---|---|---|
| `s1_right_to_left` | (20, 53) | (53, 101) | Long move across the front of the robot, from its right side to its front-left |
| `s2_left_to_right` | (53, 101) | (20, 53) | s1 reversed |
| `s3_right_to_front` | (13, 45), turned 20° | (34, 76) | Short move with a turned cube, to just in front of the robot |

**Your own scenario:** copy a file in `scenarios/`, change the numbers, run it with `--scenario <name>`, and redraw the map with `python make_table_map.py`. The loader refuses positions off the table or outside the arm's top-down reach (0.19–0.46 m from the base axis).

## 3. Train the policy

```
python train_policy.py                       # all scenarios, about 1 minute on a laptop CPU
python train_policy.py --scenario s1         # only one start/target pair
python train_policy.py --rounds 15 --eval 100
```
It saves `policies/ur3e_pick_place.npz`, which `--policy learned` loads. What it does:
1. **Demonstrations:** the scripted expert in `env.py` runs 60 episodes with a little noise on its motion, from randomised cube starts.
2. **Behaviour cloning:** a 2×256 MLP (plain NumPy, `mlp.py`) learns observation → action.
3. **DAgger** (10 rounds): the network drives, the expert labels the states the network actually reaches, and the network is retrained on the growing data. This step is what makes it work: plain behaviour cloning alone succeeds in about 30% of episodes.
4. **Evaluation** on 100 fresh randomised episodes.

Current result (seed 0): **92% success, 0.9 mm mean placement error**. In `run_experiment.py`, 20 randomised trials per scenario gave 18/20, 20/20 and 20/20. The scripted policy gets 30/30.

The environment (`env.py`) has a Gymnasium-style API (`reset`, `step`) and a shaped `reward()`, so it can also be used for reinforcement learning (e.g. PPO with stable-baselines3; that needs PyTorch, which isn't installed).

**Action** (10 Hz): TCP move dx, dy, dz (up to 2 cm per step), gripper turn (up to 0.15 rad per step), grip (close/open). The gripper always points down.
**Observation:** TCP position and yaw, gripper opening and its speed, cube position, cube − TCP, cube yaw relative to the gripper, target, cube − target. The network also gets these relative offsets squashed at 1 cm scale (`env.features`), which it needs for millimetre accuracy.

## 4. Run on the real UR3e (air demo, no gripper yet)

`run_on_robot.py` runs the scripted policy unchanged on the real arm through ur_rtde. Without a gripper it is an **air demo**: the arm makes every move of the scenario (above the cube start, down, up, carry, down at the target, up) with all heights raised by 5 cm, so the tool tip never goes lower than 6-7 cm above the table, and the gripper steps only print a message.

```
pip install ur_rtde                                   # on the PC connected to the robot
python run_on_robot.py                                # DRY RUN: prints the planned poses, nothing moves
python run_on_robot.py --execute --ip 127.0.0.1      # URSim first
python run_on_robot.py --execute                      # real robot (default IP 192.168.1.142)
python run_on_robot.py --execute --tool-length-mm 120 --scenario s3   # with a 120 mm pointer
mjpython run_on_robot.py --sim --scenario s4          # watch the same moves in MuJoCo first
```
- **Verification scenarios:** `s4` (P1 → P3) and `s5` (P2 → P3) use the breadboard holes measured on 2026-12-15 (`calibration/measurements.csv`). Positions can be given in **holes**: hole (0, 0) is the first hole at the near-right corner, 12.5 mm from both edges, pitch 25 mm (`scene.hole_to_table`); scenario files take `"units": "holes"` and the measurements CSV takes `hole_x`, `hole_y`. The dry run prints the hole for every move. The planned poses match the pendant readings at those holes within about 1 mm. At each low point, the pin should be centred over the hole.
- **The dry run** prints every move in UR Base coordinates (mm, and Rx Ry Rz), i.e. what the pendant shows with Feature = Base. Nothing connects to the robot.
- **With `--execute`:**
  - it asks before a slow `moveJ` to the start pose, and waits for Enter before the moves;
  - moves are slow `moveL`s: 50 mm/s for travel, 15 mm/s up and down, plus the pendant speed slider;
  - every pose is checked first: tool tip at least 30 mm above the table, 0.15-0.48 m from the base axis, over the table, inside the robot's safety limits;
  - it stops on a protective or emergency stop or on Ctrl+C;
  - it writes `robot_run.csv` with planned and actual poses.
- **Before running on the real arm:**
  - robot in **Remote Control** mode, speed slider 10-20 %, e-stop in hand;
  - **the start and target spots, and the path between them, clear**: the real bench isn't empty like the simulation;
  - the base position and rotation were measured on 2026-12-15 (fit RMS 0.8 mm, see `NOTES.md`); the table height in the Base frame is still an estimate, so keep the air gap.

## 5. Coordinates

- **Table frame (scenarios, cm):** origin at the breadboard's **near-right corner**. Near = the short edge the robot stands at; right = the robot's right when it faces into the table. **x** runs away from the robot, **y** to the robot's left. The breadboard's hole grid is a convenient ruler.
- **Work frame (sim, m):** origin at the centre of the robot base on top of the mounting plate, **x** into the table, **y** to the left, **z** up. The table frame is a pure shift of it: x_work = x_table/100 − 0.154, y_work = y_table/100 − 0.831. The table top is at z = −0.010.
- **UR Base frame** (what the pendant and RTDE report) = work frame turned by `BASE_YAW` about z: **+21.82°, measured** (`calibration/measurements.csv`).

**Checking the frames on the real robot:** print `calibration/frame_map.pdf` (map + checklist + record sheet) and follow [calibration/CHECK_FRAMES.md](calibration/CHECK_FRAMES.md). The operator touches five marked points with a pointer, and `python check_frames.py --fit calibration/measurements.csv --tcp-z-mm L` turns the pendant readings into `BASE_YAW`, the base position and the plate thickness for `scene.py`. `python make_frame_map.py` redraws the map.

## Files

| File | What it does |
|---|---|
| `run_experiment.py` | Runs a scenario with either policy, reports results, renders pictures |
| `train_policy.py` | Trains the network policy (behaviour cloning + DAgger) |
| `env.py` | Learning environment: 10 Hz Cartesian actions, observations, reward, scripted expert |
| `mlp.py` | Small NumPy neural network (Adam, save/load) |
| `policy.py` | Scripted pick-and-place on the `Robot` interface (same code for the real arm) |
| `robot.py` | `Robot` interface; `MujocoRobot` (IK, moves, gripper); `URRobot` (real UR3e over ur_rtde, no gripper yet) |
| `run_on_robot.py` | Scripted policy on the real UR3e as an "air" demo (dry run by default, `--execute` to move) |
| `scene.py` | The simulated bench; every lab measurement is at the top |
| `ur3e.py` | UR3e arm (official DH kinematics) and the generic gripper; `python ur3e.py` checks the kinematics |
| `scenario.py`, `scenarios/` | Scenario files, loading and checks; `table_map.png` |
| `make_table_map.py` | Draws `scenarios/table_map.png` |
| `make_video.py` | Records runs offscreen to an MP4 with captions (`--policy`, `--scenarios`, `--out`) |
| `check_frames.py` | Frame check: expected pendant readings for the check points, fit of the real readings |
| `make_frame_map.py`, `calibration/` | Printable frame map + checklist (`frame_map.pdf/.png`), procedure (`CHECK_FRAMES.md`), measurements |
| `images/` | Raw photos and scan the layout was measured on (git-ignored: GPS and people in them) |
