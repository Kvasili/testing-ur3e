# HANDOFF: where the project stands (read this first in a new session)

Last updated: 2026-12-17. For how to run things see [README.md](README.md); for measurements, findings and their history see [NOTES.md](NOTES.md).

Location: `~/Documents/postdoc/Claude_tutorial/testing-ur3e`. This is its own folder since 2026-12-15; it used to sit inside `mujoco-lab`. Repo conventions for Claude are in [CLAUDE.md](CLAUDE.md).

## Goal and direction
- **The pipeline:** calibrate the MuJoCo model of the lab's UR3e bench to the real robot as accurately as possible, then run a simple **scripted** pick-and-place policy (`ur3e_bench/policy.py`) on the real arm with `run_on_robot.py`. The same code runs in sim and on hardware.
- **The learned policy** (`learning/`) is a side experiment, not what runs on the robot. Don't retrain it unless asked.
- **No gripper or gripper CAD exists yet.** Until then the robot runs an **air demo**: the policy's moves with the gripper steps skipped and every height raised by 5 cm.

## The setup
- **Robot:** UR3e (2020), IP **192.168.1.142**, the default in `run_on_robot.py`. Keep it unless told otherwise. Driven over ur_rtde from the lab PC in Remote Control mode.
- **Bench:** optical breadboard, 25 mm hole grid. Hole (0, 0) is 12.5 mm from the near and right edges. The lab gives positions as hole numbers.
- **On the flange:** a blue 3D-printed part with a pin, roughly 5-6 cm long. Its exact length is not known yet.
- **Repo:** public at github.com/Kvasili/testing-ur3e, branch `main`. Never commit `images/`, `assets/scan/` or `media/private/` (GPS data and people); `.gitignore` covers them. `Test_0/` is the lab's ur_rtde starter kit: don't edit their files (`simulate_bench.py` there is ours).

## What is done
1. **Model:** UR3e built from UR's official DH parameters, exact to 1e-15 (`python -m ur3e_bench.ur3e`). Confirmed against the real robot: joint angles → pendant X/Y/Z within 1 mm.
2. **Robot software:**
   - `URRobot` + `run_on_robot.py`: dry run by default; `--execute` moves the arm; `--sim` previews the same moves in MuJoCo.
   - Every pose is safety-checked before anything moves, and each run is logged to `logs/`.
3. **First real run (2026-12-15):** scenario s1 ran with the old, uncalibrated frame and went to spots about 10-14 cm off. It still showed the moves are reachable and safe.
   - The video is in `media/private/20261215_151405.mp4`.
   - A MuJoCo side-by-side is in `media/private/20261215_side_by_side.mp4`, made with `tools/replay_run.py`. In it, the arm moves with the pre-calibration commands while the bench is the calibrated one.
4. **Calibration (2026-12-15):** three holes, P1 (16, 43), P2 (22, 28) and P3 (7, 16), against pendant readings.
   - The readings are for the flange (no TCP offset), all at flange Z = 53 mm, i.e. in the air, not touching the table.
   - The lab's raw notes had **P1's X/Y swapped**; it's corrected in `calibration/measurements.csv`.
   - Fit RMS 0.8 mm: **BASE_YAW = +21.82°**, base centre **149.3 mm** from the near edge and **800.9 mm** from the right edge. These are in `ur3e_bench/scene.py`, tagged [measured].
5. **Verification scenarios:** `s4` (P1 → P3) and `s5` (P2 → P3). The planned poses match the pendant readings within about 1 mm.
   - **Pushed to GitHub.** The team was given these commands:
     - `python run_on_robot.py --scenario s4` (dry run)
     - `python run_on_robot.py --execute --scenario s4`
     - the same for `s5`
   - The lowest flange heights are 60 / 65 mm, above the 53 mm they already reached at those holes.

## Waiting for the lab
- **Results of s4 / s5 on the robot:** the logs (`logs/robot_run_*.csv`), photos from above, a video. At each low point the pin should be centred over the hole: a few mm off is good, 1 cm or more means something is wrong.
- **Two extra control points**, requested by the user (hole numbers + pendant X/Y/Z, and whether the reading is for the flange or the pin tip). **First** compare them with the model's prediction: that's the independent accuracy check, since they weren't used in the fit. Only then add them to `calibration/measurements.csv` and refit. They need to be 0.19-0.46 m from the base and away from P1-P3.
  - **2026-12-17:** holes P4 (21, 16) and P5 (26, 39) were added to `measurements.csv`, without readings. Both are about 0.55 m from the base, at the arm's limit: the elbow is only about 20-26° from straight at the low point, and at about 200 mm height the arm can't reach them at all. The user chose reachable replacements, 20+ cm from P1-P3: **P4 = hole (17, 20)** and **P5 = hole (21, 37)**. They are on `calibration/frame_map.png` (`PROPOSED` in `tools/make_frame_map.py`), and scenario **`s6_p4_to_p5`** moves between them. Dry run and sim pass (lowest flange Z 60 / 65 mm; predicted pendant X, Y: P4 160, -375 mm, P5 411, -18 mm). `measurements.csv` now lists P4 (17, 20) and P5 (21, 37), still without readings (the fit skips them until the lab fills them in).
- **Table height:** one pendant reading with the pin tip just touching the table. That gives `PLATE_THICKNESS` / `TABLE_TOP_Z`, which are still estimates (table top assumed at Z = -10 mm in Base).
- **Pin length** (flange face to tip). With it, runs use `--tool-length-mm <L>` and can go lower with `--air-gap 0.01`.
- **Later:** a gripper (CAD or a real one), its TCP and the cube size, so that `policy.py` can do a real grasp.

## Next steps once data arrives
1. **s4/s5 logs:** check planned vs actual (`error_mm` column). Make side-by-side videos with `python tools/replay_run.py --log logs/<run>.csv --side-by-side media/private/<video>.mp4 --out media/private/<name>.mp4`. Use `--offset` if the video doesn't start at the start pose.
2. **Control points:** predict them with the current `scene.py`, compare, report the error in mm, then refit with `python tools/check_frames.py --fit calibration/measurements.csv`.
3. **Table touch reading:** set `PLATE_THICKNESS` in `scene.py` (table top Z in Base = flange Z − pin length when touching).
4. **After any change to `scene.py`:**
   - `python -m pytest`, `python tools/make_table_map.py`, `python tools/make_frame_map.py`;
   - update `NOTES.md` and this file;
   - commit and push only when the user asks.

## Working conventions
- Lab values live at the top of `ur3e_bench/scene.py`, tagged [measured] / [scan] / [estimated] / [lab]. Keep new ones there.
- `policy.py` uses only the `Robot` interface: no MuJoCo calls in it.
- The user's environment is conda env `claude-work` (`~/miniconda3/envs/claude-work/bin/python`). On macOS the viewer needs `mjpython`.
- To show the user a simulation, open it in a new Terminal window: `osascript -e 'tell application "Terminal" to do script "cd ~/Documents/postdoc/Claude_tutorial/testing-ur3e && ~/miniconda3/envs/claude-work/bin/mjpython ..."'`.
