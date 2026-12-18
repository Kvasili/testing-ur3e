# testing-ur3e: technical notes

Code locations (since 2026-12-15): core modules (`ur3e.py`, `scene.py`, `robot.py`, `policy.py`, `scenario.py`) are in `ur3e_bench/`, the learned policy (`env.py`, `mlp.py`, `train_policy.py`) in `learning/`, helper scripts in `tools/`. Current status: [HANDOFF.md](HANDOFF.md).

## Lab material (2026-12-08 / 12-10 / 12-11)

- `images/WhatsApp Image *.jpeg`: photos of the arm. The label reads **UR3e**, production date 07 Aug 2020, 11.2 kg, payload 3 kg, reach 500 mm. Two of the photos are identical. No gripper is mounted. There's a hexagonal 3D-printed part on the flange and pneumatic tubing along the arm.
- `images/Scaniverse 2026-12-08 142149/`: textured mesh of the bench (y-up, metres, 88k vertices). **The `.obj` header contains GPS coordinates, and the scan shows people at the bench.** Both are git-ignored; don't commit or publish them. The simulation doesn't load the scan; it only uses the numbers below.

## How the layout was measured from the scan

All of this is in `scene.py` (registration block) and reproducible from the raw `.obj`:

| Quantity | Value | How |
|---|---|---|
| Table top height | scan y = 0.939; floor at −0.011 → **0.95 m** above the floor | histogram of upward-facing triangles; table plane tilt 0.4° |
| Table orientation | near edge at **8.62°** in the scan's (x, −z) plane | line fit to the near edge (right edge gives ~11°, fewer points) |
| Base centre | scan (x, z) = **(0.325, 0.150)** | circle fit to the base column (r = 58 mm vs 64 mm real) and the centre of the 4 plate bolts agree within 1 cm |
| Base → near edge | **0.154 m** | perpendicular distance |
| Base → right edge | **0.831 m** | to the near-right corner |
| Table width | **1.23 m** (scan) → 1.22 m used (4 ft breadboard) | left edge from the scan is noisy (laptop, person) |
| Table length | > 1.9 m visible → **2.44 m** used (8 ft) | far end is outside the scan: **estimate** |
| Mounting plate | ~20 cm square, turned **23°** to the table, 5–10 mm thick → 10 mm used | bolt positions; thickness poorly resolved |

Check: with the scan aligned by these numbers, the base hole of the scanned plate sits on the simulated base and the near edge lands at x = −0.155 m.

Scan registration (to align the raw `.obj` again, y-up): table top at scan y = 0.939, base centre at scan (x, z) = (0.325, 0.150), near edge at 8.62°. Work-frame point = rotate (x − 0.325, −(z − 0.150)) by the edge angle, z = y − 0.939 − 0.010.

**The scene is an empty table on purpose (2026-12-11).** The scan also showed a red bowl, a white half-cylinder, a button box, a wiring box, a white roll and a laptop near the arm; an earlier version modelled them as collision boxes and showed the scan as a backdrop. Both were removed. On the real bench, clear the start and target areas and the path between them (the arm travels 20 cm above the table).

## The simulated robot

- **Kinematics:** Universal Robots' official UR3e DH parameters (d1 0.15185, a2 −0.24355, a3 −0.2132, d4 0.13105, d5 0.08535, d6 0.0921). `python ur3e.py` compares the MuJoCo chain with the DH model: 0.0000 mm and 1e-15 rotation error over 200 random poses. Joint zeros and directions match the UR controller, so joint angles can be copied from the pendant (allowing for `BASE_YAW`). The body layout follows Menagerie's UR5e, which is written in ROS `base_link` (turned 180° from the UR Base frame); `ur3e.py` turns it back.
- **Geometry:** cylinders and capsules sized like the real arm, not the CAD meshes. Masses from ur_description. Torque limits 56/56/28/12/12/12 Nm.
- **Control:** joint position servos (critically damped) with velocity feedforward, so the arm tracks a moving reference to < 0.1 mm like the UR controller does. Gravity compensation is on (`gravcomp`), as the controller does it.
- **Gripper:** generic parallel jaw, 0–80 mm opening, 20 N per finger, TCP 9 cm from the flange (1 cm above the fingertips), 0.5 kg. All values are in `ur3e.py` and need replacing once the lab picks or prints a gripper.
- **Grasp contacts:** the pads and the cube use hard contact impedance (`solimp` 0.99/0.999). With MuJoCo's default soft contacts the squeezed cube crept up to 12 mm out of the fingers during fast moves; now under 3 mm, and placement errors are around 1 mm.

## Learned policy

- Imitation learning, not RL: the expert in `env.py` makes every decision from the current observation only, so it can label any state the network reaches (DAgger). It approaches through a "funnel" (allowed height grows with the horizontal error) and never sends tiny actions, because a network can't imitate sharp switches or near-zero motions. The first versions did both and the trained network stalled just above the cube.
- Three things mattered for the result: the fine-scale input features (22% → 70% success), enough DAgger rounds (10 rounds → 92–94%), and a final fit on all the data.
- Results vary by a few percent with the seed and between DAgger rounds. More rounds or episodes usually help more than a bigger network.
- **Known failure (most of the remaining ~8%):** the expert grasps with the TCP up to 6 mm below the cube centre and keeps descending while it closes, so the cube can sit ~7 mm high in the fingers. At the target the network then sometimes stops a few millimetres short of putting the cube on the table and holds it until the episode times out (the cube is within ~1 mm of the target in x/y). Likely fix: grasp at the cube centre and stop descending once the fingers start closing, then retrain.
- Real-robot use: the policy needs the cube position. With fixed scenarios that is the known start position, then TCP + grasp offset while held. A camera comes later. The gripper's "fingers stopped" signal (opening speed) is in the observation; most real grippers report something similar (e.g. object detection).

## Open items / to verify on the real setup

1. ~~`BASE_YAW` and base position~~: measured 2026-12-15, see "Frame calibration" below. Still open: **the plate thickness / table height** in the Base frame (the three points were taken at one flange height, Z = 53 mm, not touching the table).
2. Tape-measure the base centre to the near and right edges (0.154 / 0.831 m from the scan), the plate thickness and the table size. Keep `[scan]` / `[estimated]` tags in `scene.py` up to date.
3. The gripper: model, TCP offset, stroke, force and mass. Set the payload and TCP in PolyScope to match.
4. The cube: size and mass (4 cm / 50 g assumed).
5. Driving the real robot: `URRobot` (robot.py) and `run_on_robot.py` use ur_rtde over Ethernet, robot in Remote Control mode, IP 192.168.1.142. No gripper yet: `run_on_robot.py` runs the scripted policy as an air demo (all heights +5 cm). Tested only against a stand-in for ur_rtde so far, not URSim or the robot. In simulation, with a bare flange, all waypoints are reachable and the lowest arm link stays at least 42 mm above the table.
6. The sim table is empty; the real bench isn't. Clear the start/target areas and the path between them before running.

## Test_0: first real-robot run (2026-12-12)

`Test_0/` is a starter kit from the lab: a joint-space test policy (`policy.py`: HOME arm-up → GOAL, ≤ 0.5 rad/s), run in MuJoCo (`simulate.py`, `ur3.xml`), then on the robot with ur_rtde `servoJ` (`run_on_robot.py`, 25 Hz policy, lookahead 0.1 s, gain 300). The logged run (`robot_trajectory.csv`) showed:
- **The robot is a UR3e and our `ur3e.py` kinematics match it**: the logged joint angles through the UR3e DH give the controller's logged TCP to 0.7 mm. The pendant TCP was at the flange (fitted offset 0.4 mm).
- **No sign flip between DH and the controller Base frame.** `Test_0/README.md` and `simulate.py` say x_robot = −x_sim; that's wrong, because `ur3.xml` already rotates its base 180°. `ur3.xml` is also a UR3 (CB3), not a UR3e (d4 and d6 differ): tool positions are up to 29 mm off for this arm.
- **servoJ behaves like a first-order lag of ≈ 0.11 s.** `act()` steps from the measured q, so that lag sets the speed: every joint moved at ≈ 0.15 rad/s, not 0.5. `Test_0/simulate_bench.py` (their policy, our UR3e bench model, the lag modelled) matches the logged run to 0.02 rad at every instant and the final TCP to 1 mm.
- With `BASE_YAW = 0`, GOAL puts the flange past the near table edge, about 29 cm above the plate, i.e. on the operator's side. That will move once `BASE_YAW` is measured.

## Frame calibration (2026-12-15)

- Data: `calibration/points-in-bench-frame.rtf`, `calibration/points-in-ur3e-frame.rtf` (lab), combined in `calibration/measurements.csv`. Bench positions were given as breadboard hole numbers; hole (0, 0) is 12.5 mm from the near and right edges (lab, 2026-12-15), so hole (i, j) = (12.5 + 25 i, 12.5 + 25 j) mm (`scene.HOLE_OFFSET_CM`, `scene.hole_to_table`); pendant X/Y/Z with Feature = Base and **TCP = flange** (the joint angles reproduce the readings through the DH model within 1 mm, tool pointing straight down), all at flange Z = 53 mm.
- **P1's X and Y were swapped in the bench file** (written 43, 16 holes; the pendant reading lands on holes 16, 43). With that corrected, P2-P3 and the others agree within 1 mm. The CSV holds the corrected value (holes 16, 43).
- Fit (`check_frames.py --fit calibration/measurements.csv`): residuals 1.1 / 0.9 / 0.3 mm, RMS 0.8 mm, no mirror. **BASE_YAW = +21.82°** (the plate is turned 23° on the scan, consistent), base centre **149.3 mm** from the near edge and **800.9 mm** from the right edge (scan said 154 / 831; a first fit that counted hole 0 at the corner gave 136.8 / 788.4). Now in `scene.py`; the sim predicts all three pendant readings within ~1 mm.
- With the old values (yaw 0) the sim was 11-14 cm off at these points. The first air-demo run on the robot (2026-12-15, video `20261215_151405.mp4`, not in git) therefore visited spots about 9-14 cm away from the intended table positions; it showed the moves are reachable and safe, not where they land. The UR Base poses for s1 changed from (46, -301) / (376, 179) mm to (-37, -263) / (447, 60) mm.
- In that video a blue 3D-printed part with a pin (~5-6 cm, length to be confirmed) is on the flange. `run_on_robot.py` needs `--tool-length-mm` for it, otherwise all heights refer to the flange.
- Verification scenarios `s4_p1_to_p3`, `s5_p2_to_p3` (same holes; checks the software chain end to end, not the fit). Two more points have been requested from the lab for an independent check (points not used in the fit).
- Scripted policy unchanged (5/5, 0.8 mm); learned policy 28/30 on s1-s3 with the new base (as before), no retraining needed.

## s4 / s5 on the robot (2026-12-17)

- The lab ran s4 (P1 → P3) and s5 (P2 → P3) as air demos with the calibrated frame. Videos: `media/private/scenario s4.MOV`, `scenario s5.MOV` (recorded 2026-12-17, tripod front-right of the robot, not in git). No robot logs or top-down photos yet.
- Side-by-side videos: `media/private/s4_side_by_side.mp4`, `s5_side_by_side.mp4`, made with `tools/replay_run.py --camera 2026-12-17`. The replay uses the planned poses of a fresh `--sim` log (same calibration as the version the lab ran). Without the real logs, these are the planned commands, not the logged ones.
- Video timing: the replay starts 1.8 s (s4) and 3.2 s (s5) into the real video, from the start of carry, the end of carry and the start of retreat (agree within 0.5 s). The slow moves (15 mm/s) barely show in the motion signal.
- Camera `2026-12-17` was fitted to 5 landmarks (flange over P1 high and low, P2 low, P3 low, base centre): residuals ≤ 10 px at 960x540, 30° vertical field of view. Overlays of the render on the real frames match the arm link by link.
- What the videos show: the arm follows the planned path and posture throughout, with no stops. Whether the pin is centred over each hole to a few mm needs the top-down photos or the logs.
- **s6 (P4 (17, 20) → P5 (21, 37)), same day:** video `media/private/scenario s6.MOV`, side-by-side `s6_side_by_side.mp4` (replay starts 0.9 s into the video). The tripod moved a few cm: camera preset `2026-12-17-s6`, fitted to the flange over P4 and P5 (high and low) and the base, within 5 px, field of view fixed at 29.9°. The arm follows the plan, no stops.
- From this camera (16° above the table), the video can't tell whether the pin is over the hole to a few mm: 1 px is about 0.7 mm across the view but about 2.5 mm along it, and a pin tip h above the table appears about 3.5 h further away. The s5 frame at P2 suggests the pin tip is about 20 mm above the table at flange Z 60 mm, i.e. pin + adapter about 50 mm (table top at -10 mm assumed).
- Small screws stand on the table near the points. Projected through the fitted camera, the model's P1 and P3 holes land on screws; at P2, P4 and P5 the nearest screw is about one hole row closer to the camera. Unknown whether the lab placed them as hole markers (P2 was measured to 0.9 mm, so its screw is probably not in the P2 hole): ask before reading anything into it.

- **P4 / P5 pendant readings (2026-12-17, photos `calibration/pendant_P4.jpeg`, `pendant_P5.jpeg`):** P4 X 160.35, Y -374.84, Z 52.99 mm, joints 94.29 / -43.24 / 97.84 / -144.69 / -90.02 / 26.24°; P5 X 411.16, Y -17.48, Z 53.00 mm, joints 158.88 / -42.69 / 96.48 / -143.88 / -90.02 / 90.82°. They equal the model's predicted coordinates to 0.02 mm, and the tool orientation is exactly the one the scripts command (Rx, Ry, Rz = 0.595, 3.085, 0), so the arm was driven to the predicted pose, not jogged to the hole by eye. **Not an independent check and not added to the fit** (it would only make the fit look better). What's still needed: at that pose, was the pin centred over the hole, and if not, how far off. The joint angles through the DH model give the pendant position within 1.0-1.1 mm, as for P1-P3.
- The 2026-12-15 run, recomputed with the current calibration: the s1 commands landed 10.4 cm (pick) and 13.8 cm (place) from the intended table positions. This is computed (old commands through the new frame), not measured on the bench.

## Sim-to-real gaps

- Arm geometry is approximate (cylinders); kinematics are exact.
- The gripper is generic; finger friction and compliance are guesses.
- The cube pose is ground truth in sim.
- The table is a flat box at the measured height; the objects on the real bench aren't modelled.
