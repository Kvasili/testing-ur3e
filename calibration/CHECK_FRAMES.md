# Checking the UR3e's coordinate frame against the simulation

The policy works in the simulation's **work frame**: origin at the robot base centre, x away from the near table edge, y to the robot's left, z up. The real robot reports and takes positions in its own **UR Base frame**, and the scenarios are in the **table frame** (cm from the near-right corner). This check measures how the three frames really sit, so that a point in the sim lands on the same spot of the real table.

Print `frame_map.pdf`: page 1 is the map, page 2 the checklist and a record sheet. `python tools/check_frames.py --points` prints the same expected values.

## What the sim assumes (scene.py) and what this check measures

| Value | Sim now | Source | Measured by |
|---|---|---|---|
| `BASE_YAW`: UR Base X axis vs table x axis | 0° | unknown | Step 1 (rough), step 3 (fit) |
| `BASE_FROM_NEAR_EDGE` | 154 mm | scan, about 1 cm | tape measure + fit |
| `BASE_FROM_RIGHT_EDGE` | 831 mm | scan, about 1 cm | tape measure + fit |
| `PLATE_THICKNESS` (table top is at Z = −thickness in the Base frame) | 10 mm | estimated | Z of the touched points |
| Arm kinematics (official UR3e DH) | exact in sim | UR | joint angles vs pendant pose |

The mounting plate is turned 23° to the table, so the robot is probably turned too. Don't expect `BASE_YAW` to be 0.

## Before you start

- A trained operator is at the pendant, the e-stop is within reach, and the speed is reduced (speed slider 10–25 %).
- **Installation → Mounting**: standard table mount (tilt 0). **Move tab**: Feature = **Base**, units mm.
- **Pointer instead of a gripper**: fix a pen, rod or printed cone on the flange, on its axis. Measure its length L from the flange face to the tip.
  - **Installation → General → TCP**: add a TCP "pointer" with Z = L and everything else 0, and make it the active TCP. The pendant then shows the tip position.
- **Mark the check points P1–P5** (table cm, on the map) with small cross stickers. Measure x from the near edge and y from the right edge with a tape measure; use the board's real edge, not the hole grid.
- **Tape-measure**: base centre to the near edge and to the right edge, plate thickness, and table width, length and height. Write them on the record sheet.

## Step 1: directions (2 minutes, no numbers)

1. Jog the tip to about 10 cm above P1.
2. Press **X+** for about 10 cm. The sim expects the tip to move straight away from the near edge, parallel to the right edge.
3. Press **Y+**. The sim expects the robot's left. **Z+** goes up.
4. Seen from above, Y+ must be 90° counter-clockwise from X+. If it's clockwise, stop: the wrong feature is selected or a frame is mirrored.
5. **Rough angle**: lower the tip to the table, mark the spot, jog X+ by exactly 100 mm and mark again. Measure how far it moved along the table x (dx) and y (dy):
   **BASE_YAW = atan2(dy, dx)**. For example, 94 mm away and 34 mm to the left gives +20°; a move to the right gives a negative angle.

## Step 2: touch the points (15 minutes)

For each of P1–P5:
1. Jog above the point with the tool pointing straight down: Rx, Ry, Rz ≈ 0, 3.142, 0, or use the Move tab's Align button.
2. Lower slowly; finish in 1 mm steps until the tip just touches the centre of the cross.
3. Write down X, Y, Z (mm) from the Move tab (Feature = Base) and the six joint angles (degrees) from the same screen.
4. Retract up before moving to the next point.

With read-only RTDE or MCP access, `getActualTCPPose()` (metres) and `getActualQ()` (radians) give the same numbers without typing. Convert them to mm and degrees for the sheet.

## Step 3: fit and update the simulation

```
python tools/check_frames.py --template          # creates calibration/measurements.csv
# fill in X_mm, Y_mm, Z_mm and j1..j6_deg
python tools/check_frames.py --fit calibration/measurements.csv --tcp-z-mm L
```

The fit finds the rotation and shift between the table points and the pendant readings. It prints:
- **For each point**: the sim's current prediction, the error, and the fit residual.
- **Fit RMS residual**:

  | RMS | Meaning |
  |---|---|
  | < 2 mm | good |
  | 2–5 mm | check the marks |
  | > 5 mm | a point was marked or read wrong: re-measure it |

  A **mirror warning** means x and y don't match the table convention; see step 1.
- **Estimated `BASE_YAW`, `BASE_FROM_NEAR_EDGE`, `BASE_FROM_RIGHT_EDGE`, `PLATE_THICKNESS`**. Compare the base position with the tape measure: they should agree within a few mm.
- **Kinematics check**: the official DH model applied to your joint angles, compared with the pendant pose.
  - **A few mm**: normal, since every robot has its own factory calibration.
  - **Tens of mm**: wrong pointer length L, or a different TCP active.

Then:
1. Put the four values into the lab-values block at the top of `ur3e_bench/scene.py` and change their tags to `[measured]`. `HOME_Q` adjusts itself to `BASE_YAW`.
2. Run `python tools/check_frames.py --points` again. The "sim expected" values should now match the readings to within the residual.
3. Rerun `python -m pytest`, `python tools/make_table_map.py` and `python tools/make_frame_map.py`.
4. Rerun both policies (`run_experiment.py --policy scripted / learned`). Retrain if the learned one gets worse; the base position moves the scenarios relative to the robot.

## Step 4 (later, once `URRobot` exists): dry run

Run a scenario's waypoints on the real arm with the pointer:
1. 20 cm above the table first: the tip should be over the start and target crosses.
2. Then 5 cm above the table.
3. Only then with the gripper and the cube.

## Alternative cross-check on the pendant

PolyScope can teach the table itself as a **Plane feature**: Installation → Features → Plane.
1. Teach the origin at P5, then a point along table +x, then a point toward table +y.
2. The feature's pose in Base then gives the table rotation directly: its Rz should match `BASE_YAW`.
3. Jogging with Feature = this plane moves along the table edges.
