"""
    @Description: Checks that the simulation's coordinate frames match the real UR3e.

                  The sim assumes (scene.py): the robot base centre is BASE_FROM_NEAR_EDGE /
                  BASE_FROM_RIGHT_EDGE from the table's near-right corner, the UR Base frame
                  is turned by BASE_YAW relative to the table, and the table top is at
                  TABLE_TOP_Z in the Base frame. The operator touches marked points on the
                  table with a pointer on the flange and writes down the TCP pose the
                  pendant shows (Move tab, Feature = Base). This script compares those
                  readings with the sim and estimates the real values.

                  --points   prints the check points and where the sim expects them
                             (UR Base frame, mm), to compare with the pendant.
                  --fit CSV  fits BASE_YAW, the base position and the table height to the
                             readings, reports residuals and, if joint angles were recorded,
                             checks the arm's kinematics too.
                  --template writes an empty measurement sheet (calibration/measurements.csv).

                  Procedure: calibration/CHECK_FRAMES.md.

    @Usage:  python tools/check_frames.py --points
             python tools/check_frames.py --template
             python tools/check_frames.py --fit calibration/measurements.csv --tcp-z-mm 120
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: ur3e_bench, learning, tools

import argparse
import csv

import numpy as np

from ur3e_bench import scene
from ur3e_bench import ur3e

CALIB_DIR = Path(__file__).resolve().parents[1] / "calibration"
TEMPLATE = CALIB_DIR / "measurements.csv"

# Points to mark on the table (table frame, cm from the near-right corner). Spread around
# the robot so the fit sees the rotation well; all within comfortable top-down reach and
# clear of the mounting plate.
CHECK_POINTS = {
    "P1": (45.0, 85.0),    # straight ahead
    "P2": (30.0, 55.0),    # front right
    "P3": (30.0, 110.0),   # front left
    "P4": (50.0, 65.0),    # far right
    "P5": (15.0, 50.0),    # beside the robot, right
}
HOVER_MM = 50.0            # suggested first approach height above the table

# Bench position: either hole numbers (hole_x from the near edge, hole_y from the right
# edge, first hole = 0, see scene.hole_to_table) or table_x_cm / table_y_cm.
COLUMNS = ["point", "hole_x", "hole_y", "table_x_cm", "table_y_cm", "X_mm", "Y_mm", "Z_mm",
           "j1_deg", "j2_deg", "j3_deg", "j4_deg", "j5_deg", "j6_deg"]


def rot2(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def expected_base_xy(table_cm) -> np.ndarray:
    """Where the sim expects a table point in the UR Base frame (m), with the current
    BASE_YAW and base position from scene.py."""
    return scene.work_to_ur_base([*scene.table_to_base(*table_cm), 0.0])[:2]


def down_rotvec(base_yaw: float = scene.BASE_YAW) -> np.ndarray:
    """Rotation vector (Rx, Ry, Rz) the pendant shows for a tool pointing straight down
    with sim yaw 0: Rz(-base_yaw) @ R_DOWN, a half turn about a horizontal axis. The
    pendant may show the equivalent opposite vector (e.g. Ry = -pi)."""
    return np.pi * np.array([np.sin(base_yaw / 2), np.cos(base_yaw / 2), 0.0])


def print_points() -> None:
    print(f"Sim assumptions (scene.py): base {scene.BASE_FROM_NEAR_EDGE * 1000:.0f} mm from the "
          f"near edge, {scene.BASE_FROM_RIGHT_EDGE * 1000:.0f} mm from the right edge, "
          f"BASE_YAW {np.degrees(scene.BASE_YAW):.1f} deg, table top Z "
          f"{scene.TABLE_TOP_Z * 1000:.0f} mm in the Base frame.\n")
    print("Expected pendant readings (Feature = Base, TCP = pointer tip) when the tip touches "
          "each point.\nOnly valid if the assumptions above are right: compare, don't drive "
          "there blind.\n")
    print(f"{'pt':4}{'table x,y (cm)':>16}{'X (mm)':>10}{'Y (mm)':>10}{'Z (mm)':>10}"
          f"{'dist (mm)':>11}")
    for name, t in CHECK_POINTS.items():
        X, Y = expected_base_xy(t) * 1000
        print(f"{name:4}{t[0]:>8.1f},{t[1]:>6.1f}{X:>10.1f}{Y:>10.1f}"
              f"{scene.TABLE_TOP_Z * 1000:>10.1f}{np.hypot(X, Y):>11.0f}")
    rv = down_rotvec()
    print(f"\nTool pointing straight down: Rx, Ry, Rz ~ {rv[0]:.3f}, {rv[1]:.3f}, {rv[2]:.3f} rad "
          f"(approach each point from Z = {scene.TABLE_TOP_Z * 1000 + HOVER_MM:.0f} mm).")


def write_template(path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for name, (x, y) in CHECK_POINTS.items():
            w.writerow([name, "", "", x, y] + [""] * (len(COLUMNS) - 5))
    print(f"Wrote {path}: fill in X/Y/Z (mm) and, if you can, the six joint angles (deg).")


def read_measurements(path: Path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if not r.get("X_mm", "").strip():
                continue
            if r.get("hole_x", "").strip():
                t = scene.hole_to_table(float(r["hole_x"]), float(r["hole_y"])) / 100
            else:
                t = np.array([float(r["table_x_cm"]), float(r["table_y_cm"])]) / 100
            p = np.array([float(r["X_mm"]), float(r["Y_mm"]), float(r["Z_mm"])]) / 1000
            j = [r.get(f"j{i}_deg", "").strip() for i in range(1, 7)]
            q = np.radians([float(v) for v in j]) if all(j) else None
            rows.append((r["point"], t, p, q))
    return rows


def fit_planar(table_xy: np.ndarray, base_xy: np.ndarray):
    """Least-squares rotation + shift with base = R @ table + c (2D Kabsch).
    Returns R, c and whether the best fit needed a mirror (axes flipped)."""
    a0, b0 = table_xy.mean(0), base_xy.mean(0)
    H = (table_xy - a0).T @ (base_xy - b0)
    U, _, Vt = np.linalg.svd(H)
    mirrored = np.linalg.det(Vt.T @ U.T) < 0
    R = Vt.T @ np.diag([1, -1 if mirrored else 1]) @ U.T
    return R, b0 - R @ a0, mirrored


def fit(path: Path, tcp_z_mm: float) -> None:
    rows = read_measurements(path)
    if len(rows) < 2:
        raise SystemExit("Need at least 2 measured points (3+ recommended, not in a line).")
    names = [r[0] for r in rows]
    T = np.array([r[1] for r in rows])          # table frame (m)
    P = np.array([r[2] for r in rows])          # UR Base frame (m)

    R, c, mirrored = fit_planar(T, P[:, :2])
    if mirrored:
        print("WARNING: the readings fit best with one axis MIRRORED. Check that the table "
              "points were marked with x away from the robot and y to the robot's LEFT, and "
              "that the pendant shows Feature = Base.\n")
    # base = Rz(-BASE_YAW) (table - base_pos)  =>  R = Rz(-BASE_YAW), c = -R base_pos
    base_yaw = -np.arctan2(R[1, 0], R[0, 0])
    base_pos = -R.T @ c                          # base centre in the table frame (m)
    resid = (T @ R.T + c) - P[:, :2]
    table_z = P[:, 2].mean()

    print(f"{len(rows)} points: {', '.join(names)}\n")
    print(f"{'pt':4}{'measured X,Y (mm)':>22}{'sim expected (mm)':>22}{'sim error':>11}"
          f"{'fit residual':>14}")
    for (name, t, p, _), r in zip(rows, resid):
        e = expected_base_xy(t * 100)
        print(f"{name:4}{p[0] * 1000:>11.1f},{p[1] * 1000:>9.1f}{e[0] * 1000:>12.1f},"
              f"{e[1] * 1000:>9.1f}{np.linalg.norm(e - p[:2]) * 1000:>9.1f} mm"
              f"{np.linalg.norm(r) * 1000:>10.1f} mm")

    rms = np.sqrt((resid ** 2).sum(1).mean()) * 1000
    print(f"\nFit RMS residual {rms:.1f} mm "
          f"({'good' if rms < 2 else 'check the marks/readings' if rms < 5 else 'BAD: a point is wrong'})")
    print("\nEstimated real values (put them in scene.py):")
    print(f"  BASE_YAW             = np.radians({np.degrees(base_yaw):.2f})   "
          f"# now {np.degrees(scene.BASE_YAW):.2f}")
    print(f"  BASE_FROM_NEAR_EDGE  = {base_pos[0]:.4f}   # now {scene.BASE_FROM_NEAR_EDGE:.4f}")
    print(f"  BASE_FROM_RIGHT_EDGE = {base_pos[1]:.4f}   # now {scene.BASE_FROM_RIGHT_EDGE:.4f}")
    print(f"  table top Z in Base  = {table_z * 1000:.1f} mm (spread "
          f"{np.ptp(P[:, 2]) * 1000:.1f} mm) -> PLATE_THICKNESS = {-table_z:.4f}   "
          f"# now {scene.PLATE_THICKNESS:.4f}")
    if np.ptp(P[:, 2]) > 0.004:
        print("  NOTE: Z varies by more than 4 mm: table not level with the robot, or the "
              "pointer did not touch the same way at every point.")

    with_q = [(n, p, q) for n, _, p, q in rows if q is not None]
    if with_q:
        print(f"\nKinematics check (joint angles -> official DH model, pointer "
              f"{tcp_z_mm:.0f} mm along the flange z axis):")
        for n, p, q in with_q:
            tip = (ur3e.dh_fk(q) @ np.array([0, 0, tcp_z_mm / 1000, 1]))[:3]
            print(f"  {n}: DH {tip[0] * 1000:7.1f} {tip[1] * 1000:7.1f} {tip[2] * 1000:7.1f}   "
                  f"pendant {p[0] * 1000:7.1f} {p[1] * 1000:7.1f} {p[2] * 1000:7.1f}   "
                  f"diff {np.linalg.norm(tip - p) * 1000:5.1f} mm")
        print("  A few mm is normal (each robot is factory-calibrated slightly differently "
              "from the nominal DH). Tens of mm: wrong TCP length or joint sign/zero.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--points", action="store_true", help="print check points and expected readings")
    g.add_argument("--template", action="store_true", help="write an empty measurement sheet")
    g.add_argument("--fit", type=Path, metavar="CSV", help="fit the frames to measured readings")
    ap.add_argument("--tcp-z-mm", type=float, default=0.0,
                    help="pointer length from the flange (mm), for the kinematics check")
    args = ap.parse_args()
    if args.points:
        print_points()
    elif args.template:
        write_template(TEMPLATE)
    else:
        fit(args.fit, args.tcp_z_mm)


if __name__ == "__main__":
    main()
