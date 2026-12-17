"""
    @Description: Draws the coordinate-frame map of the UR3e table for the lab, from the
                  values in scene.py, the measured points in calibration/measurements.csv
                  and the proposed control points in PROPOSED below:
                    calibration/frame_map.pdf  page 1: whole table + working area with the
                                               table, work (sim) and UR Base frames, the
                                               measured distances and the check points;
                                               page 2: frame-check checklist + record sheet
                    calibration/frame_map.png  page 1 only
                  A4 landscape, meant to be printed and taken to the robot. Rerun after
                  changing scene.py or the check points.

    @Usage:  python tools/make_frame_map.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: ur3e_bench, learning, tools

import csv
import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

from tools import check_frames as cf
from ur3e_bench import scenario
from ur3e_bench import scene

DETAIL = (-8, 75, -8, 134)   # table x lo, hi, y lo, hi (cm) of the detail map
PDF = cf.CALIB_DIR / "frame_map.pdf"
PNG = cf.CALIB_DIR / "frame_map.png"
A4 = (11.69, 8.27)
RED, GREEN, BLUE = "#d62728", "#2ca02c", "#1f5fbf"
TW, TL = scene.TABLE_SIZE[1] * 100, scene.TABLE_SIZE[0] * 100   # table width, length (cm)
BASE = scene.base_to_table(0, 0)                                  # base centre, table cm
BASE_R_CM = 6.4                                                   # UR3e base radius
# Proposed control points (hole_x, hole_y), reachable replacements for the lab's P4 (21, 16)
# and P5 (26, 39), which are ~0.55 m from the base, at the arm's limit. Not used in the fit.
PROPOSED = {"P4": (17, 20), "P5": (21, 37)}
LABEL_SHIFT = {"P5": (0.0, 8.0)}   # table cm, moves a label clear of its neighbours


def map_points():
    """[(name, (hole_x, hole_y), table cm, pendant X/Y mm, measured?)]: the points in
    measurements.csv that have a pendant reading, then PROPOSED with the sim's prediction."""
    pts = []
    with open(cf.TEMPLATE, newline="") as f:
        for r in csv.DictReader(f):
            if r["X_mm"].strip() and r["hole_x"].strip():
                h = (int(r["hole_x"]), int(r["hole_y"]))
                pts.append((r["point"], h, scene.hole_to_table(*h),
                            (float(r["X_mm"]), float(r["Y_mm"])), True))
    for name, h in PROPOSED.items():
        t = scene.hole_to_table(*h)
        pts.append((name, h, t, tuple(cf.expected_base_xy(t) * 1000), False))
    return pts


def P(x_cm, y_cm):
    """Table-frame (x, y) in cm -> plot (horizontal, vertical) = (table y, table x).
    The horizontal axis is reversed on every panel, so the robot's left is drawn left."""
    return y_cm, x_cm


def arrow(ax, start, vec, color, lw=2.2, ls="-", label=None, lab_off=(0, 0), fs=9, **kw):
    s = np.array(P(*start)), np.array(P(*(np.array(start) + vec)))
    ax.add_patch(FancyArrowPatch(*s, arrowstyle="-|>", mutation_scale=14, color=color, lw=lw,
                                 linestyle=ls, zorder=6, **kw))
    if label:
        ax.text(s[1][0] + lab_off[0], s[1][1] + lab_off[1], label, color=color, fontsize=fs,
                ha="center", va="center", weight="bold", zorder=7)


def frame(ax, origin, yaw, length, color_x, color_y, ls="-", names=("x", "y"), off=4, fs=9):
    """Draw x/y axes of a frame turned by yaw (rad, CCW from above) relative to the table."""
    ex = np.array([np.cos(yaw), np.sin(yaw)]) * length
    ey = np.array([-np.sin(yaw), np.cos(yaw)]) * length
    arrow(ax, origin, ex, color_x, ls=ls, label=names[0], lab_off=tuple(P(*(ex / length * off))), fs=fs)
    arrow(ax, origin, ey, color_y, ls=ls, label=names[1], lab_off=tuple(P(*(ey / length * off))), fs=fs)



def dim(ax, a, b, text, off=(0, 0), color="0.25", fs=8, rot=0):
    """Dimension line between two table points (cm)."""
    pa, pb = P(*a), P(*b)
    ax.annotate("", xy=pb, xytext=pa, arrowprops=dict(arrowstyle="<|-|>", color=color, lw=1,
                                                      shrinkA=0, shrinkB=0), zorder=5)
    m = (np.array(pa) + np.array(pb)) / 2 + np.array(off)
    ax.text(*m, text, fontsize=fs, color=color, ha="center", va="center", rotation=rot,
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9), zorder=5)


def robot(ax):
    c, s = np.cos(scene.PLATE_YAW), np.sin(scene.PLATE_YAW)
    h = scene.PLATE_SIZE * 50
    corners = [BASE + np.array([c * u - s * v, s * u + c * v]) for u, v in
               [(-h, -h), (h, -h), (h, h), (-h, h)]]
    ax.add_patch(Polygon([P(*k) for k in corners], fc="#3a4660", ec="k", lw=0.8, zorder=3))
    ax.add_patch(Circle(P(*BASE), BASE_R_CM, fc="#c9ccd1", ec="k", lw=0.8, zorder=4))


def table_outline(ax, lw=2.0):
    ax.add_patch(Rectangle((0, 0), TW, TL, fc="#e9ebee", ec="k", lw=lw, zorder=1))


def overview(ax):
    table_outline(ax)
    for x in range(0, int(TL) + 1, 10):
        ax.plot([0, TW], [x, x], color="0.85", lw=0.4, zorder=1)
    for y in range(0, int(TW) + 1, 10):
        ax.plot([y, y], [0, TL], color="0.85", lw=0.4, zorder=1)
    robot(ax)
    ax.add_patch(Circle(P(*BASE), 50, fill=False, ls="--", ec=BLUE, lw=0.8, zorder=2))
    ax.text(*P(BASE[0] + 40, BASE[1] - 2), "reach\n50 cm", color=BLUE, fontsize=6.5, ha="center")
    xlo, xhi, ylo, yhi = DETAIL
    ax.add_patch(Rectangle((ylo, xlo), yhi - ylo, xhi - xlo, fill=False, ec="0.3", ls=":", lw=1,
                           zorder=2))
    ax.text(*P(xhi + 2, TW / 2), "detail map", fontsize=7, color="0.3", ha="center", va="bottom")

    frame(ax, (0, 0), 0, 30, RED, GREEN, names=("x", "y"), off=6)
    ax.plot(*P(0, 0), "ko", ms=4, zorder=7)
    dim(ax, (0, -7), (TL, -7), f"{TL:.0f} cm  [estimated: 8 ft board]", rot=90)
    dim(ax, (TL + 7, 0), (TL + 7, TW), f"{TW:.0f} cm  [scan: 123]")
    ax.text(*P(-9.5, TW / 2 + 8), "NEAR EDGE (robot)", fontsize=7, ha="center", va="top", weight="bold")
    ax.text(*P(-3, -2), "origin", fontsize=7, ha="center", va="top")
    ax.text(*P(150, 3), "RIGHT EDGE", fontsize=7.5, ha="center", va="center", rotation=90, weight="bold")
    ax.text(*P(150, TW - 3), "LEFT EDGE", fontsize=7.5, ha="center", va="center", rotation=90, weight="bold")
    ax.text(*P(TL - 4, TW / 2), "FAR EDGE", fontsize=7.5, ha="center", va="top", weight="bold")
    ax.set_xlim(TW + 6, -16)
    ax.set_ylim(-17, TL + 16)
    ax.set_aspect("equal")
    ax.set_xticks([0, 40, 80, 120])
    ax.set_yticks(range(0, int(TL) + 1, 40))
    ax.tick_params(labelsize=7)
    ax.set_xlabel("table y (cm)", fontsize=8)
    ax.set_ylabel("table x (cm)", fontsize=8)
    ax.set_title("Whole table (to scale)", fontsize=10)


def detail(ax):
    xlo, xhi, ylo, yhi = DETAIL
    table_outline(ax, lw=2.5)
    for x in range(-10, 80, 5):
        ax.plot([0, TW], [x, x], color="0.72" if x % 10 == 0 else "0.86", lw=0.5, zorder=1)
    for y in range(0, int(TW) + 1, 5):
        ax.plot([y, y], [0, xhi], color="0.72" if y % 10 == 0 else "0.86", lw=0.5, zorder=1)
    robot(ax)
    for r in (scenario.REACH_MIN * 100, scenario.REACH_MAX * 100):
        ax.add_patch(Circle(P(*BASE), r, fill=False, ls="--", ec=BLUE, lw=0.8, zorder=2))
    ax.plot([], [], ls="--", lw=0.8, color=BLUE, label="top-down reach 19-46 cm")

    # frames: table (corner), work (= sim world), UR Base (assumed)
    frame(ax, (0, 0), 0, 12, RED, GREEN, names=("x", "y"), off=3)
    ax.text(*P(6, -1.5), "TABLE frame\n(scenarios, cm)", fontsize=7.5, ha="left", va="bottom",
            weight="bold", rotation=90)
    frame(ax, BASE, 0, 17, RED, GREEN, names=(None, None))
    ax.text(*P(BASE[0] + 15, BASE[1] - 2.2), "$x_w$", color=RED, fontsize=10, weight="bold")
    ax.text(*P(BASE[0] + 2.2, BASE[1] + 16), "$y_w$", color=GREEN, fontsize=10, weight="bold",
            ha="center")
    yaw = scene.BASE_YAW
    frame(ax, BASE, yaw, 25, BLUE, BLUE, ls=(0, (4, 2)), names=(None, "$Y_{UR}$"), off=3.5)
    ax.text(*P(24, 108), "WORK frame (sim world, m)\norigin: base centre, top of plate",
            fontsize=7.5, ha="center", va="top", weight="bold",
            bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85), zorder=7)
    ax.text(*P(BASE[0] + 23, BASE[1] - 2),
            f"$X_{{UR}}$  UR Base frame (pendant / RTDE)\n       BASE_YAW = {np.degrees(yaw):.2f}° [measured]",
            fontsize=7.5, ha="left", va="center", color=BLUE, weight="bold",
            bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85), zorder=7)
    ax.text(*P(xhi - 2.5, yhi - 2), "z points up in all frames.  Yaw + = counter-clockwise seen from above.",
            fontsize=7.5, ha="left", va="top", color="0.15",
            bbox=dict(fc="white", ec="0.6", pad=3), zorder=9)

    # measured distances
    by = BASE[1]
    dim(ax, (0, by), (BASE[0], by), "", color="k")
    ax.text(*P(BASE[0] / 2 + 3, by + 1.2), f"{scene.BASE_FROM_NEAR_EDGE * 1000:.1f} mm\n[measured]",
            fontsize=7.5, ha="right", va="center", bbox=dict(fc="white", ec="none", pad=0.5), zorder=6)
    ax.plot(*zip(P(BASE[0], by), P(2.5, by)), color="k", lw=0.6, ls=":")
    dim(ax, (2.5, 0), (2.5, by), f"{scene.BASE_FROM_RIGHT_EDGE * 1000:.1f} mm  (base centre to right edge) [measured]",
        color="k", fs=7.5)
    dim(ax, (2.5, by), (2.5, TW), f"{(scene.TABLE_SIZE[1] - scene.BASE_FROM_RIGHT_EDGE) * 1000:.0f} mm",
        color="k", fs=7.5)
    ax.text(*P(BASE[0] - 6, by - 17), f"plate {scene.PLATE_SIZE * 100:.0f} cm,\nturned "
            f"{np.degrees(scene.PLATE_YAW):.0f}°", fontsize=7, ha="center", va="top", color="0.25")
    ax.text(*P(-1.5, -1), "near-right corner (origin)", fontsize=7, ha="right", va="top")

    # scenario spots (light) and check points
    for name in scenario.available():
        sc = scenario.load(name)
        for kind, xy in (("start", sc.start_cm), ("target", sc.target_cm)):
            ax.plot(*P(*xy), marker="s" if kind == "start" else "o", ms=6, mfc="none",
                    mec="0.55", zorder=4)
    ax.plot([], [], "s", mfc="none", mec="0.55", label="scenario cube starts")
    ax.plot([], [], "o", mfc="none", mec="0.55", label="scenario targets")
    MEAS, PROP = ("#8a2be2", "#5b1a99"), ("#e07b00", "#9a4f00")   # marker, text colours
    for name, h, t, (X, Y), measured in map_points():
        mc, tc = MEAS if measured else PROP
        ax.plot(*P(*t), marker="+" if measured else "x", ms=14, mew=2.2, color=mc, zorder=8)
        head = f"{name}  hole ({h[0]}, {h[1]})" + ("" if measured else "  proposed")
        ur = (f"pendant X {X:.1f}, Y {Y:.1f} mm" if measured else f"sim: X {X:.0f}, Y {Y:.0f} mm")
        dx, dy = LABEL_SHIFT.get(name, (0.0, 0.0))
        ax.text(*P(t[0] + 2.0 + dx, t[1] + dy), f"{head}\ntable ({t[0]:.2f}, {t[1]:.2f}) cm\n{ur}",
                fontsize=6.8, ha="center", va="bottom", color=tc, weight="bold", linespacing=1.15,
                bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85), zorder=8)
    ax.plot([], [], "+", ms=10, mew=2, color=MEAS[0], label="calibration points (measured, used in fit)")
    ax.plot([], [], "x", ms=8, mew=2, color=PROP[0], label="proposed control points (not in fit)")
    ax.legend(loc="upper right", fontsize=7, framealpha=0.95, bbox_to_anchor=(0.995, 0.93))

    ax.set_xlim(yhi, ylo)
    ax.set_ylim(xlo, xhi)
    ax.set_aspect("equal")
    ax.set_xticks(range(0, yhi + 1, 10))
    ax.set_yticks(range(0, xhi + 1, 10))
    ax.tick_params(labelsize=7)
    ax.set_xlabel("table y (cm from the RIGHT edge, grows to the robot's left)", fontsize=8)
    ax.set_ylabel("table x (cm from the NEAR edge, away from the robot)", fontsize=8)
    # work-frame scales on the top and right
    top = ax.secondary_xaxis("top", functions=(lambda y: y / 100 - BASE[1] / 100,
                                                lambda w: (w + BASE[1] / 100) * 100))
    top.set_xlabel("work frame $y_w$ (m)", fontsize=8)
    top.tick_params(labelsize=7)
    right = ax.secondary_yaxis("right", functions=(lambda x: x / 100 - BASE[0] / 100,
                                                    lambda w: (w + BASE[0] / 100) * 100))
    right.set_ylabel("work frame $x_w$ (m)", fontsize=8)
    right.tick_params(labelsize=7)
    ax.set_title("Working area: frames, distances and calibration points (1 grid square = 5 cm)",
                 fontsize=10)


def page_map():
    fig = plt.figure(figsize=A4)
    ax1 = fig.add_axes([0.045, 0.09, 0.17, 0.81])
    ax2 = fig.add_axes([0.26, 0.09, 0.69, 0.81])
    overview(ax1)
    detail(ax2)
    fig.suptitle("UR3e bench: coordinate frames of the simulation (robot at the bottom, seen from above)",
                 fontsize=13, weight="bold", y=0.975)
    fig.text(0.5, 0.012,
             "TABLE frame: origin at the board's near-right corner, x away from the robot, y to its left (scenarios, cm).  "
             "WORK frame: same axes, origin at the base centre: x_w = x/100 - "
             f"{scene.BASE_FROM_NEAR_EDGE:.3f},  y_w = y/100 - {scene.BASE_FROM_RIGHT_EDGE:.3f} (m).\n"
             "UR Base frame (what the pendant and RTDE report): WORK frame turned by BASE_YAW about z. "
             f"Table top at z = {scene.TABLE_TOP_Z * 1000:.0f} mm (plate thickness, estimated).\n"
             f"Holes: hole_x from the near edge, hole_y from the right edge, hole (0, 0) at ({scene.HOLE_OFFSET_CM:g}, {scene.HOLE_OFFSET_CM:g}) cm, pitch {scene.HOLE_PITCH_CM:g} cm.  "
             f"[measured] = fit to pendant readings, [scan] = from the 3D scan (~1 cm). Generated {datetime.date.today()} from scene.py.",
             ha="center", va="bottom", fontsize=7.5, color="0.2")
    return fig


CHECKLIST = [
    ("Before you start", [
        "Trained operator at the pendant, e-stop in reach, reduced speed (speed slider 10-25 %).",
        "Installation > Mounting: standard table mount (tilt 0). Move tab: Feature = Base, units mm.",
        "Fix a pointer (pen, rod or printed cone) on the flange, on its axis. Measure its length L (flange face to tip).",
        "Installation > General > TCP: add TCP 'pointer' with Z = L (all else 0) and make it active.",
        "Find P1-P5 on the breadboard by hole number: hole_x from the NEAR edge, hole_y from the RIGHT edge, first hole = 0.",
        "Tape-measure: base centre to near edge and right edge, plate thickness, table width/length/height.",
    ]),
    ("Step 1: directions (2 min, no numbers)", [
        "Jog the tip to about 10 cm above P1. Press X+ for ~10 cm. Sim expects: straight AWAY from the near edge.",
        "Press Y+: sim expects toward the robot's LEFT. Z+: up. Y+ must be 90° counter-clockwise from X+ seen from above;",
        "+if it is clockwise, stop (wrong feature selected or a mirrored frame).",
        "Quick estimate: lower to the table, jog X+ 100 mm, measure the move along table x (dx) and y (dy):",
        "+BASE_YAW = atan2(dy, dx). Example: moving 94 mm away and 34 mm to the left gives +20°.",
    ]),
    ("Step 2: touch the points (15 min)", [
        "For each point: jog above it, tool pointing straight down (Rx, Ry, Rz ~ 0, 3.142, 0 or the 'Align' button),",
        "+lower slowly, finish in 1 mm steps until the tip just touches the cross. Write X, Y, Z (mm) and the six joint angles.",
        "Retract up before moving on. (With RTDE / MCP read-only access: getActualTCPPose and getActualQ give the same.)",
    ]),
    ("Step 3: fit and update the sim", [
        "python tools/check_frames.py --template, fill calibration/measurements.csv, then",
        "python tools/check_frames.py --fit calibration/measurements.csv --tcp-z-mm L",
        "RMS < 2 mm: good. 2-5 mm: check marks. > 5 mm: a point is wrong, re-measure it. Mirror warning: see step 1.",
        "Copy BASE_YAW, BASE_FROM_NEAR_EDGE / RIGHT_EDGE and PLATE_THICKNESS into scene.py (tag [measured]),",
        "+rerun --points (sim error ~ residual now), the tests, make_table_map.py / make_frame_map.py, both policies.",
        "Kinematics check in the same output: a few mm between DH and pendant is normal; tens of mm = wrong L.",
    ]),
]


def page_checklist():
    fig = plt.figure(figsize=A4)
    fig.suptitle("Checking the robot's coordinate frame against the simulation", fontsize=13,
                 weight="bold", y=0.975)
    y = 0.925
    for head, lines in CHECKLIST:
        fig.text(0.04, y, head, fontsize=10, weight="bold")
        y -= 0.027
        for ln in lines:
            code = ln.startswith("python")
            text = "   " + ln[1:] if ln.startswith("+") else ("     " + ln if code else "\u2022 " + ln)
            fig.text(0.055, y, text, fontsize=8.2, family="monospace" if code else None)
            y -= 0.023
        y -= 0.01

    # record sheet
    fig.text(0.04, y - 0.005, "Pointer length L = ______ mm     Date ________     PolyScope version ________     "
             "Base to near edge ______ mm     to right edge ______ mm     plate ______ mm",
             fontsize=8.2)
    ax = fig.add_axes([0.04, 0.02, 0.92, y - 0.06])
    ax.axis("off")
    cols = ["pt", "hole x, y", "sim expects\nX, Y, Z (mm)", "measured\nX (mm)", "measured\nY (mm)",
            "measured\nZ (mm)", "j1", "j2", "j3", "j4", "j5", "j6 (deg)"]
    rows = []
    for n, h, t, _, _ in map_points():
        X, Y = cf.expected_base_xy(t) * 1000
        rows.append([n, f"{h[0]}, {h[1]}", f"{X:.0f}, {Y:.0f}, {scene.TABLE_TOP_Z * 1000:.0f}"]
                    + [""] * 9)
    tb = ax.table(cellText=rows, colLabels=cols, loc="upper center", cellLoc="center",
                  colWidths=[0.04, 0.08, 0.12, 0.09, 0.09, 0.09] + [0.068] * 6)
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 2.1)
    for (r, _), cell in tb.get_celld().items():
        if r == 0:
            cell.set_facecolor("#e4e6e9")
    return fig


def main():
    cf.CALIB_DIR.mkdir(exist_ok=True)
    f1, f2 = page_map(), page_checklist()
    with PdfPages(PDF) as pdf:
        pdf.savefig(f1)
        pdf.savefig(f2)
    f1.savefig(PNG, dpi=200)
    print(f"Wrote {PDF.relative_to(cf.CALIB_DIR.parent)} and {PNG.relative_to(cf.CALIB_DIR.parent)}")


if __name__ == "__main__":
    main()
