"""
    @Description: Draws scenarios/table_map.png: the part of the breadboard the UR3e can
                  reach, seen from above with the robot at the bottom. Shows the table
                  frame (cm, from the near-right corner), the work frame (m, at the robot
                  base), the reach ring for top-down grasps and every scenario
                  (squares = cube starts, rings = targets). Rerun after changing scenarios
                  or scene.py.

    @Usage:  python tools/make_table_map.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: ur3e_bench, learning, tools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

from ur3e_bench import scenario
from ur3e_bench import scene

OUT = scenario.SCENARIO_DIR / "table_map.png"
VIEW_X = (-0.16, 0.56)   # work-frame x range shown (m)
VIEW_Y = (-0.56, 0.44)   # work-frame y range shown (m)


def to_plot(xy):
    """Work-frame (x, y) -> plot coordinates (table cm): horizontal = table y, vertical = x."""
    t = scene.base_to_table(*xy)
    return t[1], t[0]


def main():
    fig, ax = plt.subplots(figsize=(10, 7.6))
    (y0, x0), (y1, x1) = to_plot((VIEW_X[0], VIEW_Y[0])), to_plot((VIEW_X[1], VIEW_Y[1]))
    ax.set_facecolor("#e4e6e9")  # breadboard
    ax.set_xlim(max(y0, y1), min(y0, y1))   # table y grows to the left (robot's left)
    ax.set_ylim(min(x0, x1), max(x0, x1))

    # table edge, plate, base
    ax.axhline(0, color="k", lw=2)
    left = scene.TABLE_SIZE[1] * 100
    ax.axvline(left, color="k", lw=2)
    ax.axvspan(left, max(y0, y1), color="white")  # off the table
    ax.text(left - 1, 66, "left edge", fontsize=8, rotation=90, va="top")
    ax.text(scene.base_to_table(0, 0)[1] - 25, 1, "near edge of the table", fontsize=8, va="bottom")
    c, s = np.cos(scene.PLATE_YAW), np.sin(scene.PLATE_YAW)
    hp = scene.PLATE_SIZE / 2
    corners = [to_plot((c * px - s * py, s * px + c * py)) for px, py in
               [(-hp, -hp), (hp, -hp), (hp, hp), (-hp, hp)]]
    ax.add_patch(Polygon(corners, fc="#2b3550", ec="k", alpha=0.9))
    ax.add_patch(Circle(to_plot((0, 0)), 6.4, fc="#c8ccd0", ec="k"))

    # reach ring
    for r, ls in ((scenario.REACH_MIN, "--"), (scenario.REACH_MAX, "--")):
        ax.add_patch(Circle(to_plot((0, 0)), r * 100, fill=False, ls=ls, ec="tab:blue", lw=1.2))
    ax.text(*to_plot((0.36, -0.31)), "top-down reach\n(0.19-0.46 m)", color="tab:blue",
            fontsize=8, ha="center")

    # scenarios
    colors = plt.cm.tab10.colors
    for k, name in enumerate(scenario.available()):
        sc = scenario.load(name)
        col = colors[(k + 2) % 10]
        sx, sy = to_plot(sc.start_xy)
        tx, ty = to_plot(sc.target_xy)
        ax.add_patch(Rectangle((sx - 2, sy - 2), 4, 4, angle=sc.start_yaw_deg, rotation_point="center",
                               fc=col, ec="k"))
        ax.add_patch(Circle((tx, ty), 3, fill=False, ec=col, lw=2.5))
        ax.annotate("", (tx, ty), (sx, sy), arrowprops=dict(arrowstyle="->", color=col, lw=1, ls=":"))
        label = name.split("_")[0].upper()
        ax.text(sx, sy - 4.5, f"{label} start\n{sc.start_cm}", fontsize=7, ha="center", va="top")
        ax.text(tx, ty + 4, f"{label} target\n{sc.target_cm}", fontsize=7, ha="center", va="bottom")

    # frames
    o = to_plot((0, 0))
    ax.annotate("", (o[0], o[1] + 12), o, arrowprops=dict(arrowstyle="->", lw=2))
    ax.annotate("", (o[0] + 12, o[1]), o, arrowprops=dict(arrowstyle="->", lw=2))
    ax.text(o[0] + 1, o[1] + 13, "x (work, m)", fontsize=8)
    ax.text(o[0] + 13, o[1] - 3, "y", fontsize=8)
    ax.set_xlabel("table y (cm from the right edge, grows to the robot's left)")
    ax.set_ylabel("table x (cm from the near edge)")
    ax.set_title("UR3e table, top view (robot at the bottom). Squares: cube starts, rings: targets",
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(OUT, dpi=130)
    print(f"Wrote {OUT.relative_to(scene.ROOT)}")


if __name__ == "__main__":
    main()
