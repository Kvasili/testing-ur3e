"""
    @Description: Pick-and-place scenarios: fixed start and target positions for the cube,
                  stored as JSON files in scenarios/ and given in the TABLE frame (cm from
                  the breadboard's near-right corner, see scene.py), so the same numbers
                  can be marked on the real table with a tape measure or by counting holes.

                  JSON format:
                  {
                    "name": "s1_right_to_left",
                    "description": "...",
                    "frame": "table", "units": "cm",
                    "start":  {"x": 20.0, "y": 53.0, "yaw_deg": 0.0},
                    "target": {"x": 53.0, "y": 101.0}
                  }

                  Or in breadboard holes ("units": "holes", hole (0, 0) = first hole at the
                  near-right corner, see scene.hole_to_table):
                    "start": {"x": 16, "y": 43}, "target": {"x": 7, "y": 16}

                  load() refuses positions off the table or outside the arm's top-down
                  reach.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ur3e_bench import scene

SCENARIO_DIR = Path(__file__).resolve().parents[1] / "scenarios"
EDGE_MARGIN_CM = 4.0       # cube centre must stay this far inside the table edges
# m from the base axis: inside REACH_MIN a turned cube would overlap the mounting plate
# (corners at 0.14 m); beyond REACH_MAX top-down grasps fail (see the table map).
REACH_MIN, REACH_MAX = 0.19, 0.46


@dataclass
class Scenario:
    name: str
    description: str
    start_cm: tuple       # table frame (cm)
    start_yaw_deg: float
    target_cm: tuple      # table frame (cm)
    path: Path

    @property
    def start_xy(self) -> np.ndarray:   # work frame (m)
        return scene.table_to_base(*self.start_cm)

    @property
    def start_yaw(self) -> float:       # rad
        return np.radians(self.start_yaw_deg)

    @property
    def target_xy(self) -> np.ndarray:  # work frame (m)
        return scene.table_to_base(*self.target_cm)


def check_position(label: str, xy_cm, where: str = "") -> None:
    x, y = xy_cm
    size_cm = (scene.TABLE_SIZE[0] * 100, scene.TABLE_SIZE[1] * 100)
    if not (EDGE_MARGIN_CM <= x <= size_cm[0] - EDGE_MARGIN_CM
            and EDGE_MARGIN_CM <= y <= size_cm[1] - EDGE_MARGIN_CM):
        raise ValueError(f"{where}{label} ({x}, {y}) cm is not at least {EDGE_MARGIN_CM} cm "
                         f"inside the {size_cm[0]:.0f} x {size_cm[1]:.0f} cm table")
    xy = scene.table_to_base(x, y)
    r = np.linalg.norm(xy)
    if not REACH_MIN <= r <= REACH_MAX:
        raise ValueError(f"{where}{label} ({x}, {y}) cm is {r:.2f} m from the robot base; "
                         f"top-down grasps need {REACH_MIN}-{REACH_MAX} m")


def available() -> list[str]:
    return sorted(p.stem for p in SCENARIO_DIR.glob("*.json"))


def _resolve(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.suffix == ".json" and p.exists():
        return p
    names = available()
    if name_or_path in names:
        return SCENARIO_DIR / f"{name_or_path}.json"
    matches = [n for n in names if n.startswith(name_or_path)]  # e.g. "s2" -> "s2_..."
    if len(matches) == 1:
        return SCENARIO_DIR / f"{matches[0]}.json"
    raise ValueError(f"Unknown scenario {name_or_path!r}. Available: {', '.join(names)}")


def load(name_or_path: str) -> Scenario:
    path = _resolve(name_or_path)
    cfg = json.loads(path.read_text())
    units = cfg.get("units", "cm")
    if cfg.get("frame", "table") != "table" or units not in ("cm", "holes"):
        raise ValueError(f"{path.name}: only frame 'table' with units 'cm' or 'holes' is supported")

    def cm(p):
        xy = (float(p["x"]), float(p["y"]))
        return tuple(float(v) for v in scene.hole_to_table(*xy)) if units == "holes" else xy

    sc = Scenario(
        name=cfg.get("name", path.stem),
        description=cfg.get("description", ""),
        start_cm=cm(cfg["start"]),
        start_yaw_deg=float(cfg["start"].get("yaw_deg", 0.0)),
        target_cm=cm(cfg["target"]),
        path=path,
    )
    check_position("start", sc.start_cm, f"{path.name}: ")
    check_position("target", sc.target_cm, f"{path.name}: ")
    return sc
