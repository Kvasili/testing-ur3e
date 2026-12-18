"""
    @Description: Replays commands that were sent to the real UR3e, in the calibrated MuJoCo
                  scene, to compare the simulation with a video of the real run.

                  The commands are UR Base poses (what moveL received). Base poses are
                  robot coordinates, so the simulated arm makes the same motion as the
                  real one, and the current calibration (scene.py, read only) puts the
                  bench where it really is. The orange cube and the green disc mark where
                  the low points of the run landed on the bench.

                  Default: the run in the video of 2026-12-15 (20261215_151405.mp4):
                  scenario s1 as planned BEFORE the frame calibration (BASE_YAW 0, base
                  154 / 831 mm), so it went to spots about 10-14 cm from s1's intended
                  positions. Its exact commands are in VIDEO_RUN_2026_12_15 below (from the
                  dry run of that version; bare flange, no --tool-length-mm).
                  --log replays the planned poses of any robot_run.csv instead (the sim
                  logs of run_on_robot.py --sim hold the same planned poses).
                  --camera picks the viewpoint of the video (CAMERAS below).

    @Usage:  mjpython tools/replay_run.py                         # video run of 2026-12-15, viewer
             python tools/replay_run.py --render replay.mp4      # offscreen MP4, video camera angle
             python tools/replay_run.py --side-by-side media/private/20261215_151405.mp4
             mjpython tools/replay_run.py --log logs/robot_run_<...>.csv   # replay a later run's log
             python tools/replay_run.py --log logs/<s4 log>.csv --camera 2026-12-17 \
                 --side-by-side "media/private/scenario s4.MOV" --offset 1.8 \
                 --out media/private/s4_side_by_side.mp4
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: ur3e_bench, learning, tools

import argparse
import csv
import subprocess
import tempfile
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ur3e_bench import scene
from ur3e_bench.policy import FAST, SLOW
from ur3e_bench.robot import MujocoRobot, R_DOWN, ur_to_work

HERE = Path(__file__).resolve().parent
FPS = 30

# Commands of the 2026-12-15 video run: moveJ to the start pose, then six moveL
# (UR Base pose in m / rad, speed in m/s = policy speed x 0.25).
VIDEO_RUN_2026_12_15 = {
    "home_deg": [148.4, -110.6, 112.7, -92.1, -90.0, 58.4],   # HOME_Q of that version (yaw 0)
    "moves": [
        ("approach", [0.046, -0.301, 0.240, 0.0, np.pi, 0.0], 0.050),
        ("descend",  [0.046, -0.301, 0.060, 0.0, np.pi, 0.0], 0.015),
        ("lift",     [0.046, -0.301, 0.240, 0.0, np.pi, 0.0], 0.015),
        ("carry",    [0.376,  0.179, 0.240, 0.0, np.pi, 0.0], 0.050),
        ("lower",    [0.376,  0.179, 0.065, 0.0, np.pi, 0.0], 0.015),
        ("retreat",  [0.376,  0.179, 0.240, 0.0, np.pi, 0.0], 0.050),
    ],
}
# Viewpoints of the lab videos: lookat (work frame, m), distance (m), azimuth, elevation (deg),
# vertical field of view (deg, None = MuJoCo's default 45).
CAMERAS = {
    # 2026-12-15 (s1): in front of the near edge, right of the robot, looking into the table.
    "2026-12-15": dict(lookat=(0.30, -0.05, 0.12), distance=1.55, azimuth=20, elevation=-30, fovy=None),
    # 2026-12-17 (s4, s5): tripod front-right of the robot, looking back at the base. Fitted to
    # five landmarks in the videos (flange over P1-P3 and the base centre), within 10 px at 960x540.
    "2026-12-17": dict(lookat=(0.061, 0.092, 0.108), distance=1.554, azimuth=131.5, elevation=-14.7,
                       fovy=29.9),
    # 2026-12-17, s6: same tripod nudged a few cm. Fitted the same way (flange over P4 and P5,
    # high and low, and the base centre), within 5 px, field of view fixed to the one above.
    "2026-12-17-s6": dict(lookat=(0.075, 0.104, 0.114), distance=1.577, azimuth=129.4, elevation=-15.9,
                          fovy=29.9),
}


def set_camera(cam, model, name):
    c = CAMERAS[name]
    cam.lookat[:] = c["lookat"]
    cam.distance, cam.azimuth, cam.elevation = c["distance"], c["azimuth"], c["elevation"]
    if c["fovy"]:
        model.vis.global_.fovy = c["fovy"]


STEP_SPEED = {"approach": FAST, "descend": SLOW, "lift": SLOW, "carry": FAST, "lower": SLOW,
              "retreat": FAST}


def rotvec_to_matrix(v) -> np.ndarray:
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def base_pose_to_work(pose):
    """UR Base pose [x, y, z, rx, ry, rz] -> work-frame position and tool yaw (current
    calibration). Inverse of robot.ur_pose()."""
    c, s = np.cos(scene.BASE_YAW), np.sin(scene.BASE_YAW)
    M = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ rotvec_to_matrix(pose[3:]) @ R_DOWN.T
    return ur_to_work(pose), float(np.arctan2(M[1, 0], M[0, 0]))


def moves_from_log(path, speed_scale):
    moves = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            pose = [float(r[f"planned_{k}"]) for k in ("x", "y", "z", "rx", "ry", "rz")]
            moves.append((r["step"], pose, STEP_SPEED.get(r["step"], SLOW) * speed_scale))
    return moves


class Recorder:
    """Viewer stand-in that writes frames at FPS while the robot moves."""

    def __init__(self, model, data, writer, width, height, caption, camera="2026-12-15"):
        self.m, self.d, self.w = model, data, writer
        self.cam = mujoco.MjvCamera()
        set_camera(self.cam, model, camera)
        self.r = mujoco.Renderer(model, height, width)
        self.caption, self.next_t = caption, 0.0
        self.font = ImageFont.load_default(size=max(18, height // 30))

    def is_running(self):
        return True

    def frame(self, extra=""):
        self.r.update_scene(self.d, self.cam)
        img = Image.fromarray(self.r.render())
        draw = ImageDraw.Draw(img)
        text = self.caption + (f"\n{extra}" if extra else "")
        pad = img.height // 40
        box = draw.multiline_textbbox((pad, pad), text, font=self.font, spacing=6)
        draw.rectangle([box[0] - 8, box[1] - 6, box[2] + 8, box[3] + 8], fill=(255, 255, 255))
        draw.multiline_text((pad, pad), text, fill=(20, 20, 20), font=self.font, spacing=6)
        self.w.append_data(np.asarray(img))

    def sync(self):
        while self.d.time >= self.next_t:
            self.frame(self.step_name)
            self.next_t += 1.0 / FPS

    step_name = ""

    def close(self):
        self.r.close()


def build(moves, tool_length):
    """Scene with the cube on the first low point and the green disc on the last one."""
    lows = [m for m in moves if m[0] in ("descend", "lower")] or [moves[0], moves[-1]]
    pick = base_pose_to_work(lows[0][1])[0]
    place = base_pose_to_work(lows[-1][1])[0]
    model = scene.build_model(place[:2], block_xy=pick[:2], gripper=False, tool_length=tool_length)
    return model, mujoco.MjData(model), pick, place


def play(model, data, moves, home_q, viewer, log=print):
    scene.reset(model, data, np.array(model.body("block").pos[:2]), 0.0, q=home_q)
    sim = MujocoRobot(model, data, viewer)
    sim.step(int(0.5 / model.opt.timestep))
    times = []
    for name, pose, speed in moves:
        pos, yaw = base_pose_to_work(pose)
        if hasattr(viewer, "step_name"):
            viewer.step_name = f"{name}: X {pose[0] * 1000:.0f}  Y {pose[1] * 1000:.0f}  Z {pose[2] * 1000:.0f} mm"
        times.append((name, data.time))
        ok = sim.move_to(pos, yaw, speed)
        log(f"  {name:<9} t = {times[-1][1]:5.1f} s  {'ok' if ok else 'FAILED'}")
        if not ok:
            break
    times.append(("end", data.time))
    return times


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", help="replay the planned poses of a robot_run.csv instead of the video run")
    ap.add_argument("--speed-scale", type=float, default=0.25, help="with --log: speed scale used in that run")
    ap.add_argument("--tool-length-mm", type=float, default=0.0, help="tool length used in that run")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--render", help="write an MP4 (offscreen) instead of opening the viewer")
    ap.add_argument("--side-by-side", metavar="VIDEO", help="real video to put next to the replay")
    ap.add_argument("--offset", type=float, default=0.0,
                    help="s into the real video when the replay starts (0 for the 2026-12-15 video, "
                         "which starts at the start pose)")
    ap.add_argument("--out", default=str(HERE.parent / "media" / "private" / "side_by_side.mp4"),
                    help="output of --side-by-side (default media/private/, not in git)")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--camera", choices=sorted(CAMERAS), default="2026-12-15",
                    help="viewpoint matching the video of that date (default 2026-12-15)")
    args = ap.parse_args()

    if args.log:
        moves = moves_from_log(args.log, args.speed_scale)
        home_q, label = scene.HOME_Q, f"Replay of {Path(args.log).name}"
    else:
        moves = VIDEO_RUN_2026_12_15["moves"]
        home_q = np.radians(VIDEO_RUN_2026_12_15["home_deg"])
        label = "MuJoCo replay of the 2026-12-15 run (s1, pre-calibration commands)"
    model, data, pick, place = build(moves, args.tool_length_mm / 1000)
    print(label)
    for nm, p in (("first low point", pick), ("last low point", place)):
        t = scene.base_to_table(*p[:2])
        h = scene.table_to_hole(*t)
        print(f"  {nm} on the bench: {t[0]:.1f}, {t[1]:.1f} cm (hole {h[0]:.1f}, {h[1]:.1f})")

    if args.render or args.side_by_side:
        import imageio.v2 as imageio
        out = Path(args.render) if args.render else Path(tempfile.mkdtemp()) / "replay.mp4"
        w = int(round(args.height * 16 / 9 / 2) * 2)
        with imageio.get_writer(out, fps=FPS, codec="libx264", quality=None,
                                output_params=["-crf", "23", "-pix_fmt", "yuv420p"]) as writer:
            rec = Recorder(model, data, writer, w, args.height, "MuJoCo (calibrated bench)", args.camera)
            play(model, data, moves, home_q, rec)
            for _ in range(2 * FPS):
                rec.frame("done")
            rec.close()
        if args.side_by_side:
            side_by_side(args.side_by_side, out, Path(args.out), args.offset, args.height)
        else:
            print(f"saved {out}")
        return
    if args.no_viewer:
        play(model, data, moves, home_q, None)
        return
    import mujoco.viewer
    from run_experiment import RealTimeViewer
    with mujoco.viewer.launch_passive(model, data) as v:
        set_camera(v.cam, model, args.camera)
        play(model, data, moves, home_q, RealTimeViewer(v, model))
        print("Done. Close the viewer to exit.")
        while v.is_running():
            time.sleep(0.05)


def side_by_side(real, sim, out, offset, height):
    """Real video on the left, the replay on the right, starting `offset` s into the real one.
    Before the replay starts, its first frame is held."""
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    flt = (f"[0:v]scale=-2:{height},fps={FPS}[a];"
           f"[1:v]scale=-2:{height},tpad=start_duration={offset}:start_mode=clone[b];"
           f"[a][b]hstack=inputs=2:shortest=0[v]")
    subprocess.run([ff, "-loglevel", "error", "-y", "-i", str(real), "-i", str(sim),
                    "-filter_complex", flt, "-map", "[v]", "-c:v", "libx264", "-crf", "23",
                    "-pix_fmt", "yuv420p", str(out)], check=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
