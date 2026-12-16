"""
    @Description: Records pick-and-place runs to an MP4 (offscreen, no viewer needed), one run
                  per scenario, with a short caption. Uses the same trial code as
                  run_experiment.py; the recorder stands in for the viewer and grabs a frame
                  every 1/FPS s of simulated time, so the video plays in real time.
                  Needs imageio + imageio-ffmpeg (pip install imageio imageio-ffmpeg).

    @Usage:  python tools/make_video.py                                  # learned policy, s1 s2 s3
             python tools/make_video.py --policy scripted --scenarios s1 --out s1.mp4
             python tools/make_video.py --width 1920 --height 1080
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: ur3e_bench, learning, tools

import argparse

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ur3e_bench import scenario
from ur3e_bench import scene
from run_experiment import WEIGHTS, learned_trial, scripted_trial

FPS = 30


class Recorder:
    """Viewer stand-in: run_experiment's trials call sync() every physics step."""

    def __init__(self, model, data, writer, width, height, caption):
        self.m, self.d, self.w = model, data, writer
        self.r = mujoco.Renderer(model, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.22, -0.06, 0.06]   # roughly the viewpoint of the lab photos
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.25, 25, -27
        self.caption, self.next_t, self.frames = caption, 0.0, 0
        self.font = ImageFont.load_default(size=max(18, height // 28))

    def is_running(self):
        return True

    def frame(self):
        self.r.update_scene(self.d, self.cam)
        img = Image.fromarray(self.r.render())
        draw = ImageDraw.Draw(img)
        pad = img.height // 40
        box = draw.multiline_textbbox((pad, pad), self.caption, font=self.font, spacing=6)
        draw.rectangle([box[0] - 8, box[1] - 6, box[2] + 8, box[3] + 8], fill=(255, 255, 255))
        draw.multiline_text((pad, pad), self.caption, fill=(20, 20, 20), font=self.font, spacing=6)
        self.w.append_data(np.asarray(img))
        self.frames += 1

    def sync(self):
        if self.d.time + 1e-9 < self.next_t - 1.0:   # the trial reset the simulation clock
            self.next_t = self.d.time
        while self.d.time >= self.next_t:
            self.frame()
            self.next_t += 1.0 / FPS

    def hold(self, seconds):
        for _ in range(int(seconds * FPS)):
            self.frame()

    def close(self):
        # Free the OpenGL context before the next scenario creates its own renderer;
        # two live renderers corrupt each other's frames (seen on macOS).
        self.r.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=["scripted", "learned"], default="learned")
    ap.add_argument("--scenarios", nargs="+", default=["s1", "s2", "s3"])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "media" / "ur3e_pick_place.mp4"))
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.policy == "learned":
        from learning.env import PickPlaceEnv
        from learning.mlp import MLP
        net = MLP.load(WEIGHTS)
    label = {"learned": "learned policy (trained in simulation)",
             "scripted": "scripted policy"}[args.policy]

    # H.264, CRF 23: small enough to attach to an email (a few MB for ~25 s at 720p).
    writer = imageio.get_writer(args.out, fps=FPS, codec="libx264", quality=None,
                                macro_block_size=1, pixelformat="yuv420p",
                                ffmpeg_params=["-crf", "23", "-preset", "slow", "-movflags", "+faststart"])
    rng = np.random.default_rng(args.seed)
    for name in args.scenarios:
        sc = scenario.load(name)
        caption = (f"UR3e simulation (MuJoCo), lab bench - {label}\n"
                   f"{sc.name}: cube from ({sc.start_cm[0]:g}, {sc.start_cm[1]:g}) cm "
                   f"to the green target ({sc.target_cm[0]:g}, {sc.target_cm[1]:g}) cm")
        if args.policy == "learned":
            env = PickPlaceEnv([sc.name], randomize=False)
            model, data = env.model, env.data
            rec = Recorder(model, data, writer, args.width, args.height, caption)
            env.viewer = rec
            r = learned_trial(env, net, args.seed)
        else:
            model = scene.build_model(sc.target_xy)
            data = mujoco.MjData(model)
            rec = Recorder(model, data, writer, args.width, args.height, caption)
            r = scripted_trial(model, data, rec, rng, False, sc)
        rec.hold(1.0)
        rec.close()
        print(f"{sc.name}: {'success' if r['success'] else 'FAIL'}, placement error "
              f"{r['err'] * 1e3:.1f} mm, {rec.frames / FPS:.1f} s of video")
    writer.close()
    print(f"Wrote {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
