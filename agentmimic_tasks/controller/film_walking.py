"""Render one matched trial from walking.py as synchronized panels, a PNG poster and measured pelvis traces.

Requires MuJoCo 3.3.7, Pillow and ffmpeg with libx264. Only visual parameters differ from the stock scene.
From left to right the panels show the stock controller, unchanged controller with new wiring and the two edits.
"""

import argparse
import json
import logging
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from walking import ARMS, CONTROL_DT, DURATION, SEEDS, load_items, load_scene, walk_case

logger = logging.getLogger(__name__)
PANELS = ("stock", "rewired", *ARMS)
SIZE = 480
FPS = 25
POSTER = 2


def _studio(model: mujoco.MjModel) -> None:
    """Light the existing Unitree scene and retexture its sky and floor without changing the simulation."""
    sky = (240, 239, 234)
    model.tex_data[: model.tex_adr[1]].reshape(-1, 3)[:] = sky
    floor = model.tex_data[model.tex_adr[1] :].reshape(model.tex_height[1], model.tex_width[1], 3)
    floor[:] = (245, 248, 251)
    floor[:: floor.shape[0] // 2, :] = floor[:, :: floor.shape[1] // 2] = (203, 211, 219)
    material = model.geom("floor").matid[0]
    model.mat_texrepeat[material] = (1.2, 1.2)
    model.mat_reflectance[material] = 0
    model.vis.rgba.haze[:] = (*np.divide(sky, 255), 1)
    model.vis.headlight.diffuse[:] = 0.30
    model.vis.headlight.ambient[:] = 0.59
    model.vis.headlight.specular[:] = 0.28
    model.light_diffuse[:] = 0.28
    model.light_specular[:] = 0.16
    model.light_dir[0] = (-0.36, 0.27, -0.89)
    model.vis.map.shadowclip = 2.3
    model.vis.map.fogstart = 2.7
    model.vis.map.fogend = 7.5
    model.vis.quality.shadowsize = 2048
    model.vis.quality.offsamples = 4


def _panels(model: mujoco.MjModel, poses: dict):
    """Hold the final frame after a fall. All cameras follow the pelvis with the same angle and scale."""
    _studio(model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 117.0, -12.0, 2.42
    data = mujoco.MjData(model)
    last = {}
    with mujoco.Renderer(model, height=SIZE, width=SIZE) as renderer:
        for frame in range(round(DURATION * FPS)):
            step = max(0, round(frame / (FPS * CONTROL_DT)) - 1)
            for arm in PANELS:
                if step >= len(poses[arm]) and arm in last:
                    continue
                q = poses[arm][min(step, len(poses[arm]) - 1)]
                data.qpos[:] = q
                camera.lookat[:] = q[0], q[1], 0.62
                # Keep the directional light's shadow map centered on the subject.
                model.light_pos[0, :2] = q[:2] + model.light_pos[0, 2] * model.light_dir[0, :2] / model.light_dir[0, 2]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera)
                last[arm] = renderer.render()
            yield np.concatenate([last[key] for key in PANELS], axis=1)


def _video(model: mujoco.MjModel, poses: dict, stem: Path) -> None:
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{SIZE * len(PANELS)}x{SIZE}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-g",
        str(FPS),
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(stem.with_suffix(".mp4")),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder, encoder.stdin:
        for index, image in enumerate(_panels(model, poses)):
            encoder.stdin.write(image.tobytes())
            if index == POSTER * FPS:
                Image.fromarray(image).save(stem.with_suffix(".png"))
    if encoder.returncode != 0:
        raise subprocess.CalledProcessError(encoder.returncode, command)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--item-id", required=True)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    item = load_items(args.items)[args.item_id]
    model = load_scene(args.scene)
    poses = {}
    row = walk_case(model, item, args.weights, args.seed, poses)
    for arm in PANELS:
        run = row["runs"][arm]
        if run["distance"] is None:
            raise ValueError(f"no valid rollout for {arm}: {run}")
        run["trace"] = [
            [round(i * CONTROL_DT, 2), round(float(q[0] - model.qpos0[0]), 6), round(float(q[2]), 6)]
            for i, q in enumerate(poses[arm], start=1)
        ]
    row.update(hardware=item.target.to_dict(), panels=PANELS, fps=FPS, seconds=DURATION, poster_s=POSTER)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{item.item_id}-seed{args.seed}"
    _video(model, poses, stem)
    stem.with_suffix(".json").write_text(json.dumps(row, allow_nan=False) + "\n")
    logger.info("Wrote %s.{mp4,png,json}", stem)


if __name__ == "__main__":
    main()
