"""Check Unitree's G1 walking policy on Modal CPU: export it to numpy, prove the numpy copy matches, walk it, and
film it.

Reads motion.pt and the G1 MJCF from a local unitree_rl_gym checkout (BSD-3), found through $UNITREE_RL_GYM.
`probe_main` writes the exported weights next to this file (g1_policy_weights.npz) and logs the layer shapes, the
torch-vs-numpy gap and the rollouts. `surgery_main` walks randomly changed G1s with the unedited and the edited
weights. `render_main` films one changed G1 beside the stock one (MP4, GIF and PNG stills into --out).
`render_edits_main` films robot B of a hardware-datasheet surgery item driven by edits a model wrote (npz files from
running each answer's `edit` through surgery_harness.RUNNER), after checking the reference edit walks like robot A.

    UNITREE_RL_GYM=<path> modal run agentmimic_tasks/controller/modal_g1.py::probe_main
    UNITREE_RL_GYM=<path> modal run agentmimic_tasks/controller/modal_g1.py::render_main --out <folder>
    UNITREE_RL_GYM=<path> modal run agentmimic_tasks/controller/modal_g1.py::render_edits_main --out <folder> \
        --item-id surgery-hw-s1000-00022 --fail-npz <a.npz> --walk-npz <b.npz>
"""

import io
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

import modal

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

HERE = Path(__file__).parent
UNITREE = Path(os.environ.get("UNITREE_RL_GYM", "/tmp/unitree_rl_gym"))

app = modal.App("g1-controller")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libosmesa6", "libgl1")
    .pip_install("mujoco==3.3.*", "numpy==2.2.*", "imageio[ffmpeg]==2.37.*", "pillow==11.*")
    .pip_install("torch==2.7.*", index_url="https://download.pytorch.org/whl/cpu")
    .env({"MUJOCO_GL": "osmesa"})
    .add_local_dir(UNITREE / "resources/robots/g1_description", "/opt/g1_description")
    .add_local_file(UNITREE / "deploy/pre_train/g1/motion.pt", "/opt/motion.pt")
    .add_local_dir(HERE, "/opt/controller", ignore=["__pycache__", "test_*.py"])
    .add_local_dir(HERE.parent / "surgery", "/opt/surgery", ignore=["__pycache__", "test_*.py"])
)

with image.imports():
    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont

    sys.path[:0] = ["/opt/controller", "/opt/surgery"]
    import surgery_hw
    from g1_interface import Interface
    from g1_policy import JOINTS, OBS_DIM, forward, initial_state
    from g1_sim import DECIMATION, SIM_DT, physical_state, rollout, rollout_controller
    from surgery import random_interface, reference_edit


def _export(policy) -> dict:
    weights = {}
    for name, tensor in list(policy.named_parameters()) + list(policy.named_buffers()):
        logger.info("  %-28s %s", name, tuple(tensor.shape))
        if name.startswith(("memory.", "actor.")):
            weights[name.replace("memory.", "lstm.")] = tensor.detach().double().numpy()
    return weights


def _torch_gap(policy, weights: dict) -> float:
    """Max |torch - numpy| action over 4 sequences of 50 steps from zero LSTM state."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(4):
        for buffer in policy.buffers():
            buffer.zero_()
        state = initial_state(weights)
        for _ in range(50):
            obs = rng.normal(0, 1, (1, OBS_DIM))
            ours, state = forward(weights, obs, state)
            theirs = policy(torch.from_numpy(obs).float()).detach().double().numpy()
            worst = max(worst, float(np.abs(ours - theirs).max()))
    return worst


@app.function(image=image, cpu=4, timeout=1800)
def probe(seeds: int = 4) -> dict:
    policy = torch.jit.load("/opt/motion.pt")
    logger.info("policy code:\n%s", policy.code)
    weights = _export(policy)
    gap = _torch_gap(policy, weights)
    logger.info("torch vs numpy max action gap: %.2e", gap)
    model = mujoco.MjModel.from_xml_path("/opt/g1_description/scene.xml")
    model.opt.timestep = 0.002
    walks = [rollout(model, weights, Interface(), seconds=10.0, seed=s) for s in range(seeds)]
    for w in walks:
        logger.info("walk: %s", w)
    buf = io.BytesIO()
    np.savez(buf, **weights)
    return {"gap": gap, "walks": walks, "npz": buf.getvalue()}


@app.function(image=image, cpu=2, timeout=1800)
def walk_changed(robot_seed: int, seeds: int = 3) -> dict:
    """One randomly changed G1: walk it with the unedited policy and with the reference edit."""
    weights = dict(np.load("/opt/controller/g1_policy_weights.npz"))
    model = mujoco.MjModel.from_xml_path("/opt/g1_description/scene.xml")
    model.opt.timestep = 0.002
    robot = random_interface(np.random.default_rng(robot_seed))
    edited = reference_edit(weights, Interface(), robot)
    return {
        "robot_seed": robot_seed,
        "unedited": [rollout(model, weights, robot, seed=s) for s in range(seeds)],
        "edited": [rollout(model, edited, robot, seed=s) for s in range(seeds)],
    }


PANEL_W, PANEL_H = 480, 360
FPS = 25  # every 2nd 50 Hz control step
GIF_STEP = 2  # every 2nd video frame: 12.5 fps
GIF_WIDTHS = (960, 840, 720, 600)
GIF_MAX_BYTES = 8_000_000
MP4_QUALITIES = (8, 7, 6)
MP4_MAX_BYTES = 6_000_000
STILLS = (0.5, 1.5, 6.0)
LABELS = ("Stock G1", "Changed G1, original weights", "Changed G1, weights edited (0 gradient steps)")
EDIT_GIF_WIDTHS = (1280, 1120, 960, 840)
HW_EXTRA = {"foot_contact": [0.0, 0.0], "battery": [48.0]}  # sensors robot A never had, held constant
SANITY_TOLERANCE = 1e-6  # m: robot A on the original weights vs robot B on the reference edit


def _text(draw, xy: tuple[int, int], text: str, font, fill: tuple[int, int, int]) -> None:
    left, top, right, bottom = draw.textbbox(xy, text, font=font)
    draw.rectangle((left - 5, top - 4, right + 5, bottom + 4), fill=(15, 15, 20))
    draw.text(xy, text, font=font, fill=fill)


def _panel(renderer, data, camera, run: dict, t: float, fonts) -> "Image.Image":
    """One rollout at time t, filmed from the side by a camera that follows the pelvis; a fallen robot stays down."""
    frames = run["frames"]
    q = frames[min(round(t / (SIM_DT * DECIMATION)) - 1, len(frames) - 1)]
    data.qpos[:] = q
    mujoco.mj_forward(renderer.model, data)
    camera.lookat[:] = q[0], q[1], 0.55
    renderer.update_scene(data, camera)
    panel = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(panel)
    _text(draw, (10, 8), run["label"], fonts[0], (255, 255, 255))
    if run["fell_at"] is not None and t >= run["fell_at"]:
        _text(draw, (10, 36), f"fell at {run['fell_at']:.1f} s", fonts[1], (255, 110, 100))
    else:
        _text(draw, (10, 36), f"{q[0] - renderer.model.qpos0[0]:.1f} m", fonts[1], (150, 230, 150))
    return panel


def _frame(renderer, data, camera, runs: list[dict], t: float, fonts) -> "Image.Image":
    """The three panels side by side at time t, with the clock in the bottom right."""
    out = Image.new("RGB", (PANEL_W * len(runs), PANEL_H))
    for k, run in enumerate(runs):
        out.paste(_panel(renderer, data, camera, run, t, fonts), (k * PANEL_W, 0))
    draw = ImageDraw.Draw(out)
    for k in range(1, len(runs)):
        draw.line((k * PANEL_W, 0, k * PANEL_W, PANEL_H), fill=(230, 230, 230), width=2)
    _text(draw, (out.width - 86, PANEL_H - 30), f"t = {t:4.1f} s", fonts[1], (255, 255, 255))
    return out


def _gif(frames: list, widths: tuple[int, ...] = GIF_WIDTHS) -> bytes:
    """The widest GIF in `widths` that fits under GIF_MAX_BYTES."""
    for width in widths:
        height = round(frames[0].height * width / frames[0].width)
        small = [f.resize((width, height), Image.LANCZOS).quantize(128, dither=Image.Dither.NONE) for f in frames]
        buf = io.BytesIO()
        small[0].save(
            buf, format="GIF", save_all=True, append_images=small[1:], duration=1000 * GIF_STEP // FPS, loop=0
        )
        logger.info("gif %dx%d: %.1f MB", width, height, len(buf.getvalue()) / 1e6)
        if len(buf.getvalue()) <= GIF_MAX_BYTES:
            break
    return buf.getvalue()


def _mp4(video: list) -> bytes:
    """The best-quality MP4 in MP4_QUALITIES that fits under MP4_MAX_BYTES."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "g1.mp4"
        frames = [np.asarray(f) for f in video]
        for quality in MP4_QUALITIES:
            imageio.mimwrite(path, frames, fps=FPS, codec="libx264", quality=quality, macro_block_size=8)
            logger.info("mp4 quality %d: %.1f MB", quality, path.stat().st_size / 1e6)
            if path.stat().st_size <= MP4_MAX_BYTES:
                break
        return path.read_bytes()


def _film(model, runs: list[dict], seconds: float, gif_widths: tuple[int, ...] = GIF_WIDTHS) -> dict:
    """MP4, GIF and STILLS PNGs of `runs` (each with label, frames, distance, fell_at) side by side."""
    renderer = mujoco.Renderer(model, height=PANEL_H, width=PANEL_W)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = 90.0, -10.0, 2.6
    fonts = (ImageFont.load_default(size=17), ImageFont.load_default(size=15))

    video = [_frame(renderer, data, camera, runs, (n + 1) / FPS, fonts) for n in range(round(seconds * FPS))]
    stills = {}
    for t in STILLS:
        buf = io.BytesIO()
        _frame(renderer, data, camera, runs, t, fonts).save(buf, format="PNG")
        stills[t] = buf.getvalue()
    return {
        "runs": [{k: r[k] for k in ("label", "distance", "fell_at")} for r in runs],
        "mp4": _mp4(video),
        "gif": _gif(video[GIF_STEP - 1 :: GIF_STEP], gif_widths),
        "stills": stills,
    }


@app.function(image=image, cpu=4, memory=4096, timeout=1800)
def render(robot_seed: int = 0, seed: int = 0, seconds: float = 10.0) -> dict:
    """Film the stock G1, a changed G1 on the original weights and the changed G1 on edited weights, side by side."""
    weights = dict(np.load("/opt/controller/g1_policy_weights.npz"))
    model = mujoco.MjModel.from_xml_path("/opt/g1_description/scene.xml")
    model.opt.timestep = SIM_DT
    robot = random_interface(np.random.default_rng(robot_seed))
    edited = reference_edit(weights, Interface(), robot)
    runs = []
    for label, w, iface in zip(LABELS, (weights, weights, edited), (Interface(), robot, robot), strict=True):
        frames = []
        result = rollout(model, w, iface, seconds=seconds, seed=seed, frames=frames, after_fall=1.0)
        logger.info("%s: %s (%d frames)", label, result, len(frames))
        runs.append({"label": label, "frames": frames, **result})
    return _film(model, runs, seconds)


def _hw_observe(robot, width: int | None = None):
    """Robot B's observation of the sim; `width` truncates or zero-pads it to what an unedited network takes."""
    extra = {k: np.array(v) for k, v in HW_EXTRA.items()}

    def observe(data, action, t: float) -> np.ndarray:
        obs = surgery_hw.observe_hw(robot, physical_state(data, t), action, extra)
        return obs if width is None else np.pad(obs, (0, max(0, width - len(obs))))[:width]

    return observe


@app.function(image=image, cpu=4, memory=4096, timeout=1800)
def render_edits(item_id: str, fail_npz: bytes, walk_npz: bytes, seed: int = 0, seconds: float = 10.0) -> dict:
    """Film the stock G1, robot B on the original weights and robot B on two model-written edits of one hw item.

    Raises before filming if robot B on the reference edit does not walk exactly as robot A on the original weights.
    """
    item_seed, index = map(int, re.fullmatch(r"surgery-hw-s(\d+)-(\d+)", item_id).groups())
    item = surgery_hw.generate(item_seed, index + 1)[index]
    robot = item.target
    if robot.joints != JOINTS:
        raise ValueError(f"{item_id} drives joints {robot.joints}, not the sim's G1 legs {JOINTS}")
    weights = item.weights()
    model = mujoco.MjModel.from_xml_path("/opt/g1_description/scene.xml")
    model.opt.timestep = SIM_DT

    def targets(action: np.ndarray) -> np.ndarray:
        return surgery_hw.targets_hw(robot, action)

    frames = []
    stock = rollout(model, weights, Interface(), seconds=seconds, seed=seed, frames=frames, after_fall=1.0)
    runs = [{"label": "Stock G1, original weights", "frames": frames, **stock}]
    exact = rollout_controller(
        model, surgery_hw.reference_edit(weights, item), _hw_observe(robot), targets, seconds, seed, after_fall=1.0
    )
    gap = abs(stock["distance"] - exact["distance"])
    logger.info("sanity: robot A original %s | robot B reference edit %s | gap %.2e m", stock, exact, gap)
    if gap > SANITY_TOLERANCE or stock["fell_at"] != exact["fell_at"]:
        raise RuntimeError(f"robot B's observe/targets disagree with robot A: distance gap {gap:.2e} m")

    edits = [dict(np.load(io.BytesIO(raw))) for raw in (fail_npz, walk_npz)]
    scores = [item.score(e, weights)[0] for e in edits]
    size = surgery_hw.obs_size(robot)
    fit = "truncated" if size > OBS_DIM else "zero-padded"
    logger.info("robot B observation: %d values, %s to %d for the original weights", size, fit, OBS_DIM)
    panels = [("Rewired G1 (datasheet), original weights", weights, _hw_observe(robot, OBS_DIM))]
    panels += [
        (f"Rewired G1, Inkling's edit (score {s:.2f})", e, _hw_observe(robot))
        for s, e in zip(scores, edits, strict=True)
    ]
    for label, w, observe in panels:
        frames = []
        result = rollout_controller(model, w, observe, targets, seconds, seed, frames, after_fall=1.0)
        logger.info("%s: %s (%d frames)", label, result, len(frames))
        runs.append({"label": label, "frames": frames, **result})
    film = _film(model, runs, seconds, EDIT_GIF_WIDTHS)
    return {**film, "sanity": {"stock": stock, "reference": exact, "gap": gap}, "scores": scores, "obs_size": size}


@app.local_entrypoint()
def surgery_main(robots: int = 8):
    for r in walk_changed.map(range(robots)):
        unedited = ", ".join(
            f"{w['distance']:.2f} m" + (f" fell {w['fell_at']:.1f}s" if w["fell_at"] else "") for w in r["unedited"]
        )
        edited = ", ".join(
            f"{w['distance']:.2f} m" + (f" fell {w['fell_at']:.1f}s" if w["fell_at"] else "") for w in r["edited"]
        )
        logger.info("robot %d | unedited: %s | edited: %s", r["robot_seed"], unedited, edited)


@app.local_entrypoint()
def probe_main(seeds: int = 4):
    result = probe.remote(seeds)
    (HERE / "g1_policy_weights.npz").write_bytes(result.pop("npz"))
    logger.info(json.dumps(result, indent=1))


@app.local_entrypoint()
def render_main(out: str, robot_seed: int = 0, seed: int = 0):
    result = render.remote(robot_seed, seed)
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    files = {"g1-side-by-side.mp4": result["mp4"], "g1-side-by-side.gif": result["gif"]}
    files |= {f"g1-still-{t:.1f}s.png": png for t, png in result["stills"].items()}
    for name, payload in files.items():
        (folder / name).write_bytes(payload)
        logger.info("wrote %s (%.2f MB)", folder / name, len(payload) / 1e6)
    for run in result["runs"]:
        logger.info("%-48s %.2f m, fell at %s", run["label"], run["distance"], run["fell_at"])


@app.local_entrypoint()
def render_edits_main(out: str, item_id: str, fail_npz: str, walk_npz: str, seed: int = 0):
    result = render_edits.remote(item_id, Path(fail_npz).read_bytes(), Path(walk_npz).read_bytes(), seed)
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    files = {"g1-inkling-edits.mp4": result["mp4"], "g1-inkling-edits.gif": result["gif"]}
    files |= {f"g1-inkling-edits-still-{t:.1f}s.png": png for t, png in result["stills"].items()}
    for name, payload in files.items():
        (folder / name).write_bytes(payload)
        logger.info("wrote %s (%.2f MB)", folder / name, len(payload) / 1e6)
    logger.info("sanity: %s", json.dumps(result["sanity"]))
    logger.info("scores: %s, robot B observation size %d", result["scores"], result["obs_size"])
    for run in result["runs"]:
        logger.info("%-48s %.6f m, fell at %s", run["label"], run["distance"], run["fell_at"])
