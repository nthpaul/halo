"""A single diagnosis from position, speed and command traces sampled at 50 Hz."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "controller"))
from g1_policy import JOINTS  # noqa: E402

NAMES = tuple(name.removesuffix("_joint") for name in JOINTS)
HEALTHY = "healthy"
SAMPLES = 17  # 320 ms inclusive at 50 Hz
PROMPT = """\
Background
A simulated humanoid received an alert while walking. At most one joint changed. A motor fault reverses a target
angle about the standing pose. A sensor fault reverses the joint velocity reading. Position readings stay correct.
There may be no fault.

The table summarizes the first 320 ms after the alert. Each number is a cosine similarity across time, from -1
(opposite directions) to +1 (same direction). Angles and commands are relative to the standing pose.
rate: angle changes versus average reported velocities in each 20 ms interval.
follow: angles versus commands sent 40 ms earlier.
normal: motion over 40 ms versus the commanded angle minus the starting angle.
mirrored: the same comparison with the command negated.

{table}

Behavior
Identify the affected joint and fault type, or decide the alert was false. Check rate agreement for sensor
errors. For motor errors compare normal and mirrored tracking and whether the angle follows the command.
Ground contact and momentum can also impair tracking. Consider all joints.

Output
Return one line only. Use "healthy", "motor JOINT" or "sensor JOINT", replacing JOINT with an exact name from the table."""


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    return np.divide((a * b).sum(axis=0), lengths, out=np.zeros_like(lengths), where=lengths > 0)


def alignment(trace: np.ndarray) -> np.ndarray:
    """Return (joint, feature) alignments of measured angles, measured velocities and requested angles."""
    if trace.shape != (SAMPLES, 3, len(NAMES)) or not np.isfinite(trace).all():
        raise ValueError("expected 17 finite samples of position, velocity and command for every joint")
    q, v, u = trace.transpose(1, 0, 2)
    movement = q[2:] - q[:-2]
    return np.column_stack(
        [
            _cosine(np.diff(q, axis=0), v[1:] + v[:-1]),
            _cosine(q[2:], u[:-2]),
            _cosine(movement, u[:-2] - q[:-2]),
            _cosine(movement, -u[:-2] - q[:-2]),
        ]
    ).round(3)


def baseline(table: np.ndarray) -> str:
    """First check for backwards velocity, then require two indicators for a reversed actuator."""
    rate, follow, normal, mirrored = table.T
    i = rate.argmin()
    if rate[i] < -0.5:
        return f"sensor {NAMES[i]}"
    j = (follow + normal - mirrored).argmin()
    if follow[j] < 0 and mirrored[j] - normal[j] > 0.5:
        return f"motor {NAMES[j]}"
    return HEALTHY


def question(table: np.ndarray, order: np.ndarray) -> str:
    lines = ["joint rate follow normal mirrored"]
    for i in order:
        lines.append(NAMES[i] + " " + " ".join(f"{x:+.3f}" for x in table[i]))
    return PROMPT.format(table="\n".join(lines))


def prediction(answer: dict) -> str | None:
    """A malformed or truncated answer is an error, even when leaving a healthy robot alone works."""
    raw = answer.get("content")
    if answer.get("finish_reason", "stop") != "stop" or not isinstance(raw, str):
        return None
    words = raw.strip().lower().split()
    if words == [HEALTHY]:
        return HEALTHY
    if len(words) == 2 and words[0] in ("motor", "sensor") and words[1] in NAMES:
        return " ".join(words)
    return None


def cases(split: str):
    """Disjoint joints and poses. Draw row order, alert phase and initial state independently of the label."""
    if split not in ("dev", "test"):
        raise ValueError("expected dev or test")
    test = split == "test"
    side = "left_" if test else "right_"
    joints = [joint for joint in NAMES if joint.startswith(side)]
    labels = [f"{kind} {joint}" for kind in ("motor", "sensor") for joint in joints] + [HEALTHY] * len(joints)
    rng = np.random.default_rng(42357 if test else 29239)
    labels *= 4 if test else 1
    rng.shuffle(labels)
    for i, label in enumerate(labels):
        yield label, (8000 if test else 7000) + i, int(rng.integers(40, 80)), rng.permutation(len(NAMES))


def summary(records: list[dict]) -> dict:
    by_kind = {}
    for kind in ("motor", "sensor", HEALTHY):
        group = [r for r in records if r["label"].split()[0] == kind]
        by_kind[kind] = {"total": len(group), "correct": sum(r["correct"] for r in group)}
    return {
        "total": len(records),
        "correct": sum(r["correct"] for r in records),
        "by_kind": by_kind,
        "invalid": sum(r["guess"] is None for r in records),
        "false_repairs": sum(r["label"] == HEALTHY and r["guess"] not in (None, HEALTHY) for r in records),
        "falls_before": sum(r["before"]["fell_at"] is not None for r in records),
        "falls_after": sum(r["after"]["fell_at"] is not None for r in records),
        "walks_before": sum(r["before_ok"] for r in records),
        "walks_after": sum(r["after_ok"] for r in records),
        "restored": sum(not r["before_ok"] and r["after_ok"] for r in records),
        "lost": sum(r["before_ok"] and not r["after_ok"] for r in records),
    }
