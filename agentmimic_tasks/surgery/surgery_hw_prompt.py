"""Render one hardware-datasheet weight-surgery item as the model's user message."""

from surgery_hw import HW_BLOCKS, HwItem, HwRobot, obs_size
from surgery_prompt import controller_text, robot_table
from surgery_task import GAIT_PERIOD, STANCE, TOLERANCE

TEMPLATE = """\
A walking controller was trained on robot A. Robot B is a different build of the same legs: same joints, same \
physical standing pose, but its electronics report and accept different signals. Rewrite the controller's weights \
so that, running on robot B, it commands exactly the same physical joint targets as the original does on robot A. \
No training: compute the new weights directly.

CONTROLLER
weights is a dict of numpy float64 arrays (sized for robot A):
{shapes}
{forward}

ROBOT A
Every 0.02 s robot A concatenates these blocks in its layout order into the observation x, runs the controller and \
turns the action into joint targets. With body-frame angular velocity w (rad/s), body-frame unit gravity vector g \
(pointing down), commanded velocity v = (vx m/s, vy m/s, yaw rate rad/s), time t (s) and physical joint angles and \
velocities (rad, rad/s):
- ang_vel (3) = imu @ w * ang_vel_scale
- gravity (3) = imu @ g
- command (3) = v * cmd_scale (elementwise)
- joint_pos (n): for its k-th joint, (sign_k * physical angle - default_k) * pos_scale_k
- joint_vel (n): sign_k * physical angular velocity * vel_scale_k
- last_action (n): the controller's own previous output (zeros on the first step)
- phase (2) = [sin(2*pi*t/{period} + phase_shift), cos(2*pi*t/{period} + phase_shift)]
- action -> target: the k-th joint's physical target angle = sign_k * (action_k * action_scale_k + default_k)
{robot_a}

ROBOT B: datasheet
{robot_b}

Both robots start with zero controller state and zero last action. Scoring: both robots are driven through the same \
random physical trajectories; any block robot A does not have holds arbitrary values. For each physical joint, gap = \
the largest difference between the two physical target angles over all steps; the score is the mean over joints of \
exp(-gap / {tol}). An exact edit scores 1.

Reason as needed, then end your answer with one ```python code block that defines \
`edit(weights: dict) -> dict` (weights maps each name to a numpy float64 array). Return the same keys; only the first layer's \
input width changes, to robot B's observation length ({b_size}). Import only math and numpy. edit must finish within \
60 s on one CPU core, or the answer scores 0."""

DATASHEET = """\
Robot B reads motors, not joints. Each motor sits before a gearbox: motor shaft angle = gear * (the joint-side angle \
it drives). A direct motor drives one joint: its joint-side angle = axis * (joint angle - home), where axis is +1 if \
the motor's positive direction matches the joint's and -1 if it is reversed.{linkage} home is the physical joint angle \
at which the motor's encoder reads 0.

Motors, in robot B's order (k is the motor's index in every per-motor block):
k | motor | drives | coefficients | gear | encoder counts per motor revolution
{motors}

home (rad) and physical standing angle (rad) per joint:
{homes}

Observation blocks, concatenated in this order:
{layout}
- gyro (3): IMU gyroscope, deg/s, in the IMU frame, times {gyro_gain:g}
- accel (3): IMU accelerometer in units of 9.81 m/s^2, in the IMU frame. It measures specific force; the robot's own \
linear acceleration is negligible here, so it reads exactly the opposite of the unit gravity vector g.
- command (3): (vx in km/h, vy in km/h, yaw rate in deg/s) * ({cmd_gain})
- motor_pos (n): encoder counts of motor k (0 at home) * {pos_gain:g}
- motor_vel (n): motor k's shaft speed in rpm * {vel_gain:g}
- last_action (n): the controller's own previous output (zeros on the first step)
- clock (2): [cos(2*pi*phi), sin(2*pi*phi)] with phi = (t/{period} + {phase_offset:g}) mod 1
{extras}
IMU mounting: the IMU frame's orientation in the body frame is the unit quaternion (w, x, y, z) = ({quat}); a vector \
given in the body frame reads R(q)^T @ v in the IMU frame.

Action: motor k's target shaft angle = its shaft angle in the physical standing pose + action_k * deg_k degrees, \
deg = [{action_deg}]."""


LINKAGE = """ The two motors of an ankle linkage drive pitch and roll together: their joint-side angles \
= L @ ([pitch, roll] - [home_pitch, home_roll]); the motor table gives each motor's row of L."""


def _datasheet(robot: HwRobot) -> str:
    joints = list(robot.joints)
    rows = []
    for k, motor in enumerate(robot.motors):
        coeffs = {joints[j]: v for j, v in enumerate(robot.coupling[k]) if v}
        if len(coeffs) == 1:
            joint, axis = next(iter(coeffs.items()))
            drives, text = joint, f"axis {axis:+g}"
        else:
            drives = " + ".join(coeffs)
            text = "linkage L row [" + ", ".join(f"{v:g}" for v in coeffs.values()) + "] over (pitch, roll)"
        rows.append(f"{k} | {motor} | {drives} | {text} | {robot.gear[k]:g} | {robot.counts_per_rev[k]}")
    homes = "\n".join(f"  {j}: home {h:g}, standing {STANCE[j]:g}" for j, h in zip(joints, robot.home, strict=True))
    sizes, start, spans = robot.block_sizes(), 0, []
    for block in robot.layout:
        spans.append(f"{block}[{start}:{start + sizes[block]}]")
        start += sizes[block]
    linkage = any(sum(1 for v in row if v) > 1 for row in robot.coupling)
    extras = [
        f"- {b} ({sizes[b]}): a sensor robot A's controller never used" for b in robot.layout if b not in HW_BLOCKS
    ]
    return DATASHEET.format(
        linkage=LINKAGE if linkage else "",
        extras="\n".join(extras),
        motors="\n".join(rows),
        homes=homes,
        layout="layout: " + ", ".join(spans),
        gyro_gain=robot.gyro_gain,
        cmd_gain=", ".join(f"{v:g}" for v in robot.cmd_gain),
        pos_gain=robot.pos_gain,
        vel_gain=robot.vel_gain,
        period=GAIT_PERIOD,
        phase_offset=robot.phase_offset,
        quat=", ".join(f"{v:.6g}" for v in robot.imu_quat),
        action_deg=", ".join(f"{v:g}" for v in robot.action_deg),
    )


def render(item: HwItem) -> str:
    shapes, forward = controller_text(item.weights())
    return TEMPLATE.format(
        shapes=shapes,
        forward=forward,
        period=GAIT_PERIOD,
        robot_a=robot_table(item.source),
        robot_b=_datasheet(item.target),
        tol=TOLERANCE,
        b_size=obs_size(item.target),
    )
