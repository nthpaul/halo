# Can one short recording identify a reversed channel?

A simulated Unitree G1 receives an alert as it walks. The solver sees 320 ms of command and sensor evidence for all 12 leg joints. It must name a single fault and joint, or say the robot is healthy. The task separates getting the diagnosis right from walking successfully after a reset.

[EDIT, §4.1](https://arxiv.org/html/2612.14417v1) already studies undisclosed sign reversals and online policy weight edits. Here we isolate a single diagnosis on G1, include false alerts, and evaluate a predetermined interface correction on a second run. The walking policy stays fixed. The experiment measures neither online recovery time nor hardware reliability.

## Reproduce the simulation

Use Python 3.13, NumPy 2.4.6 and MuJoCo 3.3.7. Point `G1_XML` at `resources/robots/g1_description/scene.xml` in the [pinned Unitree checkout](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b). Keep its relative mesh paths intact. The [controller attribution](../agentmimic_tasks/controller/LICENSE.txt) covers the stock policy. Run from the repository root in a fresh output folder.

```sh
task=agentmimic_tasks/diagnosis
python -m pytest -q "$task"
python "$task/replay.py" --scene "$G1_XML" --split dev --out alerts/dev
python "$task/replay.py" --scene "$G1_XML" --split test --out alerts/test
```

Each split produces three files.

- `prompts.jsonl` contains `item_id` and `prompt`. Send only the prompt. The ID is a digest of its text.
- `records.jsonl` contains the answer key, guess, outcomes and measured trace. The trace axes are sample, signal and joint. Signals are the position offset from stance in radians, reported velocity in radians per second and requested angle offset in radians. Joint order follows `g1_policy.JOINTS`.
- `summary.json` counts exact diagnoses by condition, invalid replies, unnecessary corrections on healthy cases, falls, successful walks, recoveries and successful walks lost.

## What the solver sees

The 50 Hz controller requests 0.5 m/s forward motion. The alert time varies from 0.80 to 1.58 seconds. A motor fault negates one target offset from stance before the low-level servo. A sensor fault negates one velocity reading while the position remains correct. Healthy controls get the same alert. Each case starts with a fresh perturbation. Development uses right-leg faults. Test uses four starts per left joint and fault type, plus 24 healthy controls. Every prompt includes both legs in shuffled order.

For each joint, 17 samples give four cosine similarities rounded to three decimals. The rule and model receive the same measurements.

| Signal | Comparison |
| --- | --- |
| rate | Angle change over 20 ms against average reported velocity |
| follow | Measured angle against the command 40 ms earlier |
| normal | Motion over 40 ms against command minus initial angle |
| mirrored | Motion over 40 ms against negated command minus initial angle |

The rule picks the lowest rate below −0.5 as a sensor error. Otherwise, it examines the joint minimizing `follow + normal - mirrored`. A motor call requires negative follow and a mirrored score more than 0.5 above normal. Otherwise it chooses healthy.

## Score model answers

Use a fresh context per prompt. The answer must be `healthy`, `motor JOINT` or `sensor JOINT`. For each of the base and trained checkpoints, save one JSONL file per sampling seed under `answers/{base,trained}/seed{0,1,2}.jsonl`. Each line contains `item_id`, `content` and `finish_reason`. Use temperature 1, low effort, a maximum of 4,096 generated tokens, and request seed `run * 1_000_003 + prompt_index` with both indices starting at zero. Preserve all responses. Truncated and invalid responses are incorrect and leave the channel unchanged.

```sh
python "$task/compare.py" --scene "$G1_XML" --prompts alerts/test/prompts.jsonl \
  --answers answers --out alerts/models
```

The primary metric is exact fault type and joint, or a healthy decision on a healthy case. Always choosing healthy gets 24/72. After the diagnosis, the simulator starts again from the same initial state and applies the selected correction from the original alert time. A successful walk keeps the pelvis at least 0.5 m high for five seconds and travels at least 90% of the matched healthy distance. The simulator checks that an oracle correction reproduces the healthy distance within 1 µm.

`comparison.json` reports each sampling run, pooled counts and matched outcomes on diagnosis and walking. Three samples repeat the same 72 physical scenarios. This experiment assumes a known alert, accurate positions, clean timing and at most one affected channel. It does not test alert detection, simultaneous faults or recovery after a real fall.
