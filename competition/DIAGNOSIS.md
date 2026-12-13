# Can one short recording identify a reversed channel?

A simulated Unitree G1 receives an alert as it walks. The solver sees 320 ms of command and sensor evidence for all 12 leg joints. It must name a single fault and joint, or say the robot is healthy. The task separates getting the diagnosis right from walking successfully after a reset.

[Section 4.1 of EDIT](https://arxiv.org/html/2612.14417v1) already studies undisclosed sign reversals and online policy weight edits. Here we isolate a single diagnosis on G1, include false alerts, and evaluate a predetermined interface correction on a second run. The walking policy stays fixed. For the separate test without an alert, see [continuous monitoring](MONITOR.md).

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

## Did learning the wiring also teach diagnosis?

Both trained models performed worse than unmodified Inkling here. Acting on either model's answers led to fewer successful walks than leaving the robot alone. The signal rule left all 24 healthy cases alone.

| Method | Motor correct | Sensor correct | Healthy correct | All correct | Walked after reset |
| --- | ---: | ---: | ---: | ---: | ---: |
| Leave every channel alone | 0/24 | 0/24 | 24/24 | 24/72 | 58/72 |
| Signal rule | 22/24 | 24/24 | 24/24 | 70/72 | 71/72 |
| Original Inkling | 66/72 | 71/72 | 31/72 | 168/216 | 175/216 |
| First fit, ordered tables | 8/72 | 40/72 | 0/72 | 48/216 | 157/216 |
| New fit, lookup by name | 33/72 | 55/72 | 2/72 | 90/216 | 161/216 |

The two fixed methods ran once each. For seeds 0, 1 and 2, original Inkling got 56, 57 and 55 cases right. The first fit got 18, 16 and 14. Of the 216 paired answers, 47 were both correct, 121 were correct only before training, one was correct only after training and 47 were both wrong. One original answer ran out of tokens.

Without any change, 174 of the 216 repeated walks met the distance target. The original model recovered 40 failed walks and spoiled 39 successes. The first fit recovered six and spoiled 23. In the matched runs, both passed 126 walks, only the original passed 49, only the first fit passed 31 and neither passed ten. A successful walk alone is weak evidence for a correct diagnosis here. Most of the untreated robots could already walk.

We tested [the new fit](BY_NAME.md) later on the same cases and seeds. It got 33, 29 and 28 right. Acting on its [216 answers](results/balanced/diagnosis/models.jsonl) recovered 19 failed walks and spoiled 32 successes. It prevented 15 falls and caused 36. Of 72 healthy cases, it correctly left two alone, gave two invalid answers and proposed 68 unnecessary changes. Those changes made 25 healthy robots fall. [The experiment using only the controller files and recorded signals](PORTS.md) gives the decision to a separate numerical detector.

## Could a correction still help during the same walk?

This supplementary test reuses all 72 scenarios after the restart study. It uses the fixed signal rule. No language model runs in the control loop. The first 17 commands stay unchanged, including the command recorded at +320 ms. The earliest correction takes effect at +340 ms. With the same sensor record and decision, also wait an extra 100 or 300 ms before intervening. Compare against access to the true fault at each delay. The experiment checks that each run matches the untreated robot's physical state and previous action up to the intervention.

```sh
python "$task/live.py" --scene "$G1_XML" --reference alerts/test/records.jsonl --out alerts/live
```

A pass requires staying up for five seconds and reaching 90% of the healthy robot's distance from the same start. The untreated controller passed 58 times and fell eight times. All 14 failures were among the 24 reversed motor commands. All 24 false alerts and all 24 velocity reversals passed even without correction.

| Time from alert | Rule passes | Rule falls | Known-fault passes | Known-fault falls |
| --- | ---: | ---: | ---: | ---: |
| 340 ms | 70 | 1 | 71 | 0 |
| 440 ms | 69 | 1 | 70 | 0 |
| 640 ms | 65 | 1 | 66 | 0 |

At 340 ms the rule prevented seven falls, caused no new falls, restored 12 passes and lost none. It mistook a left hip pitch fault for a roll fault, bringing the fall forward from 3.32 to 2.54 seconds. It also missed a left ankle pitch reversal that still passed. A separate ankle pitch reversal illustrates the cost of delay. That robot fell untreated. At the three correction times it stayed upright and covered 2.14, 1.55 and 1.59 m against 2.18 m when healthy. Only the first met the distance target.

These are simulated delays after a supplied alert. The experiment measures neither alert detection nor inference latency. The videos illustrate individual cases. All rates count the original 72 scenarios.
