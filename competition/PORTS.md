# Can the robot find a reversed wire from its own recording?

In one simulation the robot fell after 3.10 seconds. We gave a detector the controller from before the wiring change, the controller from after it and two logs. One log contained exactly the inputs to the policy. The other contained exactly the commands it asked the motors to execute. The detector identified output 8, which drives the left hip. Reversing that command on a fresh start let the robot walk 2.258 metres. On the same fresh start without correction it fell after 2.72 seconds.

With ten readings, a detector using the controller files got 432 of 540 cases right. A detector using the readings alone got 378. By 25 readings the gap had gone. Waiting for more evidence reduced falls for both detectors in these trials.

Inkling wrote the edits before the walk. A separate numerical detector diagnosed the fault. When we asked the language model itself to [diagnose a problem after an alert](DIAGNOSIS.md), the trained model performed worse than the original.

## What can the two files tell us?

Suppose an edited policy takes a scrambled input vector `x`. If its first layer implements a conversion `T x + c`, its new input matrix is the old one multiplied by `T`. Knowing the original and edited matrices gives us a system of linear equations for `T`. The bias change gives us `c`. Apply the same reasoning to the last layer to recover the output conversion `A u + e`.

The [reader](../agentmimic_tasks/diagnosis/port_reader.py) solves both systems by least squares, adding both LSTM bias changes for the input shift. In this G1 policy the 256 × 47 input matrix has full column rank and the 12 × 32 output matrix has full row rank. We require an invertible output conversion. The method assumes the internal representation stays fixed. If it changes, the two matrices may no longer describe the wiring. A wrong edit may also fit the equations perfectly.

We checked the four inferred arrays against the true conversion after recording the decisions. They [matched](results/balanced/ports/coordinates.jsonl) within absolute and relative tolerances of 10⁻¹⁰ on 160 of the 162 runnable lookup edits and 66 of 162 runnable original edits. An equivalent implementation can fail this strict check. Two original edits had singular output maps. We counted their missing diagnoses as failures.

These are recovered coordinate maps. A [separate check of all controller weights](results/balanced/README.md#what-did-each-program-actually-change) compares 180 attempts per model. The manual prints a unit IMU quaternion to six decimals. On 39 of 60 manuals its length differs slightly from one. The scorer normalizes it. Among 114 strict original-model passes, 65 matched the normalized reference, another 40 matched direct use of the printed numbers and 8 matched the inverse transpose of that rotation matrix. One matched none of these.

On all 135 attempts with moved rows, including failures, the normalized counts were 50 for unmodified Inkling and 121 for V6. Adding 39 direct and 8 inverse-transpose matches brings the original to 97 in an exploratory comparison. We keep the map test above separate. The numerical detector makes the fault decisions.

The files tell us how to translate measurements. They cannot tell us which connection has gone wrong since installation. To do that, we need motion.

1. Fit the [same one-step velocity predictor](MONITOR.md#why-watch-the-whole-leg) on 32 healthy stock G1 walks. It uses 7,968 consecutive pairs of readings. Each stock walk includes small independent command perturbations. The predictor never sees the rewired hardware during calibration.
2. Translate the new observations back to stock position offsets and speeds. Invert the output conversion on requested commands. For a suspected speed reading, project position changes and measured speeds onto each drive and test which sign better explains the movement. A linked ankle can span two axes. Return the absolute input column, using the corresponding row of `A` times the speed rows of `T` to locate it.
3. For a suspected motor, predict the change in speed across the entire leg if one raw request had been negated. Test all twelve. Compare each residual with the ordinary prediction using the [calibrated costs](MONITOR.md#why-watch-the-whole-leg). Sum the improvement minus 0.1 over every transition. The fault is persistent from startup, so there is no change-point search. A speed score of at least 8 takes priority, then a motor score of at least 24. Otherwise return healthy.

[AgentMimic](https://arxiv.org/abs/2612.12289) motivated the policy-transfer task. [EDIT](https://arxiv.org/html/2612.14417v1) studies hidden sign reversals, including experiments with proprioception. [De Luca and Mattone](https://www.diag.uniroma1.it/~labrob/pub/papers/IROS05_FDI.pdf) studied actuator diagnosis from prediction errors. The question here is whether **reading an existing policy edit backwards** lets one stock predictor operate on unfamiliar ports without the target manual at diagnosis time. This is a different test, with no claim of priority or of beating those systems.

## A strong comparison with just the logs

The signal-only reader knows that position and speed each occupy a contiguous block of twelve channels in motor order. It locates both blocks by matching position changes with speeds, using absolute cosines so a reversal does not spoil the search. A cosine below −0.5 indicates a reversed speed. Otherwise it tests whether a command predicts an opposite change in the corresponding velocity, after controlling for current position, speed and a constant.

An early version made many unnecessary motor calls on [healthy development walks](results/balanced/ports/dev01/rows.jsonl). We chose the partial-correlation cutoff separately for each window using 32 development manuals from draw 32101. The [grid](results/balanced/ports/dev02/thresholds.json) used steps of 0.1 from 0 to 1, choosing the more conservative threshold on ties. The resulting cutoffs were 0.9 at 200 ms, 0.4 at 500 ms and 0.2 for the whole log. Both time and cutoff change. The controller-based method has extra information, including stock calibration. The comparison cannot isolate the contribution of the files alone.

## What we tested

We wrote the [plan](results/balanced/ports/PLAN.md) after seeing the [balanced model comparison](BY_NAME.md) and before applying these port faults. This follow-up reuses the same 60 manuals and all three samples from each model. We change the simulated wiring again after installation, before the first control tick. We negate one requested motor output before the transmission, negate one speed reading delivered to the policy, or leave the interface alone. The low-level servo retains correct feedback. A recorded request and the previous-action field both reflect what the policy asked for.

Each [assigned motor](results/balanced/ports/schedule.jsonl) occurs five times per seed. It supplies the motor and sensor cases for its manual. The reference is the exact raw output index, the absolute input index or a healthy verdict. The detector gets no manual, simulator state, onset label, reward or fall flag. Length can reveal early termination. Recordings stop at five seconds or the first fall. We score each window on every assigned case, using the available prefix for short recordings.

We repeated the recordings with a lateral push of ±0.4 N·s/kg over 100 ms starting after the 400 ms observation. Each model and setting has 540 opportunities. Eighteen missing installations per model account for 54 failures in every group of 540. No retry. All 972 available pairs had identical first 20 samples. We never pool the two settings. Intervals resample the 60 manuals 10,000 times with NumPy seed zero, carrying all paired attempts for a manual together. They are marginal intervals for fixed checkpoints.

## How long did diagnosis take?

The table shows [exact verdicts](results/balanced/ports/summary.json) out of 540 for the lookup fit without a push. The last column is the difference in percentage points, files and logs minus logs alone. The first row is the planned comparison.

| Observation window | Logs alone | Files and logs | With true maps | Difference and paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| 200 ms | 378 | 432 | 434 | +10.00 [6.85, 13.33] |
| 500 ms | 480 | 479 | 481 | −0.19 [−1.48, 1.30] |
| Whole recording | 482 | 480 | 481 | −0.37 [−1.48, 0.56] |

At 200 ms the files helped most on motor faults, with 121 correct versus 70 out of 180. They helped on healthy cases, 162 versus 153, and did worse on speed faults, 149 versus 155. With the whole recording, the files missed six of 486 launched cases. Five were coupled ankles. With the push, logs alone won 483 to 472. The true maps are a privileged control. They reveal the wiring but still leave the detector to infer the fault.

On the original model's installed edits, files and logs versus logs alone scored 402 versus 369 at 200 ms and 449 versus 477 on complete clean recordings. With the push the complete-record counts were 442 versus 478. The translation is less reliable when the original edit is wrong.

## Can the robot walk on a fresh start?

The experiment [saved every verdict](results/balanced/ports/diagnoses.jsonl) before simulating any [fresh starts](results/balanced/ports/restarts.jsonl). Only the verdict from the whole log determines the correction. The fault persists. The starting perturbation changes and every policy faces the same new start, without a push. Staying upright and reaching 90% of the healthy stock robot's distance in five seconds counts as a walk. This tests a reset. The robot does not stand itself back up.

| Decision for the lookup fit | Walks after clean log | Falls | Walks after pushed log | Falls |
| --- | ---: | ---: | ---: | ---: |
| Leave unchanged | 353 | 74 | 353 | 74 |
| Logs alone | 477 | 7 | 478 | 7 |
| Files and logs | 475 | 6 | 468 | 6 |
| True maps and logs | 475 | 6 | 468 | 6 |
| Consult logs alone when the file method says healthy | 480 | 6 | 480 | 6 |
| Supply the true fault and cancel it | 480 | 6 | 480 | 6 |

All rows have 540 trials. A short walk can stay upright. The file method gained 122 walks and lost none on clean logs versus leaving the fault alone. Against the signal method it gained three and lost five. Of 72 initial falls, 66 walked after correction on a fresh start. The six failed even with the correct sign because two underlying edits were already broken. On the original model, the file method gained 109 walks but also lost five and induced four falls on clean logs.

## What if we act before the fall?

We [planned a timing check](results/balanced/ports/TIMING.md) after seeing the accuracy results. It reuses the same starts. The simulator replays the original log until the decision, verifies a matching prefix, then changes the sign on the next tick, at 220 or 520 ms. It preserves the robot's pose, command history and recurrent state. This measures the effect of acting at a specified time. It assumes the reader finishes within one tick. We did not measure hardware or inference latency.

| Intervention on the first walk | Clean falls | Clean walks | Pushed falls | Pushed walks |
| --- | ---: | ---: | ---: | ---: |
| None | 72 | 358 | 116 | 329 |
| Logs at 200 ms | 49 | 404 | 78 | 383 |
| Files and logs at 200 ms | 24 | 446 | 30 | 437 |
| Logs at 500 ms | 8 | 471 | 16 | 453 |
| Files and logs at 500 ms | 6 | 470 | 11 | 456 |

Out of 540 unpushed attempts, the 200 ms file method averted 29 falls and induced four compared with the equally early signal method. The net reduction was 25 falls, or 4.63 percentage points [2.59, 6.67]. Waiting until 500 ms gave the simpler method 16 fewer falls than the early file method. See [all outcomes](results/balanced/ports/timing.jsonl) and the [counts by method and fault](results/balanced/ports/timing-summary.json). The clean 200 ms file method caused no new falls compared with no intervention, but this does not establish safety.

## Three cases worth inspecting

- Left hip, row 30. We selected a successful example for the film. No left-ankle motor fault caused a fall among the 30 installed unpushed examples. We therefore used the first eligible reversed motor, manual `00024`, sample 0. Both methods got it right by 500 ms. At 200 ms only the file method did. In the [continuous replay](results/balanced/ports/verify/early.json) it walked 2.272 m without a reset.
- Left ankle, row 402. Manual `00030`, sample 1. The file method and true-map control both called a coupled motor reversal healthy. Logs alone identified motor 1 by 500 ms. The uncorrected restart stayed upright but travelled only 1.574 m versus 2.218 m corrected.
- A correct decision that caused a fall, row 837. After a push, both methods identified motor 0 on manual `00074`, sample 2 at 500 ms. Without a correction the robot stayed up but travelled only 0.412 m. Compensating at 520 ms made it fall at 1.20 seconds.

Rows and channel indices start at zero. The [independent check](results/balanced/ports/verify/study.json) used a second implementation on 407,795 samples from 1,944 recordings. It reproduced 23,328 verdicts, including controls, and checked the [paired timelines](results/balanced/ports/verify/timing_counts.json) separately. We also replayed every [lost walk or new fall](results/balanced/ports/verify/harms.json) relative to leaving the lookup edits alone.

## Reproduction

From the checkout root, recount both studies with NumPy and the numeric records. This needs neither MuJoCo nor model access.

```bash
p=agentmimic_tasks/diagnosis
records=competition/results/balanced/ports
python3 "$p/port_stats.py" "$records"
python3 "$p/port_timing_stats.py" "$records"
```

To simulate again, first [produce the paired run and compact log](BY_NAME.md#check-the-weights-and-the-resulting-movement). Keep `DATA`, `check` and `scene` from that step and use the [pinned simulation environment](WALKING.md). Different model samples can give different results. The port study loads numerical controller arrays only.

```bash
set -euo pipefail
p=agentmimic_tasks/diagnosis
study="$check/ports"
args=(--trial "$DATA" --log "$check/primary.jsonl" --scene "$scene")
python3 "$p/port_study.py" "${args[@]}" --out "$study" --traces "$check/recordings"
python3 "$p/port_timing.py" "${args[@]}" --study "$study" --out "$study/timing.jsonl"
python3 "$p/port_stats.py" "$study" > "$study/summary.json"
python3 "$p/port_timing_stats.py" "$study" > "$study/timing-summary.json"
```
