# Rewire by Name measurements

At 4,096 tokens, reversing the angle rows took our [first table-trained fine-tune](../README.md) from 140 successful walks to zero out of 180. Rewire by Name (V6) walked 155 times on those reversed tables. We tested whether changing the examples could help. This page compares the selected follow-up fit with the unmodified public Inkling-2-Mini. [Method and reproduction](../../BY_NAME.md) · [Primary record](primary.json) · [360 attempts](primary.jsonl) · [Walking outcomes](walking/summary.json).

## First complete comparison on draw 32106

Command passes changed from **114/180** to **160/180**. Mean completion length fell 90.9%. A [rounding check](#how-much-did-rounding-matter) accounts for 14 of the 46 extra command passes. The difference was +25.6 percentage points. The 95% interval runs from +14.4 to +36.7. Counting passes across the three sampling seeds, the trained model did better on 32 manuals, worse on 10 and tied on 18. Failure to load a controller counts against both command accuracy and walking.

| Outcome | Original | Lookup |
| --- | ---: | ---: |
| Strictly above 0.999 | 114 | 160 |
| Unusable | 18 | 18 |
| Length stops | 6 | 0 |
| Tokens per answer | 22225.37777778 | 2021.44444444 |
| Mean command score | 0.71456611 | 0.88888889 |
| Walks reaching target | 139 | 160 |
| Falls | 21 | 2 |
| Upright but short | 2 | 0 |
| No launch | 18 | 18 |

The [ten-second trial](walking/trials.jsonl) is a separate measurement. The paired walking change was +11.7 points, with a 95% interval from +2.2 to +20.6. The original model produced 25 attempts that walked despite failing the command test. Lookup did that 0 times. The unmodified policy on its original interface walked 180/180 times. Transplanted without conversion it walked 0/180 times. The exact conversion walked 180/180 times.

## How much did rounding matter?

The manual calls the inertial sensor orientation a unit quaternion, a list of four numbers with length one. Printing six decimal places leaves 39 of 60 lists slightly off, by at most 8.10e-07. The scorer and all 630 V6 teaching programs rescale the four numbers to length one. Using them as printed can change the score even when the robot walks the same distance to a fraction of a millimeter.

For each joint we find its worst absolute command gap in radians, compute `exp(−gap / 0.01)`, then **average over joints**. A cutoff on this mean puts no single fixed limit on every joint's error. We kept the original rule, score strictly above 0.999. After seeing the results, we also recounted the same answers above 0.99 and above 0.9. These two exploratory cutoffs gave identical counts and paired intervals.

| Run | Analysis | Score | Original /180 | V6 /180 | Gain in points [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | Primary | > 0.999 | 114 | 160 | +25.56 [+14.44, +36.67] |
| Repeat | Primary | > 0.999 | 118 | 160 | +23.33 [+12.78, +34.44] |
| First | Post hoc | > 0.99 | 128 | 160 | +17.78 [+7.22, +27.78] |
| Repeat | Post hoc | > 0.99 | 133 | 160 | +15.00 [+6.67, +23.89] |

Each interval uses 10,000 paired bootstrap draws of 60 whole manuals with replacement, keeping both models and all three seeds together. The repeat used the same manuals. At 0.99 the two-sided sign-flip probabilities were 0.002192 and 0.002120, flipping each manual's net gain as a unit. These exploratory probabilities do not adjust for the choice of cutoff.

Only original-model attempts scored above 0.99 and at most 0.999. In the first run 13 matched the printed values directly. One (manual `00021`, seed 1) matched the inverse transpose of the rotation matrix from those values. All 15 in the repeat matched direct use. All 29 walked within 0.068 mm of the stock controller's distance from the same start. These numerical matches give no evidence of a deliberate shortcut.

Rounding thus accounts for 14 of the 46 extra strict passes in the first run and 15 of 42 in the repeat. The walking test is independent of the cutoff. Successful walks increased from 139 to 160 and from 140 to 161, out of 180 in each run. See the [first run](precision/primary.jsonl), [repeat](precision/replay.jsonl) and [recount](precision/summary.json).

## Same allowance and prompt for both models

The comparison ran on one H200 with three samples per manual, temperature one, low effort and a 32,000-token allowance including reasoning. Each batch has 60 manuals. Seconds below measure generation, excluding startup and checking programs. The [paired command](development/startup.json) took 2251.0 seconds with the model files and evaluation package in cache. It includes startup and scoring. We checked both commands and their arguments on the original and changed trees. This startup check uses the help flag and does not repeat inference.

| Seed | Model | Passes | Unusable | Length stops | Mean tokens | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | base | 37 | 7 | 3 | 22110.1 | 637.02 |
| 0 | trained | 56 | 4 | 0 | 2019.7 | 39.40 |
| 1 | base | 37 | 6 | 2 | 22700.0 | 637.99 |
| 1 | trained | 50 | 9 | 0 | 2019.6 | 36.95 |
| 2 | base | 40 | 5 | 1 | 21866.1 | 614.54 |
| 2 | trained | 54 | 5 | 0 | 2025.1 | 38.74 |

We [compared the tokenizers](development/tokenizer.json) in the inference image. The only change to the first fit's tokenizer configuration in the second fit selected local files. We obtained identical formatted prompts and token IDs from the original, first fit and second fit for all 60 main inputs. Including the development, layout, naming and general checks gives 2,668 prompt entries. A tokenizer check does not require sampling.

## Groups within the same 60 manuals

| Cases | Original | Lookup | Original unusable | Lookup unusable |
| --- | ---: | ---: | ---: | ---: |
| Whole draw | 114/180 | 160/180 | 18 | 18 |
| standard | 29/45 | 39/45 | 4 | 6 |
| shuffled | 31/45 | 37/45 | 5 | 7 |
| notes | 25/45 | 41/45 | 5 | 4 |
| field | 29/45 | 43/45 | 4 | 1 |
| Direct | 38/54 | 49/54 | 5 | 4 |
| Coupled | 76/126 | 111/126 | 13 | 14 |
| Matching input width | 36/54 | 50/54 | 6 | 2 |

The four layout groups are disjoint. Each contains 15 different manuals. The wiring and width rows reuse these manuals and overlap with the layout rows. Group differences alone do not identify the effect of a layout. [Layout records](primary-layouts.json) include outcomes by seed and pairs of answers. [The deterministic readers](reader.json) passed 30 and 60 of 60 respectively. Their [complete record](reader.jsonl) includes all four renderings of each problem, for 240 presentations of 60 interfaces.

## What did each program actually change?

We compared each saved array with two calculations, one that looks up each joint by name and one that takes the angles in the order printed. The comparison includes all layers, biases and recurrent weights. A complete match requires each element to agree to 1e-10 absolute plus 1e-10 relative tolerance. A different but functionally equivalent implementation can fail this check.

| Layout | Model | No edit | Name only | Printed order only | Both | Neither |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| standard | base | 4 | 0 | 0 | 15 | 26 |
| standard | trained | 6 | 0 | 0 | 39 | 0 |
| shuffled | base | 5 | 18 | 0 | 0 | 22 |
| shuffled | trained | 7 | 37 | 0 | 0 | 1 |
| notes | base | 5 | 15 | 0 | 0 | 25 |
| notes | trained | 4 | 41 | 0 | 0 | 0 |
| field | base | 4 | 17 | 0 | 0 | 24 |
| field | trained | 1 | 43 | 0 | 0 | 1 |

The 15 standard manuals list joints in controller order, so those two calculations coincide. On the 45 other manuals the original model matched the complete normalized name-based prediction 50 times out of 135 attempts, and the lookup model matched it 121 times. The groups contain different manuals. See the [full results](order/summary.json) and the [recomputed scores and array hashes](order/records.jsonl).

**Exploratory weight check.** Across all 180 original-model attempts in the first run, 114 passed the strict score. Among those, 65 matched the normalized reference, another 40 matched the direct calculation and 8 matched the inverse transpose. One matched none of the three. We test the normalized reference first because the predictions can coincide.

Looking instead at **all 135 attempts with moved rows**, including failures, 50 matched the normalized prediction, 39 more matched direct use and 8 more matched the inverse transpose. That makes 97/135 in the broader family. V6 matched the normalized prediction 121/135 times. We keep the original table above and the [separate comparison of recovered coordinate maps](../../PORTS.md) unchanged.

Of the two lookup programs that ran but failed the score, [one matched an edit with unit gear ratios and one a fixed standing angle](order/two-errors.jsonl). Both led to falls. The comparison tests the numerical edits.

## Can an installer tell when to ask again?

For each manual, take the first program that returns finite arrays with the right names and shapes. An incorrect but runnable edit ends the search. After three errors, count no success. This [rule](../../RETRIES.md) uses the recorded attempts in seed order. No feedback enters any prompt. It gets a fresh physical test on three new starts per manual, 180 distinct perturbations paired across policies and checkpoints.

| Model | Rule | Calls | Output tokens | Passed / 60 | Wrong edit | No edit | Walked / 180 | All three / 60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | first | 60 | 1,326,605 | 37 | 16 | 7 | 138 | 46 |
| base | retry | 68 | 1,519,180 | 42 | 18 | 0 | 159 | 53 |
| trained | first | 60 | 121,179 | 56 | 0 | 4 | 168 | 56 |
| trained | retry | 64 | 129,350 | 60 | 0 | 0 | 180 | 60 |

Using the retry rule on both models, the paired walking change was +11.67 percentage points (95% interval +3.33 to +20.00). [Decision and simulation records](retry/records.jsonl) · [All contrasts and controls](retry/summary.json). The primary result gives every attempt one vote. The installer analysis is a separate policy replay. It does not measure end-to-end latency.

After seeing the result we checked all [six possible orders](retry/orders/summary.json). The lookup fit installed correct controllers on 59 to 60 of the 60 manuals. Across [all orders and starts](retry/orders/records.jsonl), 58 manuals always walked, versus 41 for the original. The [672 launches](retry/orders/simulations.jsonl) use each distinct file once on each start. All orders reuse the same three answers.

## Can a separate monitor help while the robot is already walking?

The earlier [monitor](../../MONITOR.md) has a second stream of measurements on the body side of the replacement interface. It can change the sign of one channel. No language model is running during the walk. After the separate alert test, we repeated the monitor experiment on the new edits. The same fault types and start schedule as the first study are used here. Results from the two studies are related.

Each of 180 attempts per system gets three five-second scenarios, one motor reversal, one reported velocity reversal and one healthy walk. The 540 opportunities include every unusable edit. A successful walk must avoid a fall and cover at least 90% of the unmodified healthy robot's distance. The analytical conversion is a separate control.

| Controller edit | Walked alone | With monitor | Gained | Lost | Falls prevented | Falls caused | Missing edit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 352 | 414 | 63 | 1 | 52 | 2 | 54 |
| trained | 401 | 479 | 78 | 0 | 62 | 1 | 54 |
| reference | 455 | 539 | 84 | 0 | 65 | 1 | 0 |

The change for the lookup model when adding the monitor was +14.44 [+12.04, +16.85] percentage points. With the monitor on both systems, changing the original model to the lookup model gave +12.04 [+2.59, +21.11] points. Intervals keep all nine scenarios for one manual together. A prevented fall may still end short of the distance target. [Summary and per-fault effects](diagnosis/combined.json) · [Every trial and action time](diagnosis/combined.jsonl).

### What if the detector has only the controller files and the policy's logs?

In a [different experiment](../../PORTS.md), the fault affected one raw port from startup. After 200 ms, the numerical detector using the controller files got 432 of 540 cases right versus 378 for a signal-only rule. By 500 ms the two counts were 479 and 480. See [decisions](ports/diagnoses.jsonl), [fresh starts](ports/restarts.jsonl) and [estimates](ports/summary.json). On a [later replay without a reset](ports/timing-summary.json), waiting until 500 ms reduced falls for both methods. The detectors use the same installed controllers as the main comparison.

## How we chose this fit

The [development comparison](development/screen.json) used draw 32101 before the new measurement. We used one answer per presentation, a 4,096-token allowance and the same settings for both trained models. The field layout was held out of this choice. We specified that a tie would retain the earlier fit.

| 32 cases per layout | Table fit | Lookup fit |
| --- | ---: | ---: |
| standard | 25 | 29 |
| shuffled | 0 | 31 |
| notes | 0 | 28 |
| Total out of 96 | 25 | 88 |

[Development attempts](development/screen.jsonl) · [Rechecked arrays](development/screen-arrays.jsonl) · [Training](development/training.json) · [All 249 training steps](development/training-steps.jsonl) · [Source hashes](development/source.json) · [Training checks](development/checks.json) · [Wiring overlap](development/overlap.json) · [Verified snapshots](development/pinned.json).

## Other skills

We reused identical original-model responses to the same prompts and seeds from the [first study](../README.md#other-skills-and-diagnosis). The new checkpoint ran alone on another H200. These are paired answers from separate runs with a 4,096-token allowance. The percentages are differences in points with paired 95% intervals across questions. Each question has three answers. The two math splits are disjoint. The combined row counts each answer once.

| Test | Original | Lookup | Change [95% interval] |
| --- | ---: | ---: | ---: |
| GSM8K first 200 | 582/600 | 566/600 | -2.67 [-4.83, -0.67] |
| GSM8K remaining | 3253/3357 | 3218/3357 | -1.04 [-1.58, -0.54] |
| GSM8K combined | 3835/3957 | 3784/3957 | -1.29 [-1.84, -0.76] |
| ARC Challenge | 288/300 | 287/300 | -0.33 [-3.33, +2.67] |
| JSON operations | 180/180 | 180/180 | +0.00 [+0.00, +0.00] |
| Strict IFEval | 1465/1623 | 1351/1623 | -7.02 [-9.24, -4.87] |
| After-alert diagnosis | 168/216 | 90/216 | -36.11 [-44.91, -27.78] |

The strict instruction test requires all constraints on a prompt. Of 2,502 individual constraints the original met 2,324 and lookup met 2,194. Requiring normal stops as well as full prompt compliance leaves 1,465 and 1,351 successes respectively. The JSON task checks operation and argument selection only. The alert task asks which signal changed after an externally supplied warning. Neither task is part of training. The regressions are measured. Whether shorter reasoning caused them remains untested.

In the alert task, the lookup model correctly diagnosed 90/216. Applying its decisions changed successful walks from 174 to 161. The decisions prevented 15 falls and caused 36, including 25 falls on healthy systems. See [the separate diagnosis experiment](../../DIAGNOSIS.md).

### Where did instruction following get worse?

This is a breakdown after seeing the result. A prompt can contain several conditions. Of 2,502 individual conditions across three seeds, the total met fell by 130. Length requirements account for a net 58 fewer, and checks on keywords or letter counts account for 43. Each condition contributes to exactly one family. Counts in different families can describe the same failed answer.

| Constraint family | Checks | Original met | Lookup met | Net |
| --- | ---: | ---: | ---: | ---: |
| change_case | 267 | 215 | 204 | -11 |
| combination | 195 | 174 | 167 | -7 |
| detectable_content | 159 | 159 | 157 | -2 |
| detectable_format | 471 | 462 | 457 | -5 |
| keywords | 489 | 460 | 417 | -43 |
| language | 93 | 93 | 90 | -3 |
| length_constraints | 429 | 388 | 330 | -58 |
| punctuation | 198 | 177 | 176 | -1 |
| startend | 201 | 196 | 196 | 0 |

We checked whether running out of tokens explained the lost prompts. In the 1,598 paired attempts where both models finished normally, strict passes dropped from 1,454 to 1,349. This explains 105 of the net 114 fewer passes. We keep all attempts, including length stops, in the main instruction score. [All constraint families and paired counts](secondary/instruction-detail.json).


[Original comparison inputs and hashes](secondary/matched.json) · [First group](secondary/summary.json) and [attempts](secondary/attempts.jsonl) · [Remaining math](secondary/math-followup.json) and [attempts](secondary/math-followup.jsonl) · [Combined math](secondary/all-math.json) · [Instructions](secondary/instructions.json) and [grades](secondary/instructions.jsonl) · [Alert decisions](diagnosis/models.json) and [grades](diagnosis/models.jsonl).

## What changed when we reversed only the rows?

Here each of the 60 manuals appears in every condition with three seeds per condition, so we can compare presentations on the same wiring. The first table-trained fine-tune and V6 ran separately on H200s with the same request seeds and 4,096-token allowance. The last two columns count all-layer matches to the correct and reversed transformations within tolerance. Some usable edits match neither.

| Description | Fit | Passed | Walked | Fell | Short | No launch | Correct weights | Reversed weights |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| table | table | 140 | 140 | 1 | 2 | 37 | 140 | 0 |
| table | lookup | 160 | 160 | 0 | 0 | 20 | 160 | 0 |
| table reversed | table | 0 | 0 | 134 | 0 | 46 | 0 | 129 |
| table reversed | lookup | 155 | 155 | 2 | 0 | 23 | 155 | 0 |
| sentences | table | 19 | 19 | 22 | 0 | 139 | 19 | 0 |
| sentences | lookup | 161 | 161 | 6 | 0 | 13 | 161 | 0 |
| sentences reversed | table | 0 | 0 | 44 | 0 | 136 | 0 | 9 |
| sentences reversed | lookup | 155 | 157 | 4 | 0 | 19 | 155 | 0 |

We first compute reversed minus ordinary pass rate on each manual within each model. We subtract the first fit's change from the second's. Positive numbers mean a smaller penalty for reversing rows. This interaction was +75.00 [+65.00, +84.44] percentage points on tables and +7.22 [-1.11, +16.67] points on sentences. Intervals keep all answers for each manual together. Check the absolute counts alongside the interaction. Two equally low scores can produce no reversal penalty.

[Paired effects](format/interaction.json) · [New model attempts](format/trials.jsonl) · [Scores](format/summary.json) · [Sampling](format/settings.json) · [Arrays](format/arrays.jsonl) · [Numerical matches](format/order.json) · [Walks](format/walking/summary.json) and [records](format/walking/records.jsonl) · [Controls](format/walking/controls.jsonl) · [First model](../format/summary.json).

## What if every name changes?

One checkpoint, one H200 job and another 60 manuals (draw 32107). Each already has shuffled angle rows. Swap the left and right names consistently across the source controller, motor list and angles. Or replace every joint name by a random-looking ID. The numbers and controller weights stay fixed. The same three seeds give 180 attempts per row at a 4,096-token cap. Differences are in percentage points relative to familiar names. The swap was the first contrast specified. Shorter IDs also affect token counts. A simple reader recovered the exact same weights for all 180 prompts.

| Names | Passed | Unusable | Length stops | Mean tokens | Change [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| familiar | 156 | 23 | 0 | 2018.5 | Reference |
| swapped | 145 | 33 | 0 | 2016.2 | -6.11 [-13.89, +2.22] |
| codes | 151 | 26 | 0 | 1837.9 | -2.78 [-10.56, +5.00] |

[Input audit](labels/inputs.json) · [Settings](labels/settings.json) · [Summary](labels/summary.json) · [All 540 attempts](labels/trials.jsonl) · [Rechecked arrays](labels/arrays.jsonl).

## Repeat on the clean upstream tree

With the exact same command, the original passed 118/180 and the lookup model passed 160/180. The paired difference was +23.33 [+12.78, +34.44] percentage points. The [repeat](replay.json) and [its 360 attempts](replay.jsonl) stay separate. The command took 2239.4 seconds.

We checked [every runnable controller](replay-order/records.jsonl) on the same [three physical starts](replay-walking/trials.jsonl) per manual. The stock controller, unmodified wiring control and exact reader gave the same measurements as in the first run. The original model's edits walked 140/180 times and the lookup model's edits walked 161/180 times. See the [walk intervals](replay-walking/summary.json) and [layout breakdown](replay-layouts.json). This measures run-to-run variation on the same manuals.

## Check the results on CPU

From the checkout root, the following commands use the saved scores, timestamps and hashes. No checkpoint, GPU or model-generated Python is needed.

```bash
kit=agentmimic_tasks/surgery
out=competition/results/balanced
python3 "$kit/layout_screen.py" --recount "$out/development/screen.jsonl"
python3 agentmimic_tasks/diagnosis/port_stats.py "$out/ports"
python3 agentmimic_tasks/diagnosis/port_timing_stats.py "$out/ports"
python3 "$kit/layout_effects.py" balanced "$out/primary.jsonl"
python3 "$kit/imu_audit.py" "$out"
python3 agentmimic_tasks/controller/retry_walking.py --verify-mixed --logs "$out/primary.jsonl" --out "$out/retry"
python3 "$kit/layout_effects.py" interaction competition/results/format/trials.jsonl "$out/format/trials.jsonl"
python3 "$kit/joint_labels.py" --recount "$out/labels/trials.jsonl"
```

The [IMU recount](../../../agentmimic_tasks/surgery/imu_audit.py) joins both score logs to the walking and array records. It uses the saved classification for each archive. With the original numeric archives, add `--arrays PRIMARY_ROOT REPEAT_ROOT --out NEW_DIRECTORY` to recompute classifications as well. Each root holds `items.jsonl` and `weights/{base,trained}/seed{0,1,2}/<item_id>.npz`. The public measurements contain hashes, distances and classifications, without generated programs. Gemini 4 Neon in Google Antigravity flagged the rounding issue in an independent review.

For supplementary comparisons, each [group of measurements](other-comparisons.json) lists its own conditions. See the [Modal application report](../modal.json) for both experiments and the [project-wide index](../README.md) for the earlier pilots, diagnosis and retry studies.
