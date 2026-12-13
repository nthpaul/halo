# Rewire measurements

This index covers the first study, the table-trained model and the separate numerical monitor. The [follow-up comparison](balanced/README.md) starts again from the original weights, changes the teaching examples and uses a new test. The two sets of results stay separate.

A reader gets one manual and writes one edit to the weights of the same Unitree G1 controller. Inkling trained on 630 examples with 6 to 10 joints. The test uses 12 joints. See the [task and training recipe](../TRANSFER.md), [walking test](../WALKING.md) and [manifest](../submission.yaml).

At the original limit, training reduced generated tokens by 91.11%. More edits matched the commands. Fewer attempts led to a successful walk. Both differences in success rates have paired intervals that include zero. In a separate short-budget test, only the trained model delivered a usable program.

## Which attempt counted in the first study?

The original model passed **119/180** attempts. The trained model passed **137/180**. We chose the checkpoint on development examples. We designated the first complete, verified comparison on the project checkout as primary before generating any test answers. We report the run on the upstream checkout separately. We neither pooled the two runs nor selected the better one.

Each row has 60 manuals and three attempts per manual, one for each seed. A pass requires a score strictly above 0.999. The final column shows the trained pass rate minus the original, in percentage points, with a paired 95% bootstrap interval. We resample 60 whole manuals with replacement 10,000 times using seed 0, keeping each manual's three attempts together. Displayed values are rounded to nearest. Use the linked JSON files for full precision.

| Comparison | Original | Trained | Original per seed | Trained per seed | Change [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Primary](primary.json) | 119/180 | 137/180 | 43 / 42 / 34 | 43 / 48 / 46 | +10.00 [-1.67, +21.67] |
| [Unchanged Halo](replay.json) | 117/180 | 143/180 | 41 / 39 / 37 | 48 / 44 / 51 | +14.44 [+3.33, +25.00] |
| [Motor notes](notes.json) | 112/180 | 0/180 | 38 / 39 / 35 | 0 / 0 / 0 | -62.22 [-70.00, -54.44] |
| [New manuals, 4096 tokens](budget.json) | 0/180 | 139/180 | 0 / 0 / 0 | 45 / 48 / 46 | +77.22 [+71.67, +82.78] |

We also compared the [two runs request by request](comparisons.json). A matching outcome means the same pass or fail decision for the same prompt and random seed. An exact text match means the nonempty final answers have the same SHA-256 digest. These counts use the same 180 requests per model as above.

| Model | Passed both | Failed both | Primary only | Repeat only | Same nonempty text | Both empty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 87 | 31 | 32 | 30 | 3 | 0 |
| trained | 120 | 20 | 17 | 23 | 69 | 0 |

Of the 60 primary manuals, 26 had more passes after training, 16 had fewer and 18 had the same count. These intervals describe variation across this family of manuals. They cannot measure uncertainty from retraining the model, trying another body or changing the whole task. The subgroups and additional comparisons below are descriptive.

| Primary subset | Original | Trained | Change [95% interval] |
| --- | ---: | ---: | ---: |
| Independent motors | 40/51 | 36/51 | -7.84 [-33.33, +17.65] |
| Both ankles linked | 79/129 | 101/129 | +17.05 [+5.43, +29.46] |

| Primary model | Invalid edits | Length stops | All three passed | None passed | Mean score |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 11 | 1 | 23 | 6 | 0.75155 |
| trained | 42 | 0 | 28 | 2 | 0.76111 |

Invalid and length-limited answers can overlap. They stay in the denominator. No success here is a best-of-three score.

The size of the difference depends on how close the commands must be. Below we vary the cutoff after the experiment. The main criterion remains strictly above 0.999. The continuous mean score changed by +0.00956 (95% interval -0.09165 to +0.10903).

| Score above | Original / 180 | Trained / 180 | Change in points [95% interval] |
| --- | ---: | ---: | ---: |
| 0.9 | 135 | 137 | +1.11 [-8.89, +11.11] |
| 0.99 | 134 | 137 | +1.67 [-8.89, +11.67] |
| 0.999 | 119 | 137 | +10.00 [-1.67, +21.67] |
| 0.9999 | 77 | 137 | +33.33 [+20.56, +45.56] |
| 0.99999 | 67 | 137 | +38.89 [+26.11, +51.11] |

## What could a prompt or a parser do?

- With [one worked example](example.json), the original model passed 124/180 attempts. Compared with that prompt, the trained model without an example changed the pass rate by +7.22 [-2.78, +17.22] points. The example was fixed in advance from a six-joint training example. It adds input tokens. This control runs in a separate job.
- With the motor table rendered as notes and the named home positions reversed in order, the [change relative to the standard prompt](comparisons.json) was -3.89 [-13.33, +5.00] points for the original model and -76.11 [-82.78, -68.89] for the trained model.
- The [4096-token comparison](budget.json) uses 60 additional manuals. With a worked example, the original model passed 0/180. The trained model's difference from that prompt was +77.22 [+71.67, +82.78] points. The manuals changed along with the limit. Comparing this row with the primary result cannot isolate the effect of the limit.
- The [deterministic reader](manual-reader.json) solved the 120 primary and short-budget manuals and the 60 alternate renderings of the primary set. It knows the formats and the conversion. With a fixed schema, this is a practical solution.
- We took each saved primary edit and [assigned it to another manual with the same input width](walking/mismatch.json). The original model passed 0/180 and the trained model passed 0/180 under this mismatch. Missing edits failed.

On the fresh short-budget set, both original-model prompts ran out of tokens in every attempt. All 360 final answer fields were empty. The trained model had one such stop. It returned 141 usable edits of which 139 passed. The test measures the ability to finish and solve the problem under the stated sampler. The original model did deliver solutions given more room on the first set.

## Which line of the manual did the model rely on?

We inspected the [saved weights](joint-order/records.jsonl) after the failure on notes. We predicted the weights that would result from reading the home angles in the order printed, even when it disagrees with the labels. The [comparison](joint-order/summary.json) uses absolute and relative tolerances of 1e-10. Of 42 usable trained edits in the notes condition, 42 matched the reversed input bias, 36 matched the entire reversed output layer and 17 matched the reversal in every layer. All 138 usable trained edits for the original format matched the correct input bias and output layer. The remaining program failures left no arrays to inspect.

The first notes test changed two things at once. We followed it with a [separate study](format/summary.json) on the trained checkpoint. We took the first 60 G1 manuals from seed 32105 and generated four versions of each. Fifteen had independent motors and 45 had two linked ankles. The [split check](format/overlap.json) found at most three shared motor rows with any training case. The same three seeds and 4,096-token cap apply to all versions.

| Format and home angles | Usable | Passed | Passes by seed | Length stops | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Table, ordinary order | 143 | 140/180 | 52 / 44 / 44 | 1 | 1,904.3 |
| Table, reversed | 134 | 0/180 | 0 / 0 / 0 | 0 | 1,897.4 |
| Sentences, ordinary order | 41 | 19/180 | 10 / 4 / 5 | 4 | 2,051.3 |
| Sentences, reversed | 44 | 0/180 | 0 / 0 / 0 | 6 | 2,026.6 |

The changes below are percentage points with 95% intervals from resampling manuals. We specified the pass change from reversing the rows of tables and the usability change from sentence descriptions with ordinary row order as the main comparisons for this follow-up. A usable edit produces finite, correctly shaped arrays. It can still move the wrong joints.

| Change to the manual | Passed [95% interval] | Usable [95% interval] |
| --- | ---: | ---: |
| Reverse rows in a table | -77.78 [-83.89, -71.11] | -5.00 [-12.22, +1.67] |
| Reverse rows in sentences | -10.56 [-16.67, -5.56] | +1.67 [-8.33, +11.11] |
| Use sentences, ordinary order | -67.22 [-76.11, -57.78] | -56.67 [-66.67, -46.11] |
| Use sentences, reversed | +0.00 [+0.00, +0.00] | -50.00 [-58.89, -40.56] |

See [all 720 attempts](format/trials.jsonl), [sampling conditions](format/settings.json), [archive checks](format/arrays.jsonl) and the [reproduction instructions](../TRANSFER.md#what-broke-when-only-the-rows-moved). This study tests one checkpoint and a short budget. It cannot explain every error in the longer run.

The [layer comparison](format/order.json) uses both the correct solution and the predicted reversal as references. On reversed tables 129 of 134 usable edits matched the predicted reversal in every layer. All 134 fell in the [simulator](format/walking/summary.json). Another 46 never ran. The [records of simulated outcomes](format/walking/records.jsonl) cover every attempt, including missing controllers. The [controls](format/walking/controls.jsonl) use matched starting positions. See the [protocol](../TRANSFER.md#what-broke-when-only-the-rows-moved).

## Cost of generating the answers

All runs used one H200 per job, matched serving settings and low reasoning effort. Every row covers 180 requests. Times are elapsed seconds to generate each batch of 60 after server startup. They include waiting for long completions, exclude loading and scoring, and are specific to the batch and hardware. Token counts include failed and truncated answers. Tokens per pass divide total generated tokens by the number of passes. They exclude input tokens and training. This ratio does not imply the system can recognize a working edit without testing it.

| Run / model | Passes | Tokens per answer | Tokens per pass | Seed 0, s | Seed 1, s | Seed 2, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| primary / base | 119 | 21,421.4 | 32,402.2 | 609.5 | 588.9 | 608.7 |
| primary / trained | 137 | 1,903.7 | 2,501.3 | 48.3 | 34.1 | 35.6 |
| replay / base | 117 | 22,172.0 | 34,110.7 | 647.2 | 631.7 | 611.7 |
| replay / trained | 143 | 1,899.8 | 2,391.4 | 37.2 | 35.1 | 41.6 |
| notes / base | 112 | 22,502.6 | 36,164.9 | 659.9 | 635.0 | 621.4 |
| notes / trained | 0 | 2,739.7 | undefined | 62.1 | 233.2 | 268.4 |
| example / base + example | 124 | 17,492.0 | 25,391.6 | 503.6 | 520.1 | 528.8 |
| budget / base | 0 | 4,096.0 | undefined | 92.5 | 83.6 | 81.2 |
| budget / base + example | 0 | 4,096.0 | undefined | 92.3 | 89.4 | 89.3 |
| budget / trained | 139 | 1,901.1 | 2,461.9 | 39.5 | 47.6 | 34.6 |

The complete paired command took 2172.8 seconds in the project tree and 2243.5 seconds on the unchanged upstream checkout, with both model revisions and evaluation code cached beforehand. Each job measured the original and trained models sequentially. [Tokenizer checks](development/tokenizer.json) show the two cached tokenizers produced the same rendered text and token IDs for all 732 prompts when run with Transformers. Completion token counts came from the model server. The [offline startup checks](development/startup.json) separately tested the single-model command's argument choices and help path, without sampling.

## Could the edited controller walk?

For each saved edit, we used the same initial state and task as its paired comparison. A walk must last ten seconds and reach at least 90% of the stock distance. The last two columns compare the command test with this separate outcome.

| Model | Walked | Fell | Short | No usable rollout | Passed but did not walk | Walked without passing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 146 | 20 | 3 | 11 | 0 | 27 |
| trained | 137 | 1 | 0 | 42 | 0 | 0 |

The [paired change in walking success](walking/summary.json) was -5.00 [-15.00, +5.00] percentage points. The exact conversion walked on all 180 starts. The unmodified policy on changed electronics fell every time. [Omitting the conversion of the previous command](walking/history.json) also resulted in 180 falls, despite matching the first command. The simulations use three initial states reused across all manuals. No physical trials took place.

We repeated the [previous-command intervention](walking/learned-history.json) on the actual model edits. Only the input columns for that command were set back to the stock ones. The original model had 119 passes before replacement and 0 afterward. The trained model had 137 before and 0 afterward. The denominator stays at 180 per model. This intervention reruns only the command test. The simulator rollouts above used the intact model edits.

## What happens if we ask again only after a program error?

The [retry rule](../RETRIES.md) uses the first edit that returns finite arrays of the right shape and name. The choice never sees the scores or walks. We noticed that 42 of the 43 trained failures were visible program or weight errors, compared with 11 of 61 original failures. We developed this rule retrospectively and fixed it before the new 4,096-token test. The main single-answer measurements above include every attempt.

Each row below covers 60 manuals. First means seed 0 only. Retry means up to three requests, stopping at the first usable edit. The next five columns count [requests, failure types and generated tokens](retry.json) under that policy. Walking results use [three fresh matched starts](walking/retry/combined.json) per manual. Each selected edit stays fixed across its three starts. An absent edit fails all three. The last column counts manuals on which every start passed.

| Run / model | First / 60 | Retry / 60 | Calls | No edit | Wrong edit | Tokens | Tokens per pass | First walks / 180 | Retry walks / 180 | All starts / 60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary / Original | 43 | 44 | 61 | 0 | 16 | 1,301,505 | 29,579.7 | 156 | 159 | 53 |
| Primary / Trained | 43 | 58 | 82 | 2 | 0 | 156,777 | 2,703.1 | 129 | 174 | 58 |
| Repeat / Original | 41 | 46 | 65 | 0 | 14 | 1,461,509 | 31,771.9 | 144 | 159 | 53 |
| Repeat / Trained | 48 | 58 | 74 | 1 | 1 | 140,160 | 2,416.6 | 144 | 174 | 58 |
| Reworded / Original | 38 | 44 | 67 | 0 | 16 | 1,555,747 | 35,357.9 | 138 | 156 | 52 |
| Reworded / Trained | 0 | 0 | 146 | 29 | 31 | 419,401 | undefined | 0 | 0 | 0 |
| Worked example / Original | 43 | 54 | 81 | 3 | 3 | 1,396,723 | 25,865.2 | 129 | 162 | 54 |
| 4,096 / Original | 0 | 0 | 180 | 60 | 0 | 737,280 | undefined | 0 | 0 | 0 |
| 4,096 / Trained | 45 | 60 | 76 | 0 | 0 | 143,699 | 2,395.0 | 135 | 180 | 60 |
| 4,096 / Original + example | 0 | 0 | 180 | 60 | 0 | 737,280 | undefined | 0 | 0 | 0 |

Changes below compare the trained model against the original with the same retry rule. The last two rows give the original model a worked example. Both outcomes use whole manuals as the resampling unit.

| Comparison | Command test, points [95% interval] | Walking, points [95% interval] |
| --- | ---: | ---: |
| Primary | +23.33 [+11.67, +35.00] | +8.33 [-1.67, +18.33] |
| Repeat | +20.00 [+8.33, +31.67] | +8.33 [+0.00, +16.67] |
| Reworded | -73.33 [-83.33, -61.67] | -86.67 [-95.00, -78.33] |
| 4,096 | +100 (all pairs) | +100 (all pairs) |
| Against example | +6.67 [-1.67, +15.00] | +6.67 [-1.67, +15.00] |
| 4,096 against example | +100 (all pairs) | +100 (all pairs) |

On the additional manuals the trained model solved 45 on the first call, 14 on the second and one on the third. The original model supplied no usable edit under the cap even after three calls. Resampling these 60 identical wins always returns the same difference. That cannot measure the risk on a different population. Some manuals required more than 4,096 generated tokens across calls. No adaptive service was timed.

## Other skills and diagnosis

Each problem gets one answer at each of three seeds with a limit of 4096 tokens. The interval uses whole problems. The [general checks](secondary/summary.json) cover specific math answers, science multiple choice and a narrow JSON request format. They do not exercise a live tool or broad instruction following.

| Task | Unique questions | Original | Trained | Change [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 200 | 582/600 | 566/600 | -2.67 [-5.00, -0.50] |
| ARC-Challenge | 100 | 288/300 | 287/300 | -0.33 [-2.33, +1.67] |
| Structured JSON | 60 | 180/180 | 180/180 | +0.00 [+0.00, +0.00] |
| GSM8K follow-up | 1119 | 3253/3357 | 3212/3357 | -1.22 [-1.85, -0.60] |
| IFEval strict | 541 | 1465/1623 | 1344/1623 | -7.46 [-9.67, -5.36] |
| Fault named correctly | 72 | 168/216 | 48/216 | -55.56 [-64.81, -45.83] |

We saw a decline on the first 200 GSM8K questions and then tested [all 1,119 remaining questions](secondary/math-followup.json) without changing the checkpoint. On those new questions the original and trained models got 3,253 and 3,212 right in 3,357 attempts. The paired change was -1.22 [-1.85, -0.60] percentage points. For context the two parts together give 3,835 and 3,778 correct out of 3,957. The first comparison stands on its own.

A [separate instruction check](secondary/instructions.json) used Google's strict checker on all 541 IFEval prompts. It measures compliance with verifiable constraints. It does not grade factual accuracy. Across three samples, the change in fully compliant answers was -7.46 [-9.67, -5.36] percentage points. The original and trained models satisfied 2,324 and 2,194 of 2,502 individual constraints.

[Diagnosis after an alert](../DIAGNOSIS.md) uses separate recordings excluded from training. After a reset, the original model's decision led to 175/216 successful walks. It recovered 40 previously failed walks and lost 39 previously successful ones. The trained model completed 157/216, recovering 6 and losing 23. The hand-written rule named 70 of 72 faults or healthy cases and walked in 71 of 72 after reset. See [all model decisions](diagnosis/models.jsonl).

The [continuous monitor](../MONITOR.md) runs without a language model. We also tested it on the saved edits. Each of 180 edits gets three five-second conditions with the same starting state, one with a new motor error, one with a speed error and one healthy. Each column counts outcomes out of 540. Rows with missing programs remain failures.

| Controller | Walked without monitor | Walked with monitor | Falls prevented | Falls induced | Walks gained | Walks lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reference | 455 | 539 | 65 | 1 | 84 | 0 |
| base | 369 | 436 | 52 | 4 | 67 | 0 |
| trained | 345 | 410 | 51 | 1 | 65 | 0 |

[The matched results](diagnosis/combined.json) include each fault type. The faster sensor study uses the stock robot separately. See [push controls](diagnosis/disturbance.json), [speed measurements around a command](diagnosis/response-on-update.json) and the [sensitivity check on reused recordings](diagnosis/response-noise-assumption.json). In the [confirmation logs](diagnosis/confirmation.jsonl), an absent intervention arm means no call and the same outcome as the untreated walk.

In a [separate comparison of reading times](diagnosis/spacing.json), both detectors used three speeds at each joint. Under a simultaneous push and reversal with speed noise of 0.05 radians per second, 16 of 120 robots fell at 2 ms spacing and 8 fell at 8 ms. See the [paired timing study](../MONITOR.md#how-far-apart-should-the-readings-be) for controls.

In the [60-start follow-up](diagnosis/joint.json), widening the spacing reduced falls from 242 to 160 in 1,440 paired cases with a simultaneous push and reversal. The two hip roll motors accounted for 88 fewer falls. The other ten motors had six more. Both 50 Hz methods had fewer falls overall on this set of simulated reversals. The [per-motor table](../MONITOR.md#which-motor-benefited) reports all conditions.

## How we selected the recipe

To reproduce the selected training set from a clean checkout, use a new directory at `/tmp/rewire` and run the commands below in the [isolated environment](../TRANSFER.md#recreate-the-training-data). The input file's digest must match the [selection record](development/selection.json). The manifest training command reads this file. Use a fresh output name when rerunning on Modal.

```sh
python3 agentmimic_tasks/surgery/logic_first.py /tmp/rewire
sha256sum /tmp/rewire/train.jsonl
python3 agentmimic_tasks/surgery/verify_transfer.py /tmp/rewire --rows 630
```

The 32 development manuals include five direct and 27 linked layouts. The full setting uses low reasoning effort and 32,000 tokens. The brief probe changes both effort and the limit to none and 8192. We selected the trained candidate with most passes in the full setting, breaking ties by fewer mean completion tokens. The selected fit used 237 optimizer steps and 2918 training seconds.

| Recipe | Brief | Full | Full invalid | Full mean tokens |
| --- | ---: | ---: | ---: | ---: |
| Original | 0/32 | 21/32 | 6 | 21,891.4 |
| Short sampled answers | 0/32 | 1/32 | 31 | 7,226.0 |
| 150 templates | 0/32 | 0/32 | 32 | 14,043.0 |
| 630 tables, one epoch | 13/32 | 14/32 | 9 | 1,837.1 |
| 630 tables, three epochs | 20/32 | 24/32 | 5 | 1,826.9 |
| Function first (selected) | 25/32 | 26/32 | 5 | 1,901.8 |
| Function with layer names | 0/32 | 0/32 | 32 | 1,867.1 |

One layer name explains most of the final variant's failures. All 32 answers wrote `actor.0.weight` for the input. That layer reads 64 hidden values. The 47 sensor values enter through `lstm.weight_ih_l0`. Replacing only that assignment in a copy of each program raised the pass count from 0 to 31 of 32. [Diagnostic changes](development/repairs.json) never enter the model scores.

[Development answers](development/attempts.jsonl) record measurements and hashes. [Training steps](development/training-steps.jsonl) retain scalar logs. See the [selection](development/selection.json), [merge audit](development/merge.json), [main overlap check](development/overlap.json) and [short-budget overlap check](development/budget-overlap.json). Earlier comparisons used different teaching methods and training durations. They are development evidence. [Prior controller and leg pilots](pilots/summary.json) used different tasks or splits, including separate pilots that did train on full controllers. We initialized this study from the original Inkling release.

## Platforms used

[Modal application report](modal.json), retrieved 2026-12-13T08:39:12+00:00. The 55 named project applications used $232.18 before credits, including $216.32 for H200 time. Application totals include pilots and debugging. Groups overlap. Metering can lag, and the workspace bill changes with credits and other usage.

We used H200 memory for training and vLLM inference, with cached weights on Modal volumes for isolated evaluation. Modal CPUs merged the weights, checked generated programs and repeated a walking check under Linux. The simulations and recordings in the article ran locally.

| Application group | All resources, USD | H200, USD |
| --- | ---: | ---: |
| additional evaluations | 18.26439290 | 15.76302277 |
| all project apps | 232.18185432 | 216.31500304 |
| balanced comparison | 3.67786957 | 3.17355646 |
| balanced repeat | 3.60989148 | 3.11453187 |
| formats on name lookup fit | 1.15728827 | 0.99893020 |
| general tests on name lookup fit | 1.68848617 | 1.45683892 |
| name lookup fit | 4.41317827 | 4.32808133 |
| earlier work | 171.87791231 | 163.87757911 |
| joint labels | 0.89190412 | 0.77017370 |
| layout screen | 0.63390079 | 0.54760050 |
| first paired evaluation | 3.64544927 | 3.14599191 |
| first selected fit | 4.30257526 | 4.21974626 |
| formats on first fit | 1.18255358 | 1.02066218 |
| all six training runs | 19.76738885 | 19.36079191 |
| first study replay | 3.62858407 | 3.13077660 |

## Verify the measurements

Run the following on a CPU with NumPy available from the root of this checkout.

```sh
python3 agentmimic_tasks/surgery/compare_runs.py competition/results
python3 agentmimic_tasks/surgery/retry.py competition/results
```

This recounts the outcomes from [primary](primary.jsonl), [replay](replay.jsonl), [notes](notes.jsonl), [example](example.jsonl), [budget](budget.jsonl) and [walking](walking/trials.jsonl) rows. Compare with [the saved recount](comparisons.json). The files retain prompt and final-answer digests, scores, sampling seeds, lengths and failures. They omit model text, session files and raw exception messages. Reproducing generation requires the H200 command and [isolation procedure](../TRANSFER.md#reproduce-the-comparison). The scorer runs Python written by the model. Only validated numerical arrays entered the local simulator.

## Sources

A related [AI-authored calibration study](https://aixiv.science/abs/aixiv.261105.000003) uses paired sensor readings and motor probes to compute an edit. We found it during a later literature check. Our experiment asks how a model reads a written specification when the row order changes.

- We used [Halo 1.3.1](https://github.com/whitecircle/halo/tree/f46dfdbb0bd1217101ed308fd449485d0602d01e) for training, [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) for the model and tokenizer, and the Halo vLLM 0.34.0rc1.dev1133 image for sampling.
- [AgentMimic](https://arxiv.org/abs/2612.12289) motivated the transfer experiments. [EDIT](https://arxiv.org/abs/2612.14417) already studies online edits and faults including reversed commands. We make no priority or performance claim over either paper.
- The walking tests use [Unitree's G1 policy, configuration and scene](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b), [MuJoCo 3.3.7](https://github.com/google-deepmind/mujoco/releases/tag/3.3.7) and [NumPy 2.4.6](https://numpy.org/). The leg pilot used [Google DeepMind's MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26) for the G1 and H1 geometry. The original notices accompany the [policy](../../agentmimic_tasks/controller/LICENSE.txt) and [geometry](../../agentmimic_tasks/retarget/robots/LICENSE.txt).
- [De Luca and Mattone](https://www.diag.uniroma1.it/~labrob/pub/papers/IROS05_FDI.pdf) describe actuator diagnosis from prediction errors. [Page](https://doi.org/10.1093/biomet/41.1-2.100) describes cumulative sums for detecting change. The fault monitor combines these ideas with a learned response to each joint target.
- The retention checks use the first 200 test problems in [GSM8K main](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) and the first 100 test questions in [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453). See the [response revisions](secondary/sources.json). The third check uses 60 synthetic structured-output prompts.
- The subsequent math check covers indices 200 through 1318 of that same GSM8K split. [Zhou et al.](https://arxiv.org/abs/2311.07911) provided [IFEval and its strict checker](https://github.com/google-research/google-research/tree/4f8b1d34ffe4f6440b4ed5a14af16b22699e8546/instruction_following_eval). We used the named source files with NLTK, Punkt, immutabledict, absl-py and langdetect.
- The interactive article uses [Newsreader](https://github.com/productiontype/Newsreader) under the SIL Open Font License. Claude Code (Opus 5.5) and Codex (GPT-6) assisted the project. Early feasibility discussions used Claude.ai, whose exact model version is unknown. Gemini 4 Neon in Google Antigravity reviewed the evaluation after the runs and flagged the IMU rounding issue. The training data for this checkpoint came from a deterministic generator.
