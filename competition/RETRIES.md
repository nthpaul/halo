# Can a failed edit be spotted before the robot moves?

A program can fail in two ways. It may never produce usable weights. Or it may load without a complaint and send the wrong command to a motor. The second error is harder to spot.

In the first test, 42 of 43 failures after training were visible before the robot moved. Only 11 of 61 original failures were visible that early. This suggested a practical question. If we can ask again only after a visible failure, how often do we get a good edit?

## What the installer knows

We replay the [logged requests](results/primary.jsonl) in the original order of seeds 0, 1 and 2 for each manual. The [selection function](../agentmimic_tasks/surgery/retry.py) takes just the status of each edit. A program must run within the original limits and return the required array names, dimensions and finite numbers. The [harness](../agentmimic_tasks/surgery/surgery_harness.py) records an error if it cannot do that. The [scorer](../agentmimic_tasks/surgery/surgery_hw.py) checks the names and shapes before comparing any commands. A valid array with a score of zero still has a null error.

1. Start with seed 0. Stop immediately if the edit is usable.
2. After a visible error only, try the next seed with the same prompt. The model gets no error message or feedback.
3. After three errors, return no edit. Count that manual as a failure. Include generated tokens from every attempt up to the stopping point.
4. Only then look at the scores. A valid but incorrect edit fails, even if a later answer would have passed.

We calculated these costs retrospectively from stored samples. We did not measure the latency of a service that asks again. Completion counts include reasoning and exclude the input prompt. An extra request still costs time and input tokens. Each model gets the same rule and up to three attempts. Actual request counts differ.

## What changed

| Original 60 manuals | First answer passed | Requests with retries | No usable edit | Usable but wrong | Passed with retries | Generated tokens with retries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original model | 43 | 61 | 0 | 16 | 44 | 1,301,505 |
| Trained model | 43 | 82 | 2 | 0 | 58 | 156,777 |
| Original model, repeat run | 41 | 65 | 0 | 14 | 46 | 1,461,509 |
| Trained model, repeat run | 48 | 74 | 1 | 1 | 58 | 140,160 |

The repeat uses the same 60 manuals on a clean Halo checkout. It tests variation across runs. We fixed the retry rule after seeing the first comparison and before starting the [additional 60 manuals](TRANSFER.md#what-if-the-model-has-only-4096-tokens). The latter give a separate test at a limit of 4,096 tokens per attempt. Both the cap and the manuals changed. Neither test replaces the primary comparison, which counts all 180 attempts, including every failed program.

The [measurements](results/README.md) include both prompt controls, a worked example for the original model, and uncertainty intervals. The paired intervals resample whole manuals. They address variation across manuals with these particular answers. They cannot establish what would happen after another training run.

## Walking from the same pose

The original walking test reused the answer seed to perturb the initial pose. With that convention, 53 original and 58 trained selections walked. The comparison can change both the program and the pose. To separate the two, we fixed the selected program and ran three fresh starting poses for each manual. Every model and prompt variant on that manual gets the same three starts.

For zero-based manual index `i` and start `k` from 0 to 2, the pose seed is `1842000 + 3*i + k` for the original set and `1843000 + 3*i + k` for the short-budget set. The [walking criteria](WALKING.md#what-a-walk-means) and stock controls stay the same. An edit that falls or comes up short gets no further attempt. Each condition represents 60 selections and 180 starts. Keep all three starts for a manual together in each of the 10,000 paired resamples.

On the first comparison, 156 of 180 starts reached the walking target with the original model's first answer, compared with 129 with the trained model's first answer. Allowing retries raised those counts to 159 and 174. The clean repeat went from 144 and 144 to the same 159 and 174. For all these edits, the three fresh starts agreed on success or failure. That leaves 60 paired manuals, with 53 and 58 successful after retries. The paired 95% intervals for the change after training were −1.67 to +18.33 percentage points and 0 to +16.67 points. Both include zero.

## Reproduce the analysis

From the repository root, use the same NumPy environment as the walking tests. The selection calculation reads only scores, error flags, metadata and walking outcomes. It never runs generated programs.

```sh
python3 agentmimic_tasks/surgery/retry.py competition/results
```

To recompute the physical comparisons from the published logs, copy the records to a new working directory. The script uses NumPy to read saved outcomes without running the simulator.

```bash
set -euo pipefail
out=$(mktemp -d)
for group in primary replay notes example budget; do
  mkdir "$out/$group"
  cp "competition/results/walking/retry/$group/records.jsonl" "$out/$group/"
done
python3 agentmimic_tasks/controller/retry_walking.py --out "$out" --recount
```

To simulate again, keep the complete results from the five [evaluation commands](TRANSFER.md#reproduce-the-comparison). Put the primary, clean repeat, rewording, worked example and 4,096-token directories at `$SOURCE/final`, `$SOURCE/replication`, `$SOURCE/notes`, `$SOURCE/example` and `$SOURCE/budget/result`. Copy `budget/result/items.jsonl` to `budget/items.jsonl` under that root. Use the [same scene](WALKING.md#reproduce-the-measurements) and set `G1_XML` to its path. The first command below the directory setup makes new compact records from that run. The checker rejects missing files or scores that differ from the selected edits.

```bash
set -euo pipefail
out=$(mktemp -d)
LOGS="$out/logs"
python3 agentmimic_tasks/controller/retry_walking.py --pack --source "$SOURCE" --out "$LOGS"
for group in primary replay notes example budget; do
  python3 agentmimic_tasks/controller/retry_walking.py --source "$SOURCE" --logs "$LOGS" \
    --comparison "$group" --scene "$G1_XML" --out "$out"
done
python3 agentmimic_tasks/controller/retry_walking.py --out "$out" --recount
```
