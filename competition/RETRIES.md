# Can a failed edit be spotted before the robot moves?

A program can fail in two ways. It may never produce usable weights. Or it may load without a complaint and send the wrong command to a motor. The second error is harder to spot.

In the first test, 42 of 43 failures after training were visible before the robot moved. Only 11 of 61 original failures were visible that early. This suggested a practical question. If we can ask again only after a visible failure, how often do we get a good edit?

## Which checkpoint?

The first study below uses the [ordered table fit](TRANSFER.md). On the [new balanced draw](BY_NAME.md) with the lookup fit we kept the original stopping rule. Ask in seed order 0, 1, 2. Stop at the first program that returns usable weights. The installer sees no score, manual answer or simulated outcome. For the lookup fit, 64 requests produced 60 correct installations. The original model took 68 requests and produced 42.

After seeing this result we tried all permutations of those same answers. We used a single order for the entire draw and both models. We tested every distinct controller file for each manual on that manual's three fresh starts. We reused the results when two orders selected the same file. The 720 decisions used 224 distinct manual and file pairs and 672 simulated launches. These six comparisons share evidence.

| Order | Original correct / 60 | Lookup correct / 60 | Original walks / 180 | Lookup walks / 180 |
| --- | ---: | ---: | ---: | ---: |
| 012 | 42 | 60 | 159 | 180 |
| 021 | 41 | 60 | 156 | 180 |
| 102 | 41 | 59 | 150 | 177 |
| 120 | 41 | 59 | 147 | 177 |
| 201 | 44 | 59 | 159 | 177 |
| 210 | 42 | 59 | 153 | 177 |

On the new fit, calling seed 1 first installed the [wrong gear ratios](BY_NAME.md#the-two-failures-that-passed-installation) on one manual. Starting with seed 2 installed a wrong standing angle offset on another. Each edit led to three falls. **58 of 60** manuals passed all three walks in every order, compared with 41 for the original model. See the [choices](results/balanced/retry/orders/records.jsonl), [simulations](results/balanced/retry/orders/simulations.jsonl) and [counts](results/balanced/retry/orders/summary.json).

The following check recomputes the table from the original flags, archive hashes and measured endpoints.

```bash
python3 - <<'PY'
from itertools import permutations
from pathlib import Path
import json

root = Path("competition/results/balanced")
def rows(name):
    return list(map(json.loads, (root / name).read_text().splitlines()))
def index(name):
    return {(r["arm"], r["item_id"], r["seed"]): r for r in rows(name)}

trials, files = index("primary.jsonl"), index("order/records.jsonl")
walks = rows("retry/orders/simulations.jsonl")
assert len(trials) == len(files) == 360 and len(walks) == 60
for order in permutations(range(3)):
    for arm in ("base", "trained"):
        passed = walked = requests = 0
        for case in walks:
            for seed in order:
                key = arm, case["item_id"], seed
                requests += 1
                if trials[key]["error"] is None:
                    edit = case["edits"][files[key]["npz_sha256"]]
                    passed += trials[key]["score"] > 0.999
                    walked += sum(r["status"] == "walked" for r in edit["runs"])
                    break
        print(order, arm, requests, passed, walked)
PY
```

## First study

The remaining sections concern the original table fit and its draws.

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

At the longer limit, adding one worked six-joint example to the original model's prompt closed much of the gap. With retries that model passed 54 of 60 in 81 requests, using 1,396,723 generated tokens. The trained model needed 82 requests for 58 passes, using 156,777 tokens.

### When the manual changed

We rewrote the motor table as sentences and reversed the list of named home angles. The original model passed 44 of 60 after 67 requests. The trained model passed none after 146 requests. It never produced usable arrays on 29 manuals. On the other 31 it produced arrays whose dimensions were right and whose commands were wrong. Those 31 edits fell on all 93 fresh starts. An installer that checks only dimensions and finite values cannot catch a consistent mistake in [joint order](TRANSFER.md#when-the-same-manual-looks-different).

### The 60 new manuals

The original model reached the 4,096-token cap without delivering a final answer on all 180 attempts. Adding the example gave the same result. Neither version supplied a controller for the simulator. The trained model passed 139 of 180 attempts. Its first usable answer passed on 45 manuals at seed 0, 14 more at seed 1 and the remaining manual at seed 2. Two other usable answers would have failed the command test. They arrived after we would have stopped.

| Method | First answer passed | Requests with retries | No usable edit | Usable but wrong | Passed with retries | Generated tokens with retries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original model | 0 | 180 | 60 | 0 | 0 | 737,280 |
| Original model and example | 0 | 180 | 60 | 0 | 0 | 737,280 |
| Trained model | 45 | 76 | 0 | 0 | 60 | 143,699 |

Two trained solutions required more than 4,096 generated tokens across calls. The maximum total for a single manual was 5,467. On that case, `surgery-hw-s32104-00019`, the first two answers tried to multiply arrays with incompatible dimensions of 47 and 64. They used 1,828 and 1,829 tokens. The third used 1,810 tokens and worked. Success on all 60 makes every bootstrap resample identical. A new set of manuals can still expose failures.

The [measurements](results/README.md) include both prompt controls, a worked example for the original model, and uncertainty intervals. The paired intervals resample whole manuals. They address variation across manuals with these particular answers. They cannot establish what would happen after another training run.

## Walking from the same pose

The original walking test reused the answer seed to perturb the initial pose. With that convention, 53 original and 58 trained selections walked. The comparison can change both the program and the pose. To separate the two, we fixed the selected program and ran three fresh starting poses for each manual. Every model and prompt variant on that manual gets the same three starts.

For zero-based manual index `i` and start `k` from 0 to 2, the pose seed is `1842000 + 3*i + k` for the original set and `1843000 + 3*i + k` for the short-budget set. The [walking criteria](WALKING.md#what-a-walk-means) and stock controls stay the same. An edit that falls or comes up short gets no further attempt. Each condition represents 60 selections and 180 starts. Keep all three starts for a manual together in each of the 10,000 paired resamples.

On the first comparison, 156 of 180 starts reached the walking target with the original model's first answer, compared with 129 with the trained model's first answer. Allowing retries raised those counts to 159 and 174. The clean repeat went from 144 and 144 to the same 159 and 174. For all these edits, the three fresh starts agreed on success or failure. That leaves 60 paired manuals, with 53 and 58 successful after retries. The paired 95% intervals for the change after training were −1.67 to +18.33 percentage points and 0 to +16.67 points. Both include zero.

On the 60 new manuals, the trained model's first answer produced 135 successful walks and 45 missing starts. With retries, the 60 accepted programs walked on all three starts each. Their 180 distances ranged from 4.51 to 4.67 m. Both original-model conditions had 180 missing starts each, with no program available to walk. The separate unmodified controller fell on all 180 starts.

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
