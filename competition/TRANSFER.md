# What can a small controller teach a model about a larger one?

This page describes the first experiment with the table-trained checkpoint, Rewire. The [follow-up](BY_NAME.md) starts again from Inkling and tests whether changing the training examples addresses a specific failure.

A pair of motors controls the angle of a robot's foot. One motor now turns both the pitch and roll joints. The other motor also turns both, but with a different ratio. The controller expects two independent angles. Can a model read the new manual and write the change that makes the original controller work again?

We trained [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) to write a NumPy function called `edit(weights)`. It gets one user message with the two interfaces, the network shapes, the equations for a forward pass and the scoring rule. It gets no simulator calls, manual parser, execution feedback or retries. The program runs once. The edited controller walks without the language model.

[AgentMimic](https://arxiv.org/abs/2612.12289) uses several agents to adapt a tracking policy to other humanoids. [EDIT](https://arxiv.org/abs/2612.14417) studies online edits, including unannounced faults. We ask a narrower question about post-training. Does a model taught a conversion on smaller, synthetic networks apply it to a pretrained controller with both ankles coupled? The body stays the same. Only the interface changes. This does not compare performance against either paper.

## What the program has to get right

The new electronics measure motor positions in counts, speeds in revolutions per minute and gyro readings in degrees per second. The model must recover joint angles from the gear ratios and linkage, rotate the inertial signals, handle a shifted clock and place each number in the right column. Some manuals add foot contact or battery readings.

A known conversion gives an exact solution. Suppose `x_old = T x_new + c` and `a_new = A a_old`. Replace the first layer's weight with `W_in T` and its bias with `b_in + W_in c`. Replace the last layer's weight and bias with `A W_out` and `A b_out`. The hidden layers can stay as they are. The manuals share a physical standing pose, so a zero action remains zero.

The subtle part is the previous action. The controller reads it on the next tick. The input conversion must undo the output conversion there, or a correct first step can conceal a broken walk. In a [controlled test](WALKING.md#why-a-single-command-can-mislead), removing just that conversion turned 180 successful walks into 180 falls.

The [analytical converter](../agentmimic_tasks/surgery/surgery_hw.py) has access to the structured specification. An engineer with that information can already solve this family directly. The [training generator](../agentmimic_tasks/surgery/teach_edits.py) writes standalone worked programs that implement the same mathematics using arrays of constants from each manual. A model can learn this pattern and copy numbers into it without discovering the underlying physics.

There is also a simpler option when the two manual formats are fixed. A [hand-written reader](../agentmimic_tasks/surgery/manual_reader.py) takes the same text and weights as the model. It knows the G1 source conventions and both formats. It extracts the motor table, the joint offsets, the units and the sensor layout, then prints the manual again. It requires an exact match before applying the analytical conversion. It passed all 60 test manuals, all 60 versions with different wording and all 60 new short-budget manuals. That is 120 distinct interfaces. Use a parser for a fixed format like this. The test of Inkling is whether it can learn a reliable edit from smaller examples.

Recount this deterministic control on CPU with `python3 agentmimic_tasks/surgery/manual_reader.py --out /tmp/manual-scores.jsonl`. Use a new output path for each run.

## Which examples were held out?

| Split | Controllers | Manuals | Purpose |
| --- | --- | ---: | --- |
| Training | Random feed-forward and recurrent networks, 6 to 10 joints | 630 | Demonstrate a complete edit |
| Development | Unitree G1 policy, 12 joints | 32 | Compare training recipes and inspect mistakes |
| Test | Same G1 policy, new 12-joint interfaces | 60 | Measure the selected recipe |
| Short-budget test | Same G1 policy, another set of interfaces | 60 | Enforce a smaller generation limit |

The 150 smaller original examples come from generator seeds 1 through 4. Another 480 vary the number of joints and which leg has a complete ankle. No training example has two paired pitch and roll linkages. The controller's source conventions, joint vocabulary and instructions recur. Separate, earlier pilot models saw G1 examples. Each transfer run starts again from the original Inkling release.

We generated 400 problems with seed 32101 and took the first 32 G1 manuals for development. For the test we generated 800 problems with seed 32103 and kept the first 60 G1 manuals in order. Seventeen use independent motors. In the other 43, both ankles are coupled. We used the same G1 architecture in development, so this tests transfer to new specifications on a familiar controller.

The [overlap check](../agentmimic_tasks/surgery/split_audit.py) compares the actual wiring even if the motor labels and port order change. A match requires the same joint names, directions, gear and encoder resolution. It ignores the exact linkage coefficients, offsets and gains. Of 12 motor rows, the best match to any one training manual was two rows for 44 test cases and three for 16. This checks wiring similarity. Many sentences in the task descriptions are identical.

## Measurement

For each manual and each sampling seed (0, 1, 2), give both models the same request seed, `1,000,003 × seed + index`, counting the first manual as zero. Use temperature 1, low reasoning effort, 32,000 completion tokens including reasoning, 40,960 context and at most 64 concurrent requests. Run both checkpoints sequentially on one H200. Every attempt counts. Report the original run and the clean upstream replay separately.

1. Run four synthetic sequences of 30 states. Each controller receives its own previous output. For each joint take the largest absolute difference in requested physical angle over all 120 states, in radians.
2. Compute `exp(−difference / 0.01)` for each joint and average over joints. A pass requires a score strictly above 0.999. A missing, refused, timed-out or invalid program scores zero. A length-limited response remains in the denominator and the same scorer checks any complete code in it.
3. Compare pass rates across all 180 attempts per model. For uncertainty, average the paired differences over the three seeds for each manual. Draw 10,000 sets of 60 whole manuals with replacement using NumPy seed 0. Use the 2.5th and 97.5th percentiles of the mean difference. These intervals describe variation across manuals, conditional on the fitted model and observed samples.
4. Feed the resulting numerical arrays to the [walking test](WALKING.md). Failed programs remain failures. The [fault monitor](MONITOR.md) is a separate algorithm that runs during the walk.

### Controls fixed before the comparison

- Change the manual's layout into per-port prose and reverse the order of the named home angles. Keep the same hardware and sample both models.
- Give the original model a full worked six-joint example before each question. The example is the first coupled six-joint synthetic case of seed 1. This compares prompting with training.
- Apply each saved edit to the next manual of the same input width, wrapping around at the end. A missing edit still fails. This checks whether the program depends on the particular wiring.
- Report the 20 manuals with no additional channels separately. Their unmodified controllers need no truncation or padding.
- Count answers that stopped normally and passed by selected token lengths. These are retrospective counts from the 32,000-token run. A shorter generation limit could change the answers.

## When the same manual looks different

We changed the motor table into one sentence per motor, keeping port order, and printed the list of home and standing angles from last joint to first. All values and joint names stayed the same. The original model passed 112 of 180 attempts. The trained model passed **zero**. It failed to return usable weights on 138 attempts. The [manual reader](../agentmimic_tasks/surgery/manual_reader.py) handled all 60 rewrites.

The remaining 42 trained edits loaded, so we checked what they did. The controller has a fixed order for its joints. Each home angle is labeled with a joint name. In all 630 training examples the printed order happened to match the controller's order. A program can therefore succeed by copying the angles in sequence without using their names to put them in the right places.

After seeing the failures, we calculated exactly what the weights would look like if the program used the reversed order for the source joints. We kept the motor ports fixed, reversed the joint rows separately in the position, velocity and previous-command blocks, and reversed the joint columns of the output conversion. The [numerical comparison](../agentmimic_tasks/surgery/joint_order.py) uses absolute and relative tolerances of 1e-10 for every element.

All 42 input biases matched that prediction, across 31 distinct manuals. So did 36 output layers and 17 entire controllers. In the ordinary table condition all 138 usable trained edits matched the correct input bias and output layer. These weights show exactly where a positional shortcut appears. They cannot explain the 138 missing edits. This comparison changed the motor descriptions and the row order together.

To inspect new runs, use the compact logs from the [retry reproduction](RETRIES.md) and the original answer directories. The [saved measurements](results/joint-order/summary.json) include counts for both models. The [per-attempt records](results/joint-order/records.jsonl) retain missing results and hashes of usable weight files.

```bash
python3 agentmimic_tasks/surgery/joint_order.py --primary "$SOURCE/final" \
  --notes "$SOURCE/notes" --logs "$LOGS" --out "$out/joint-order"
```

### What broke when only the rows moved?

We tested the first checkpoint again on 60 new manuals from draw 32105. We varied the motor descriptions and the order of the named angle rows independently. For each manual we kept every value, motor port and joint name fixed across all four versions. We fixed the comparisons before this run, after seeing the earlier failure. Each version got three attempts per manual with a 4,096-token cap. We ran only the trained checkpoint in this experiment. The cap and the cases differ from the preceding test.

| Motor description | Angle rows | Usable edits | Command passes |
| --- | --- | ---: | ---: |
| Table | Controller order | 143/180 | 140/180 |
| Table | Reversed | 134/180 | 0/180 |
| Sentences | Controller order | 41/180 | 19/180 |
| Sentences | Reversed | 44/180 | 0/180 |

On tables, reversing the named rows cost 77.8 percentage points of command accuracy (95% paired interval from 71.1 to 83.9 points lost). Holding the order fixed and switching the table to sentences cost 56.7 points in the fraction of usable edits (46.1 to 66.7 lost). We sampled whole manuals with replacement 10,000 times, keeping their 12 answers together.

The two changes caused different failures. With reversed rows, most table answers still returned arrays of the correct shapes. Of those 134 edits, 133 matched the predicted reversed input bias, 133 matched the predicted output layer and **129 matched every weight** of the controller predicted by taking the list order as the controller order. This last check compares the two numerical implementations at the tolerance stated above. The fixed port order is the same in both. On the ordinary table, 140 of the 143 usable edits matched the complete correct transformation. The weights establish what the programs computed. They cannot establish how the language model arrived at that choice.

We then ran the saved weights in the [ten-second walking test](WALKING.md). We used the same starting pose for each version of a manual at a given sampling seed. The 60 manuals share three starting perturbations. The original and analytical controllers walked in all 180 controls each. The unchanged software with new wiring fell on every start.

| Motor description | Angle rows | Walked | Fell | Stayed up but short | No launch |
| --- | --- | ---: | ---: | ---: | ---: |
| Table | Controller order | 140 | 1 | 2 | 37 |
| Table | Reversed | 0 | 134 | 0 | 46 |
| Sentences | Controller order | 19 | 22 | 0 | 139 |
| Sentences | Reversed | 0 | 44 | 0 | 136 |

Every usable reversed-table edit led to a fall. The median time to fall was 0.82 seconds. The other 46 never ran. We chose the first manual and seed with a complete match to the correct and reversed predictions for the film before viewing motion. This pair is `surgery-hw-s32105-00006`, seed 0. It traveled 4.524 m with the ordinary table and fell after 0.82 seconds with the reversed table. This is a simulation of one policy. On this set every command pass also walked, an agreement that does not hold on all the other tests.

See the [attempts](results/format/trials.jsonl), [paired effects](results/format/summary.json), [weight checks](results/format/order.json), [matched records](results/format/arrays.jsonl) and [simulated starts](results/format/walking/records.jsonl). To recount from scores alone, run the first command below. For a fresh comparison use the offline setup in the next section and an empty working directory.

```bash
kit=agentmimic_tasks/surgery
python3 "$kit/format_eval.py" --recount competition/results/format/trials.jsonl
out=$(mktemp -d)
python3 "$kit/format_eval.py" nthpaul/Inkling-2-Mini-Rewire \
  --model-revision "$REWIRE_SHA" --out "$out/formats"
python3 "$kit/layout_effects.py" order "$out/formats" --index "$out/formats/arrays.jsonl"
```

Keep the numerical files for the walking step. In the [MuJoCo environment](WALKING.md), set `out` to the same directory. The runner checks file digests, shapes, scores and matches to both numerical predictions before simulating an edit.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 agentmimic_tasks/controller/layout_walks.py --source "$out/formats" --logs "$out/formats" \
  --scene "$UNITREE_RL_GYM/resources/robots/g1_description/scene.xml" --out "$out/format-walks"
```

## Reproduce the comparison

Use a disposable H200 environment with the Halo image `public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133-1.3.1`. The [saved run record](results/primary.json) contains the original paired command under `execution.run_command`. It downloads a pinned evaluation archive so it runs on the original Halo checkout too. The first experiment used the source at `c5e994766e743c4ee7b57c1c38c554818737b991`. The later evaluation package adds the balanced task. To verify the archive from the first study, rebuild it from its own revision.

```bash
old=$(mktemp -d)
git archive c5e994766e743c4ee7b57c1c38c554818737b991 | tar -xf - -C "$old"
python3 "$old/agentmimic_tasks/surgery/bundle.py" "$old/evaluation.zip"
echo "3ddc4264e586886c61515864258400100cd3e69df5e34e32c004a38d8886621e  $old/evaluation.zip" | sha256sum -c -
```

The scorer executes untrusted model-written Python. Prefetch the two model revisions, tokenizer files and evaluator, mount the cache read-only and run with `HF_HUB_OFFLINE=1`, no credentials and networking disabled. Static checks and subprocess limits alone cannot isolate Python. Use a dedicated, empty output volume and keep port 8000 free. The paired evaluator prints its output path. Set `DATA` to that directory for the remaining checks.

After publication, the following download step only needs public access. Use the same `HF_HOME` cache for the offline job. The revisions pin the files used in the original run, including the evaluation archive. Later changes to the model and dataset cards leave these revisions available.

```bash
export REWIRE_SHA=c7e084b875ed163b98ead3110ed39b45c7e2b98f
python3 - <<'PY'
import os
from huggingface_hub import hf_hub_download, snapshot_download

snapshot_download("thinkingmachines/Inkling-2-Mini", revision="5703cc202c340ac1bfcaa761345d5fd4cfc1d21c", token=False)
snapshot_download("nthpaul/Inkling-2-Mini-Rewire", revision=os.environ["REWIRE_SHA"], token=False)
hf_hub_download("nthpaul/inkling-2-mini-rewire", "evaluation.zip", repo_type="dataset",
                revision="7c1949a3f3eb6ff4d1cf12c608b4ed0059584dec", token=False)
PY
```

In the offline job, keep `REWIRE_SHA` set to the revision above. This equivalent invocation from the checked-out source uses the same items, sampler and scorer. To generate a fresh draw, supply a new `--item-seed` and omit the digest.

```bash
python3 agentmimic_tasks/surgery/transfer_eval.py nthpaul/Inkling-2-Mini-Rewire \
  --model-revision "$REWIRE_SHA" --baseline thinkingmachines/Inkling-2-Mini \
  --prompts-sha256 8e73951a002ea1ab57343653eb5d60685716b895bf7de0c932f27a0979dff7a2
```

With `DATA` set to the result directory, the following commands reproduce the two prompt controls and the numerical mismatch test.

```bash
set -euo pipefail
kit=agentmimic_tasks/surgery
base=thinkingmachines/Inkling-2-Mini
model=nthpaul/Inkling-2-Mini-Rewire
python3 "$kit/transfer_eval.py" "$model" --model-revision "$REWIRE_SHA" --baseline "$base" \
  --variant notes --prompts-sha256 745d94c79e38c8c3fb31f013f674233fd071066bdd987e0a012765fdb761e25e
python3 "$kit/transfer_eval.py" "$base" --variant example \
  --prompts-sha256 81ec44ff82c0d8293e4d87288d787eacf95a3cc5ac5bdf599ab7b024f4e7d14a
python3 "$kit/mismatch.py" "$DATA"
```

## What if the model has only 4,096 tokens?

The [short-budget comparison](../agentmimic_tasks/surgery/budget_eval.py) generates new answers under an actual limit. It uses the first 60 G1 manuals from 800 generated with seed 32104. There are 24 independent and 36 coupled layouts. It compares the original model, the original model with a solved example, and the selected checkpoint. All three run on one GPU with the same sampling seeds, effort and grader as above. The prompts differ from the main comparison, so a difference between experiments cannot be attributed to the token limit alone.

In the same isolated environment, choose a new empty directory for `SHORT_RUN` and run the following command.

```bash
python3 agentmimic_tasks/surgery/budget_eval.py nthpaul/Inkling-2-Mini-Rewire \
  --model-revision "$REWIRE_SHA" --out "$SHORT_RUN"
```

## Which failures could an engineer catch before walking?

Of 180 attempts per model, the original returned 11 unusable programs and another 50 edits that loaded but failed the command test. The trained model returned 42 unusable programs and just one edit that loaded but failed. That distinction suggested an extra analysis after we saw the main result. An installer knows if the program returned the right set of arrays. It has no answer key for the joint commands.

The [retry analysis](RETRIES.md) keeps the first usable answer, even if a later one would have done better. It uses the existing samples and charges for every attempt it would need. All original one-answer scores stand.

## Recreate the training data

Use the Halo training image `public.ecr.aws/whitecircle/halo:hopper-1.3.1`. The three variants below use exactly the same ordered user messages. The first writes tables inside the answer before the calculation. The second places the calculation in a function above the tables. The third also identifies the input layer and output network from the training manual, so the program can omit a branch for a different controller. All three compute the last layer number from the supplied weights. Each answer must contain the entire solution. Run the program checks in a disposable environment too.

```bash
set -euo pipefail
kit=agentmimic_tasks/surgery
out=$(mktemp -d)
python3 "$kit/teach_edits.py" "$out/tables" --extended
python3 "$kit/logic_first.py" "$out/function"
python3 "$kit/logic_first.py" "$out/named" --specialize
cmp "$out/tables/provenance.jsonl" "$out/function/provenance.jsonl"
cmp "$out/tables/provenance.jsonl" "$out/named/provenance.jsonl"
sha256sum "$out"/{tables,function,named}/train.jsonl
python3 "$kit/verify_transfer.py" "$out/tables" --rows 630
python3 "$kit/verify_transfer.py" "$out/function" --rows 630
python3 "$kit/verify_transfer.py" "$out/named" --rows 630
python3 "$kit/split_audit.py" --extended
```

The [training recipe](../agentmimic_tasks/configs/mini-transfer-sft.yaml) uses rank 32 attention adapters with alpha 64, no dropout and a cosine schedule with a peak learning rate of 0.0001. Halo packs the examples into 8,192-token sequences, accumulates four packs per step and trains for three passes with seed 0. The model trains with unpacked experts in bfloat16. The streaming merge updates only the attention tensors and preserves the release's packed experts for inference.

The original runs resolved `main` to `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`. To guard against a future change to that branch, prepend the following line to a copy of the recipe before retraining. The [Modal launcher](../agentmimic_tasks/modal_train.py) fills in the data and output paths, calls Halo's SFT script and then merges the final checkpoint. Use a new run name every time. Training incurs compute charges.

```yaml
model_revision: 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c
```

We chose the second variant on the 32 development manuals before the first test run. It passed
26 of 32. The tables-first variant passed 24. With the layer names supplied in each training
answer, all 32 programs finished but failed at a matrix multiplication with dimensions 47 and
64. These numbers describe one sample per manual at low effort.

To recreate the selected training file for `finetune.command`, run the following commands from
the repository root in a fresh environment where `/tmp/rewire` does not exist. The checksum
covers the order and exact bytes of all 630 messages and answers.

```bash
set -euo pipefail
python3 agentmimic_tasks/surgery/logic_first.py /tmp/rewire
echo '9285286b47af0162983fb6e5383d0f8883ffe82f82d11fbe893cc6d77f989aad  /tmp/rewire/train.jsonl' | sha256sum -c -
python3 agentmimic_tasks/surgery/verify_transfer.py /tmp/rewire --rows 630
```

## What else changed after training?

The initial math check showed a loss. On the first 200 [GSM8K test questions](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866), the original model got 193, 194 and 195 right. The trained model got 188, 185 and 193. Across the three samples, 15 questions got worse, three improved and 182 tied. The average change was −2.67 percentage points, with a 95% interval from −5.00 to −0.50. No answer hit the length limit.

We checked all 1,119 remaining problems after seeing that loss. The change persisted, from 3,253 to 3,212 correct out of 3,357 attempts (−1.22 points, 95% paired interval −1.85 to −0.60). Across the full test, correct answers fell from 3,835 to 3,778 of 3,957 (−1.44 points). The first 200 problems were used to decide to expand this check. The [remaining problems](results/secondary/math-followup.json) provide the separate confirmation.

On the first 100 [ARC-Challenge test questions](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453), the total went from 288 to 287 out of 300. Both models returned the correct operation and arguments on all 180 samples of 60 structured requests. That check compares parsed JSON. It never calls a tool, and it cannot establish general tool proficiency. The [diagnosis test](DIAGNOSIS.md#did-learning-the-wiring-also-teach-diagnosis) shows a larger loss on a different robotics problem.

Prepare the inputs with internet access after producing the [alert prompts](DIAGNOSIS.md#reproduce-the-simulation). The hashes check the public datasets, prompt templates and row order. Use new directories. The separate math follow-up covers test indices 200 through 1318 in order. We chose it after seeing the first 200 scores and kept the model fixed.

```bash
set -euo pipefail
python3 agentmimic_tasks/general/retention.py checks
cp alerts/test/prompts.jsonl checks/diagnosis.jsonl
python3 agentmimic_tasks/general/retention.py more --remaining-math
sha256sum -c - <<'HASHES'
7927cffd1ead5c2a0a6d9b49c8901b9e71847bb86488ff660afb757e8f5a329e  checks/diagnosis.jsonl
e5681ffe70b3dbafaaac8061808a61cf48ec9b81348e9f78fdc1583f4f773500  checks/math.jsonl
dcfb9ee780883b86e0c0219b4e7f2170b094dfbc3ff04cbbb1aba0cb2fb1262d  checks/science.jsonl
66bcefadc986571b322ec54f333cbf6d98f45738d35c0200809c55d201416f42  checks/tools.jsonl
69700247c8689b8f265595dc27116e644ec9e1318c733dc1597e3a5659cfefc5  more/math.jsonl
HASHES
```

With those files mounted in the same offline environment as the main comparison, run each pair on one H200. The sampler sets low effort, temperature one, a 4,096-token limit and 64 concurrent requests. Each batch uses seeds 0, 1 and 2. The request seed is `1000003 * seed + position` with positions starting at zero within each batch. The grader counts incomplete answers as wrong. It resamples whole questions 10,000 times, keeping all three matched predictions together. Each report gives the 2.5th and 97.5th percentiles of the changes.

```bash
set -euo pipefail
kit=agentmimic_tasks/surgery
models=(nthpaul/Inkling-2-Mini-Rewire --model-revision "$REWIRE_SHA" --baseline thinkingmachines/Inkling-2-Mini)
python3 "$kit/secondary.py" "${models[@]}" --inputs checks --out initial
python3 "$kit/secondary.py" "${models[@]}" --inputs more --remaining-math --out followup
```

Pass `initial/diagnosis` as the answers directory when [scoring the resets](DIAGNOSIS.md#score-model-answers). The recordings stay in the simulation environment.

### Following instructions outside the warehouse example

The warehouse probe has just four operations. We added [IFEval](https://arxiv.org/abs/2311.07911) after seeing the first set of results. The [Google Research test](https://github.com/google-research/google-research/tree/4f8b1d34ffe4f6440b4ed5a14af16b22699e8546/instruction_following_eval) has 541 prompts containing 834 checkable instructions of 25 types. We used every prompt in order. A strict pass requires meeting every constraint on that prompt. The checker can verify features such as formatting and length. It cannot establish that the content is true.

The first trained checkpoint passed every constraint on 1,344 of 1,623 replies, down from 1,465 for the original model. The difference was −7.46 points (95% paired interval −9.67 to −5.36). One truncated trained reply passed. Requiring a normal stop as well gives 1,343. This [loss on instruction following](results/secondary/instructions.json) matters for any use outside the narrow edit task.

Only this supplementary check needs the external reference grader. Prepare the following files outside the repository with network access. Set `REF` to a fresh directory. The first script verifies the digest of both the original file and the complete set of prompts. The [Punkt data](https://github.com/nltk/nltk_data/tree/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/tokenizers) provide sentence boundaries for the English checks.

```bash
set -euo pipefail
rev=4f8b1d34ffe4f6440b4ed5a14af16b22699e8546
google="https://raw.githubusercontent.com/google-research/google-research/$rev/instruction_following_eval"
dest="$REF/instruction_following_eval"
mkdir -p "$dest/data" "$REF/tokenizers"
for file in evaluation_lib.py instructions.py instructions_util.py instructions_registry.py data/input_data.jsonl; do
  curl --fail --silent --show-error "$google/$file" --output "$dest/$file"
done
punkt=550b6625bcef1f2abff2ff770a5a0d272c9c6b2a
curl --fail --silent --show-error "https://raw.githubusercontent.com/nltk/nltk_data/$punkt/packages/tokenizers/punkt_tab.zip" --output "$REF/punkt.zip"
(cd "$REF" && echo 'e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106  punkt.zip' | sha256sum -c -)
unzip -q "$REF/punkt.zip" 'punkt_tab/english/*' -d "$REF/tokenizers"
python3 agentmimic_tasks/surgery/instruction_check.py "$dest/data/input_data.jsonl" "$REF/inputs"
```

Mount the inputs in the same offline inference environment as the other checks. As before, use the trained revision `REWIRE_SHA` from the main comparison. Each model sees only the prompt. Use a fresh output directory.

```bash
python3 agentmimic_tasks/surgery/secondary.py nthpaul/Inkling-2-Mini-Rewire \
  --model-revision "$REWIRE_SHA" --baseline thinkingmachines/Inkling-2-Mini \
  --inputs "$REF/inputs" --instructions --out "$ANSWERS"
```

For grading, use a separate CPU environment with Python 3.12, NumPy 2.4.6, NLTK 3.9.2, langdetect 1.0.9, immutabledict 4.2.2 and absl-py 2.3.1. The script sets the language detector and Python random seeds to zero. It hands the returned final text to the strict checker as-is and also counts passes that stopped normally. The unit for the paired interval is a whole prompt across all three seeds.

```bash
export NLTK_DATA="$REF" PYTHONPATH="$REF"
python3 agentmimic_tasks/surgery/instruction_check.py \
  "$REF/instruction_following_eval/data/input_data.jsonl" "$GRADES" --grade "$ANSWERS"
```
