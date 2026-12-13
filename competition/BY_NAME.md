# What happens if the joint names matter?

Imagine looking up the left ankle in a wiring manual. In all 630 examples used to train our [first checkpoint](TRANSFER.md), the angles happened to be listed in the order the controller expected. Copying the list worked. At 4,096 tokens, reversing the angle rows took that first table-trained fine-tune from 140 successful walks to zero out of 180. [All 134 runnable edits led to a fall](results/format/walking/summary.json). We trained Rewire by Name (V6) from the original Inkling-2-Mini with shuffled examples. It [walked 155 times](results/balanced/format/walking/summary.json) on the reversed tables at the same allowance.

## What happened on fresh wiring?

We gave unmodified Inkling and the new fit the same 60 unfamiliar G1 manuals. We sampled three answers per manual independently and scored each one. No answer received feedback. Inkling writes a program that changes a walking controller once. The controller then runs the robot in MuJoCo without calling the language model.

| Outcome over 180 attempts | Unmodified Inkling | New fit |
| --- | ---: | ---: |
| Passed the strict command test | 114 | 160 |
| Ran but missed that standard | 48 | 2 |
| Could not run | 18 | 18 |
| Walked successfully for ten seconds | 139 | 160 |
| Fell | 21 | 2 |
| Stayed up but fell short of the distance target | 2 | 0 |
| Manuals passing the command test on all three attempts | 23 of 60 | 43 of 60 |
| Generated tokens per attempt, including reasoning | 22,225.38 | 2,021.44 |

We counted 46 additional strict command passes and 21 more successful walks. Mean completion length fell 90.9%. The paired 95% intervals for the two gains were 14.44 to 36.67 and 2.22 to 20.56 percentage points. We drew 60 manuals with replacement 10,000 times, keeping their three attempts and both models together. The intervals describe these two checkpoints and this generator. They do not include variation from retraining.

Both checkpoints used the same prompt for each attempt, low reasoning effort, temperature one and a 32,000-token limit. Each group contained 15 different manuals. Command passes increased from 29 to 39 on ordered tables, 31 to 37 on shuffled tables, 25 to 41 on notes and 29 to 43 on labeled fields, each out of 45. See the [attempts and intervals](results/balanced/README.md), [command score](TRANSFER.md#measurement) and [walking rule](WALKING.md#what-a-walk-means).

### How much of the gain comes from rounding?

The manual calls the inertial sensor orientation a unit quaternion. Its four numbers should have length one. Printing them to six decimal places leaves 39 of the 60 lengths slightly off, by at most 8.10 × 10⁻⁷. The scorer and all 630 V6 teaching programs normalize the numbers first. We score each joint by applying `exp(−gap / 0.01)` to its worst command gap in radians, then average across joints. A cutoff applies to that average.

In the first run, 14 original-model attempts scored above 0.99 and at most 0.999. Of these, 13 matched using the numbers as printed and one matched the inverse transpose of the resulting rotation matrix. In the repeat, all 15 in that range matched direct use. All 29 walked within 0.068 mm of the stock distance. The saved weights show no evidence of intent.

The primary cutoff stays strictly above 0.999. It gives 114 to 160 passes in the first run and 118 to 160 in the repeat. In a [post-hoc check](results/balanced/README.md#how-much-did-rounding-matter), using either >0.99 or >0.9 leaves **32 extra passes** in the first run (128 to 160, +17.78 points, paired 95% interval 7.22 to 27.78) and **27** in the repeat (133 to 160, +15.00 points, 6.67 to 23.89). Both compare 180 attempts per model on the same 60 manuals. Rounding accounts for 14 of the original 46 extra passes. The walking results stay 139 to 160 and 140 to 161.

### The two failures that passed installation

On manual `00135`, seed 1, setting all gear ratios to one reproduced the saved weights. On `00152`, seed 2, using 0.3 radians for every standing angle in the input offset reproduced them. Every number agreed within 2.85 × 10⁻¹⁴. These [numerical matches](results/balanced/order/two-errors.jsonl) cannot establish why the model made either mistake. The robot fell at 1.08 and 1.90 seconds respectively.

We also tried [retrying only programs that could not load](RETRIES.md). Taking seeds in order 0, 1, 2 gave 60 successful installations from 64 requests. Reversing that order led to 59 from 66. Each faulty program is accepted in some orders. Across [all six orders](results/balanced/retry/orders/summary.json), 58 manuals walked successfully from all three fresh starts every time. The primary score above uses no retries.

### What the improvement cost

On [other tasks](results/balanced/README.md#other-skills), strict instruction following dropped from 1,465 to 1,351 of 1,623 and math answers from 3,835 to 3,784 of 3,957. A new problem asking the language model to [diagnose a robot after an alert](DIAGNOSIS.md#did-learning-the-wiring-also-teach-diagnosis) dropped from 168 to 90 of 216. These comparisons reuse original answers on the same prompts and seeds from earlier jobs. Whether shorter reasoning caused these regressions remains untested. Use this checkpoint for the narrow rewiring task.

A separate mathematical [monitor](MONITOR.md) with access to joint measurements increased successful five-second walks from 401 to 479 across [540 disturbances and controls](results/balanced/diagnosis/combined.json) with these edits. It prevented 62 falls and caused one. We also asked whether [the controller files could substitute for those measurements](PORTS.md). Neither method asks the language model to choose the correction.

## Where this fits

[AgentMimic](https://arxiv.org/abs/2612.12289) already used controller edits and joint names to transfer between humanoids. An AI-authored [calibration study](https://aixiv.science/abs/aixiv.261105.000003) also put sensor and actuator corrections into policy weights, using paired readings and motor probes. Here the model gets one manual and one attempt, with no simulation feedback. We hold the body fixed, move the labeled rows and measure whether the edited recurrent controller keeps walking.

## An edit that looks up a joint

The source controller lists its own joint order. The electronics manual lists the same joints with their calibration angles. The new training examples keep the two lists separate. Suppose the controller expects hip before ankle, but the new datasheet prints ankle before hip. An abbreviated example shows the important part of the program.

```python
names = ["hip", "ankle"]
angles = {"ankle": (0.238, 0.0), "hip": (-0.309, -0.1)}
home, stance = zip(*(angles[joint] for joint in names))
```

This gives the hip its own home angle of −0.309 radians, even when the ankle prints first. The same list of names determines the relationship between motors and joint channels. Physical motor ports stay in port order. The full program folds a [change of coordinates](TRANSFER.md#what-the-program-has-to-get-right) into the input, output and previous-action parts of the controller. The language model then leaves the loop.

The [new teacher](../agentmimic_tasks/surgery/by_name.py) reuses the same 630 synthetic configurations. It changes the order of the angle rows in 487 examples. Motor descriptions now include 309 tables, 157 passages of prose and 164 sets of labeled fields. Every target program changed. It also reads the input width from the weights. This tests a combination of changes. It cannot identify which one mattered most.

Both training runs used Halo 1.3.1 supervised fine-tuning on the same public [Inkling-2-Mini revision](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c). Both used three epochs of rank-32 attention LoRA, alpha 64, seed 0, a peak learning rate of 0.0001 and 8,192-token packs. No G1 policy, twelve-joint configuration, two coupled ankles or evaluation answer went into either fit. All training programs were checked on their own cases. Earlier exploratory runs did include the full policy. Each new fit starts from the public release, with no earlier adapters.

## What was fixed in advance?

The first study motivated the change, including the decision to test motor notes. The results in that study stay on record. The new generator was locked before we examined the fourth test layout, which a separate coding agent had designed without seeing the new solution. We treated that as an internal check. Earlier work on this task, shared code and knowledge of the G1 conventions informed both sides.

1. **Choose using development only.** Compare the first selected fit (D, table) with the last epoch of the new fit (F, lookup). Use the first 32 G1 manuals of draw 32101, each as the familiar table, a table with shuffled angle rows, and motor notes with reversed angle rows. Each model gets one answer per presentation at a 4,096-token cap, 96 attempts total. Use sampling seed zero and request seeds 0 through 95 in that order. More command passes wins. A tie retains D. The field layout plays no role in this choice.
2. **Test on new wiring.** Use the first 60 G1 cases from 800 configurations at seed 32106. Cycle through table, shuffled angle rows, notes and field labels in draw order. This fixes the layout before any answers are seen and gives 15 cases in each group. The field version prints two labeled lines per motor and changes angle order. The 60 cases include 18 direct drives and 42 with both ankles coupled. Each case has just one presentation in this test. Scores across the four groups reflect different wiring as well as different layouts.
3. **Compare same-prompt attempts.** Use the [original protocol](TRANSFER.md#measurement) on both checkpoints with a 32,000-token allowance including reasoning. Serve the two models sequentially in one job on one H200. Sample once at each of seeds 0, 1 and 2 for each manual. Keep the first complete comparison even if another is better. No examples, execution feedback, retries or repairs to the generated code. A missing or invalid result fails. For the interval, resample the 60 manuals 10,000 times with replacement (NumPy seed 0). Keep all six matched responses for each manual together.
4. **Measure walking separately.** Give each usable edit a ten-second trial in MuJoCo. Use the same three starting perturbations as in the [first study](WALKING.md). Record a missing edit as a failed attempt with no launch. Compare the original controller, the unchanged controller with new wiring and the analytical edit as controls. Simulation never affects the choice of model.

The [input audit](results/balanced/development/checks.json) compares the 630 new training questions with 812 evaluation prompts, including alternate descriptions. There are no identical full prompts. The 630 training targets, 32 development cases and four draws of 60 evaluation problems have 902 different target specifications even after removing motor labels. In the last draw, no more than four of twelve coarsened motor records match any one training example. Many words, equations, joint names and the source controller are familiar. Only the wiring and presentation vary. The robot's body stays the same.

## How we chose between the models

With the first fit, 28 of the 32 programs on shuffled tables loaded, but none passed the command test. The second fit passed 31 on those same tables. We used this [development comparison](results/balanced/development/screen.json) for selection.

| Development layout | First fit passed | New fit passed | First fit unusable | New fit unusable |
| --- | ---: | ---: | ---: | ---: |
| Table | 25/32 | 29/32 | 6/32 | 2/32 |
| Table with shuffled angles | 0/32 | 31/32 | 4/32 | 1/32 |
| Notes with reversed angles | 0/32 | 28/32 | 27/32 | 4/32 |
| All three | 25/96 | 88/96 | 37/96 | 7/96 |

We chose the new fit. All 192 [development attempts](results/balanced/development/screen.jsonl) count, including 44 unusable edits. We [rescored the saved weights](results/balanced/development/screen-arrays.jsonl) for the other 148. The two fits ran consecutively on one H200. The independent test below compares the chosen model with the original public Inkling.

## The same wiring with four descriptions

The [first row-order experiment](TRANSFER.md#what-broke-when-only-the-rows-moved) let us change one thing at a time. We ran the new fit on those exact prompts. The two checkpoints ran in separate H200 jobs. Each used the same 60 manuals, three request seeds per manual, low effort and a limit of 4,096 generated tokens. Every cell below includes all 180 attempts. A failed installation counts as a failure.

| Motor descriptions | Angle order | First fit passed | New fit passed | New fit failed to load |
| --- | --- | ---: | ---: | ---: |
| Table | Controller | 140 | 160 | 20 |
| Table | Reversed | 0 | 155 | 23 |
| Sentences | Controller | 19 | 161 | 13 |
| Sentences | Reversed | 0 | 155 | 19 |

Our planned contrast asks how much less accuracy the second fit lost when we reversed the angle rows in the table. The first lost 77.78 percentage points and the new fit lost 2.78. The [difference](results/balanced/format/interaction.json) was **75.00 points** (95% interval 65.00 to 84.44). We resampled 60 manuals, carrying all presentations, models and seeds together, using the same bootstrap as above. For sentences, the first fit already failed most cases in the controller order. The change in reversal penalty was 7.22 points (−1.11 to 16.67).

There is a second way to check what happened. On reversed tables the first fit returned all the weights predicted by following the wrong order in 129 of 134 usable edits. With the new fit, [155 of 157](results/balanced/format/order.json) matched the controller order throughout, two matched neither and zero matched the reversed order. We can observe which numbers it wrote. We cannot infer its internal reasoning from those numbers.

### Did the robot walk?

We replayed [all 720 attempts](results/balanced/format/walking/records.jsonl) for the second fit with the same starting perturbations and controls as in the [first comparison](results/format/walking/summary.json). All 631 command passes walked. Two additional edits walked despite failing the command test. The denominator remains 720, including 75 that never launched.

| Motor descriptions | Angle order | Walked | Fell | No launch |
| --- | --- | ---: | ---: | ---: |
| Table | Controller | 160 | 0 | 20 |
| Table | Reversed | 155 | 2 | 23 |
| Sentences | Controller | 161 | 6 | 13 |
| Sentences | Reversed | 157 | 4 | 19 |

Before testing the second fit, we fixed the demonstration to the [first film's manual and seed](TRANSFER.md#what-broke-when-only-the-rows-moved). We gave both models the reversed table. The first edit led to a fall at 0.82 seconds. The second made the simulated G1 walk 4.524 metres in 10 seconds. Its weight file was identical to the one the first fit produced with the rows in controller order.

### Did we get the same controller file?

After seeing the film case, we checked every manual and sampling seed. For 146 of 180 pairs, the second fit passed both table orders with different answer text but byte-for-byte identical controller files. In **125 of 180** it produced the same passing file under all four presentations. The first fit did this zero times. The count includes failures to load in the denominator. The file check is stricter than a command score and is exploratory.

Compare the [first set of file hashes](results/format/arrays.jsonl) with the [second](results/balanced/format/arrays.jsonl) using the following CPU check. It prints counts for the tables, the sentences, and finally all four presentations together.

```bash
python3 - <<'PY'
from pathlib import Path
import json

for folder in ("format", "balanced/format"):
    root = Path("competition/results") / folder
    def read(name):
        rows = map(json.loads, (root / name).read_text().splitlines())
        return {(r["item_id"], r["seed"], r["arm"]): r for r in rows}
    scores, edits = read("trials.jsonl"), read("arrays.jsonl")
    cases = {(i, s) for i, s, a in scores}
    assert len(cases) == 180 and len(scores) == 720
    arms = ("table", "table_reversed", "sentences", "sentences_reversed")
    for group in (arms[:2], arms[2:], arms):
        same = 0
        for i, s in cases:
            keys = [(i, s, a) for a in group]
            assert len({scores[k]["request_seed"] for k in keys}) == 1
            if all(scores[k]["score"] > 0.999 for k in keys):
                same += len({edits[k]["npz_sha256"] for k in keys}) == 1
        print(folder, group, same)
PY
```

### Do the familiar names make it easier?

On a different draw of 60 manuals we used shuffled angle rows throughout. We swapped the words for left and right everywhere, including the source controller, so a consistent lookup would give the same answer. We also replaced joint names by short codes. With three samples per manual and the same 4,096-token limit, command passes were 156 with familiar names, 145 after swapping sides and 151 with codes, each out of 180. The [paired intervals](results/balanced/labels/summary.json) for both changes include zero. This does not establish that names are irrelevant. The codes also change prompt length.

## A converter for known formats

The [original reader](../agentmimic_tasks/surgery/manual_reader.py) takes the same text and weights as the model. It knows the fixed table and notes grammars and requires an exact round trip. It passed 30 of 60 on the balanced draw and refused the other 30. The [extended reader](../agentmimic_tasks/surgery/layout_reader.py), written after inspecting the layouts, sorts the rows by printed name and translates the field labels. It passed all 60. Across all four possible presentations of those same cases the counts were 120 and 240 of 240. These [controls](results/balanced/reader.json) are an engineering comparison. If the input format is fixed, a verified converter is preferable. The model experiment asks how far a strategy learned from smaller examples can go without writing a parser for each new layout.

## Regenerate the training examples

Follow the [isolation requirements](TRANSFER.md#reproduce-the-comparison) for executable checks. The commands below use the Halo 1.3.1 training image. The job launcher runs separately on a machine with access to Modal and the base weights. Change the output name for any new run. The weights and training data can be used independently of the launcher.

```bash
set -euo pipefail
kit=agentmimic_tasks/surgery
workdir=$(mktemp -d)
python3 "$kit/by_name.py" "$workdir/by-name"
python3 "$kit/verify_transfer.py" "$workdir/by-name" --by-name --rows 630
echo "7fed09d2432a30e8983086c714a0286a071a593f5e63b4d11f8359f2d03374b5  $workdir/by-name/train.jsonl" | sha256sum -c -
python3 "$kit/transfer.py" "$workdir/draw" --item-seed 32106 --variant mixed
python3 "$kit/layout_reader.py" --out "$workdir/readers"
python3 "$kit/bundle.py" "$workdir/evaluation.zip"
echo "b7e8a942550d56c5eeb747afd4a3da51e6c84f9705a78fd02382025fdbcbd0ed  $workdir/evaluation.zip" | sha256sum -c -
```

For a measure of similarity, run the audit on the same 630 training specifications. It ignores port numbers, motor IDs, the size of each coupling, offsets and gains. For each evaluation case, it counts the largest number of rows that match any one training configuration by joint names, signs, gear ratio and encoder resolution. The shared instructions, program structure and familiar joint names make this a test of new configurations within a known task.

```bash
python3 "$kit/split_audit.py" --extended --item-seed 32106
```

The [configuration](../agentmimic_tasks/configs/mini-transfer-sft.yaml) specifies the model and training parameters. The [Modal launcher](../agentmimic_tasks/modal_train.py) supplies the dataset and output directory, trains with Halo and merges the adapter. The original run used the name `transfer-calibration-v6`.

The measured recipe names the Hub repository. It resolved to [revision `5703cc20`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c). Check that revision for both training and merge. If the default revision changes, set `model_revision` in a copy of the training YAML and pass `--base_revision` to the streaming merge with the same full hash. The [training record](results/balanced/development/training.json) gives that hash and the 249 measured steps.

```bash
modal run agentmimic_tasks/modal_train.py \
  --config agentmimic_tasks/configs/mini-transfer-sft.yaml \
  --data "$workdir/by-name/train.jsonl" --name my-new-run
```

## Reproduce the balanced comparison

For a quick check, the commands below read the published numerical scores. They require NumPy and the competition source. They do not call a model. The first command repeats selection from all development attempts. The last command compares the cost of reversing rows across the two fits.

```bash
kit=agentmimic_tasks/surgery
logs=competition/results/balanced
python3 "$kit/layout_screen.py" --recount "$logs/development/screen.jsonl"
python3 "$kit/read_results.py" "$logs/primary.jsonl" --variant mixed --item-seed 32106
python3 "$kit/layout_effects.py" balanced "$logs/primary.jsonl"
python3 agentmimic_tasks/controller/retry_walking.py --verify-mixed --logs "$logs/primary.jsonl" --out "$logs/retry"
python3 "$kit/layout_effects.py" interaction competition/results/format/trials.jsonl "$logs/format/trials.jsonl"
```

### Run the models

Use the H200 inference image `public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133-1.3.1`. The evaluator executes untrusted Python. Download the files in a separate step. Give the inference job a read-only copy of that cache, a clean output directory, no credentials and no network access. Set `HF_HUB_OFFLINE=1`, use the same `HF_HOME` and leave localhost port 8000 free. Do not run the scorer on a personal machine.

The following public download step requires published artifacts. The revisions identify the files used in the measurements. The evaluation archive was built from source revision `22e87e586a97b94d020a3585637473a199017ccb`. It contains a copy of the scorer so a user with the upstream Halo checkout can run the command without installing the competition changes.

```bash
export LOOKUP_SHA=9c17d6b1ac8cf037c45d0d1256fd193e6542c6bb
python3 - <<'PREFETCH'
import os
from huggingface_hub import hf_hub_download, snapshot_download

snapshot_download("thinkingmachines/Inkling-2-Mini", revision="5703cc202c340ac1bfcaa761345d5fd4cfc1d21c", token=False)
snapshot_download("nthpaul/Inkling-2-Mini-Rewire-By-Name", revision=os.environ["LOOKUP_SHA"], token=False)
hf_hub_download("nthpaul/inkling-2-mini-rewire-by-name", "evaluation.zip", repo_type="dataset",
                revision="8103d59bdd2ec2965b9a289fb6cd4029ef4aef1d", token=False)
PREFETCH
```

The [startup record](results/balanced/development/startup.json) gives the exact paired command and the single-model command. The latter defaults to the new checkpoint. Run `export MODEL=thinkingmachines/Inkling-2-Mini` before that command for the original. Run `export MODEL=nthpaul/Inkling-2-Mini-Rewire-By-Name` before it for the new checkpoint. Both names select their pinned revisions. We checked both exported variables and inline assignments in each clean checkout.

For the paired comparison from the competition source, keep `LOOKUP_SHA` from the download step. The launcher invokes the checkpoints sequentially. The output directory holds the scores, complete answers and numerical edits. Keep the text private if it contains reasoning. To make a fresh test, change the item seed and omit the digest, as described below.

```bash
set -euo pipefail
kit=agentmimic_tasks/surgery
out=$(mktemp -d)
model=nthpaul/Inkling-2-Mini-Rewire-By-Name
models=("$model" --model-revision "$LOOKUP_SHA" --baseline thinkingmachines/Inkling-2-Mini)
export DATA="$out/paired"
python3 "$kit/transfer_eval.py" "${models[@]}" --variant mixed --item-seed 32106 \
  --prompts-sha256 638f249229a1346aac4c3cdef32ba19a0a7d0e8cb9f11283db653b7de3b9086d --out "$DATA"
```

### Check the weights and the resulting movement

Keep `DATA` set to the complete paired output above. First extract a log without any answer text. For each usable edit, compare every modified array against the analytical transformations for two possible orders, the controller's order and the printed order. The two orders agree in the familiar table.

```bash
check=$(mktemp -d)
python3 "$kit/read_results.py" "$check/primary.jsonl" --variant mixed --item-seed 32106 --from-run "$DATA"
python3 "$kit/joint_order.py" --mixed "$DATA" --logs "$check" --out "$check/order"
```

For simulation, follow the [walking instructions](WALKING.md) to set `UNITREE_RL_GYM`. These steps read numerical arrays with pickle disabled. In the first two commands, each manual gets one attempt at each of the same three starting perturbations. The [retry experiment](RETRIES.md) keeps the first program that loads, tries it at three new starts per manual and counts every request it took. The [fault experiment](MONITOR.md) separately introduces disturbances after launch. Neither changes the primary score.

```bash
ctrl=agentmimic_tasks/controller
scene="$UNITREE_RL_GYM/resources/robots/g1_description/scene.xml"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 "$ctrl/walking.py" --scene "$scene" --items "$DATA/items.jsonl" \
  --weights "$DATA/weights" --out "$check/trials.jsonl"
python3 "$ctrl/walking_stats.py" --items "$DATA/items.jsonl" \
  --trials "$check/trials.jsonl" --out "$check/summary.json"
python3 "$ctrl/retry_walking.py" --mixed --source "$DATA" --scene "$scene" \
  --logs "$check/primary.jsonl" --out "$check/retry"
python3 agentmimic_tasks/diagnosis/combined.py --scene "$scene" --trial "$DATA" --out "$check/monitor"
```

### Check sensitivity to row order

For a fresh run of the development comparison, cache the [first fit](TRANSFER.md#reproduce-the-comparison) too. Set `TABLE_PATH` and `LOOKUP_PATH` to the two absolute snapshot directories as mounted in the offline job. The first line uses the two sets of weights directly. Next run the four matched versions of the same 60 test problems and classify the numerical edits. Use new output directories for every run.

```bash
python3 "$kit/layout_screen.py" "$TABLE_PATH" "$LOOKUP_PATH" --out "$out/development"
python3 "$kit/format_eval.py" "$model" --model-revision "$LOOKUP_SHA" --out "$out/formats"
python3 "$kit/layout_effects.py" order "$out/formats" --index "$out/formats/arrays.jsonl"
```

Run the first checkpoint as in the [first experiment](TRANSFER.md#what-broke-when-only-the-rows-moved). For a new comparison of changes in accuracy, substitute the two new `trials.jsonl` paths in the `interaction` command above. For each model, use its own directory as both `--source` and `--logs` for `layout_walks.py` in the MuJoCo environment. Keep the output directories separate.

### Check consistent changes of joint names

This separate test uses draw 32107 with shuffled angles. Change every instance of a joint label together, including its entry in the controller table. The left/right swap tests dependence on familiar labels. The arbitrary codes also change spelling and token counts. Neither changes position, numbers or the correct weight arrays. The [reader](../agentmimic_tasks/surgery/joint_labels.py) uses the controller table to restore the usual names. Check its answer on all three versions of every manual before sampling.

```bash
PYTHONPATH="$kit" python3 - <<'PY'
import numpy as np
import joint_labels as j
from surgery_hw import reference_edit

for case in j.locked_items():
    truth = reference_edit(case.weights(), case)
    plain = j.manual(case, "familiar")
    for arm in j.ARMS:
        manual = j.manual(case, arm)
        assert j.canonical(manual) == plain
        edit = j.reader(manual, case.weights())
        assert edit.keys() == truth.keys()
        assert all(np.array_equal(edit[k], truth[k]) for k in truth)
print("All 180 prompts give the same weights as their references.")
PY
```

Run the first command in the same isolated H200 environment as the format experiment. The recount uses only the compact log. The first contrast is swapped minus familiar, at three samples per manual with a 4,096-token cap. The code comparison is secondary. These cases played no part in choosing the checkpoint.

```bash
python3 "$kit/joint_labels.py" "$model" --model-revision "$LOOKUP_SHA" --out "$out/labels"
python3 "$kit/joint_labels.py" --recount "$out/labels/trials.jsonl"
```

### Repeat the other skill checks

Prepare `checks` and `more` as in the [general tests](TRANSFER.md#what-else-changed-after-training) and `REF` as in the [instruction test](TRANSFER.md#following-instructions-outside-the-warehouse-example). For a fresh comparison, run both models on each set of prompts. This also resamples the original checkpoint. The published supplementary comparison reuses its saved responses to those exact prompts and seeds, with new responses from the trained model on another H200. The main experiment sampled both in the same job.

```bash
python3 "$kit/secondary.py" "${models[@]}" --inputs checks --out "$out/initial"
python3 "$kit/secondary.py" "${models[@]}" --inputs more --remaining-math --out "$out/followup"
python3 "$kit/secondary.py" "${models[@]}" --inputs "$REF/inputs" --instructions --out "$out/instructions"
```

Use `$out/initial/diagnosis` for the [simulated corrections](DIAGNOSIS.md#score-model-answers) and `$out/instructions` as `ANSWERS` for the strict instruction checker. The [original batching code](../agentmimic_tasks/surgery/supplement.py) runs only the second checkpoint and verifies all 18 archived batches by digest before pairing them offline. New generations will usually have different digests.
