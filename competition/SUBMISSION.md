# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

> **Pending single-job verification. Not ready to submit.** The manifest's result block still holds round 2,
> measured before the answer harness was hardened. One Modal job will run the reproduce command on base
> Inkling-2-Mini and then on the round-3 model (official set and held-out set, sampling seeds 0, 1, 2); its numbers
> replace the result block and the Result section below in one commit.

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): not an optimization track
- Best-use tracks: modal
- Team lead: @nthpaul
- Branch of the public fork that holds the final code: pending; the public fork is not created yet

## What changed and why

Two robot legs can need different joint angles to put their feet in the same orientation. We trained
Inkling-2-Mini to write a NumPy `retarget` function and scored the resulting thigh, shank and foot orientations
with forward kinematics. In each of three rounds we kept the shortest high-scoring answers and used Halo to
train a fresh attention LoRA adapter from the base model on all examples retained so far. On one H200, Halo
loads the frozen experts in bf16 for training. The streaming merge preserves the release's NVFP4 and MXFP8
experts for vLLM. Claude Code implemented the evaluation in `agentmimic_tasks/` and Codex reviewed the
selection of held-out problems and checked the paired scores.

## Result

Pending the single-job run described above. The result block in `submission.yaml` is stale until then.

## How to reproduce

```bash
bash agentmimic_tasks/retarget/run_eval.sh nthpaul/Inkling-2-Mini-Retarget
```

One H200. `HELD_OUT=1` in front of the same command scores the held-out set instead of the official one. Minutes:
pending the single-job run.

## What it builds on

- AgentMimic (arXiv 2612.12289, github.com/jasoon-chen/AgentMimic): the task idea, joint maps inserted into a
  controller's first layer.
- MuJoCo Menagerie `unitree_g1` and `unitree_h1` leg chains (`agentmimic_tasks/retarget/robots/LICENSE.txt`).

## Limits

- The earlier sets include joint maps similar to training examples. Excluding close matches changes the mix
  of problems in the prospective set. The score measures link orientations. We did not test walking with these maps.
- Training mostly reduces answers cut off by the token budget; a larger budget for the base model was not tested.
- The adapter is trained over bf16-dequantized experts and served over the release's quantized experts; the effect
  of that difference was not measured.
- The answer sandbox caps memory on Linux only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @nthpaul, 2026-12-08
