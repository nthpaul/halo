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

Robot controllers break when moved to a robot whose joints are ordered, signed, tilted or scaled differently, and
AgentMimic fixed this by having frontier agents write a joint map. We trained the small open Inkling-2-Mini with Halo
to write that map itself, as a numpy `retarget` function scored exactly by forward kinematics. The method is
rejection-sampling SFT: the model samples answers to generated training problems, the shortest high-scoring ones
become LoRA SFT data (Halo `sft.py`, LoRA on attention over the frozen experts, one H200), and the trained model
samples again. `merge_peft_adapters.py --streaming` merges the adapter, and Halo's Inkling 2 vLLM image serves it.
The new code lives in `agentmimic_tasks/`: problem generator, numpy scorer checked against MuJoCo, sandboxed answer
harness, eval CLI, held-out set selector and Modal launchers.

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

- The official and fresh evaluation problems share joint maps with training problems once link lengths and names
  are ignored; a held-out set chosen to share none is the prospective check.
- Training mostly reduces answers cut off by the token budget; a larger budget for the base model was not tested.
- The adapter is trained over bf16-dequantized experts and served over the release's quantized experts; the effect
  of that difference was not measured.
- The answer sandbox caps memory on Linux only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @nthpaul, 2026-12-08
