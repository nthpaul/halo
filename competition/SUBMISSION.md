# Can a robot still walk when the rows in its manual move?

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal
- Team lead: @nthpaul
- Branch of the public fork that holds the final code: [`work`](https://github.com/nthpaul/halo/tree/work) · [Interactive study](https://huggingface.co/spaces/nthpaul/rewire) · [X post](https://x.com/nthpaul/status/2132327787914747939)

## What changed and why

Reversing labeled rows took our first table-trained fine-tune from 140 simulated walks to zero out of 180. We retrained public Inkling with shuffled examples and lookup by joint name. [Rewire by Name (V6)](BY_NAME.md) walked 155/180 on the reversed tables. Both had 4,096 tokens.

## Result

Against unmodified Inkling on 60 fresh manuals, V6 raised strict passes from 114/180 to 160/180 (+25.56 percentage points, paired 95% interval +14.4 to +36.7). Ten-second walks rose from 139/180 to 160/180. **V6 used 90.9% fewer output tokens** per answer on average (22,225 to 2,021). The separate repeat gave 118 to 160 passes and 140 to 161 walks on the same manuals.

Both models shared one H200, 15 manuals per layout, seeds 0–2, low effort, temperature 1 and 32,000 tokens. The [mean joint score](TRANSFER.md#measurement) must exceed 0.999. Missing answers failed. We resampled whole manuals.

**Rounding accounts for 14 of 46 extra passes in the first run.** Printing six decimals changed the length of 39 of 60 unit IMU quaternions. The scorer and all 630 V6 teaching answers normalize them. Across both runs, all 29 original edits in (0.99, 0.999] walked within 0.068 mm of stock. [Counting scores above 0.99 after inspection](results/balanced/README.md#how-much-did-rounding-matter) gives 128 to 160 and 133 to 160. Each run gained 21 walks.

## How to reproduce

Training used `public.ecr.aws/whitecircle/halo:hopper-1.3.1`. For evaluation use Halo's Inkling-2 vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133-1.3.1`. [Isolate the model-written code](BY_NAME.md#reproduce-the-balanced-comparison). With weights and evaluator cached, the command took 37.5 minutes on one H200.

```bash
bash -eo pipefail -c 'export HF_HUB_DISABLE_IMPLICIT_TOKEN=1; z=$(python3 -c "from huggingface_hub import hf_hub_download; import sys; print(hf_hub_download(sys.argv[1],sys.argv[2],repo_type=sys.argv[3],revision=sys.argv[4],token=False))" nthpaul/inkling-2-mini-rewire-by-name evaluation.zip dataset 8103d59bdd2ec2965b9a289fb6cd4029ef4aef1d); echo "b7e8a942550d56c5eeb747afd4a3da51e6c84f9705a78fd02382025fdbcbd0ed  $z" | sha256sum -c -; d=$(mktemp -d); python3 -m zipfile -e "$z" "$d"; python3 "$d/agentmimic_tasks/surgery/transfer_eval.py" nthpaul/Inkling-2-Mini-Rewire-By-Name --model-revision 9c17d6b1ac8cf037c45d0d1256fd193e6542c6bb --baseline thinkingmachines/Inkling-2-Mini --item-seed 32106 --variant mixed --prompts-sha256 638f249229a1346aac4c3cdef32ba19a0a7d0e8cb9f11283db653b7de3b9086d'
```

## What it builds on

[AgentMimic](https://arxiv.org/abs/2612.12289) inspired the edit and [EDIT](https://arxiv.org/abs/2612.14417) the fault study. [Credits](results/README.md#sources) cover Halo, Inkling, Unitree G1, MuJoCo, Modal, vLLM, data and tools. Gemini 4 Neon reviewed the evaluation.

## Limits

One simulated body. A fixed reader solves these formats. [Strict instruction passes](results/balanced/README.md#other-skills) fell from 1,465 to 1,351 of 1,623. Whether shorter reasoning caused this remains untested. The separate [numerical detector](PORTS.md) can cause falls.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @nthpaul, 2026-12-08
