# Can a robot still walk when the rows in its manual move?

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal
- Team lead: @nthpaul
- Branch of the public fork that holds the final code: `work` (planned, private draft)

## What changed and why

We trained Inkling on small synthetic controllers. When we reversed the labeled angle rows in the manual, all 134 runnable edits from the first fit led to a fall in simulation. We trained again from the public release, this time shuffling calibration rows, varying the motor descriptions and teaching the program to match joints by name. A comparison on 32 development manuals shown three ways selected the [second fit](BY_NAME.md).

## Result

We compared **unmodified Inkling with the new fit** on 60 fresh manuals, 15 per layout. Passing edits went from 114/180 to 160/180, a gain of 46 (paired 95% interval +14.4 to +36.7 percentage points). Successful ten-second walks went from 139/180 to 160/180. Mean generated tokens changed from 22,225 to 2,021. We counted all missing and incorrect answers.

Both models used the same H200, manuals and seeds 0, 1 and 2, low effort, temperature 1, 32,000 generated tokens, 40,960 context and up to 64 concurrent requests. [Joint-command score](TRANSFER.md#measurement) must exceed 0.999. We resampled whole manuals. [Measured outcomes](results/balanced/README.md) include the earlier experiment separately.

## How to reproduce

Follow the [offline setup](BY_NAME.md#reproduce-the-balanced-comparison). The paired command took 37.5 minutes on one H200 with both checkpoints cached. Run in isolation because the evaluator executes model-written Python.

```bash
bash -eo pipefail -c 'export HF_HUB_DISABLE_IMPLICIT_TOKEN=1; z=$(python3 -c "from huggingface_hub import hf_hub_download; import sys; print(hf_hub_download(sys.argv[1],sys.argv[2],repo_type=sys.argv[3],revision=sys.argv[4],token=False))" nthpaul/inkling-2-mini-rewire-by-name evaluation.zip dataset 8103d59bdd2ec2965b9a289fb6cd4029ef4aef1d); echo "b7e8a942550d56c5eeb747afd4a3da51e6c84f9705a78fd02382025fdbcbd0ed  $z" | sha256sum -c -; d=$(mktemp -d); python3 -m zipfile -e "$z" "$d"; python3 "$d/agentmimic_tasks/surgery/transfer_eval.py" nthpaul/Inkling-2-Mini-Rewire-By-Name --model-revision 9c17d6b1ac8cf037c45d0d1256fd193e6542c6bb --baseline thinkingmachines/Inkling-2-Mini --item-seed 32106 --variant mixed --prompts-sha256 638f249229a1346aac4c3cdef32ba19a0a7d0e8cb9f11283db653b7de3b9086d'
```

## What it builds on

[AgentMimic](https://arxiv.org/abs/2612.12289) inspired the policy edit. [EDIT](https://arxiv.org/abs/2612.14417) motivated a separate fault experiment. We used [Halo](https://github.com/whitecircle/halo), [Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [Unitree's G1](https://github.com/unitreerobotics/unitree_rl_gym), MuJoCo, NumPy, vLLM and Modal. [Sources and credits](results/README.md#sources) include the early geometry, numerical monitor, evaluation datasets and article font. See [the manifest](submission.yaml) for pins and agents.

## Limits

One simulated body, familiar controller and shared task structure. A hand-written reader solves the supported formats. [Other comparisons](results/balanced/other-comparisons.json) include tests run in separate jobs. Check the [general skills](results/balanced/README.md) before reuse. Strict instruction passes changed from 1465 to 1351 out of 1,623. The model's [alert diagnoses](DIAGNOSIS.md) fell from 168/216 to 90/216. The separate [numerical detector](PORTS.md) can cause falls.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @nthpaul, 2026-12-08
