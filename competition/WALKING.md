# Walk the repaired G1 in MuJoCo

This is a separate, offline check of what the saved controller arrays do. We use Unitree's pretrained
G1 walking policy and the G1 scene from [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b).
[LICENSE.txt](../agentmimic_tasks/controller/LICENSE.txt) gives the source and terms.

## What a walk means

Each trial starts with the same small joint and velocity perturbations for all five runs. The three
sampling seeds also select three starting states. The command is 0.5 m/s straight ahead for 10 seconds.
MuJoCo steps at 500 Hz. At 50 Hz we sample the pelvis height and update the leg controller.
A drop below 0.50 m is a fall. We measure forward displacement at that first drop or at 10 seconds.
To pass, the robot has to stay up and cover at least 90% of the distance of the stock robot from the same start.

The physics and body stay fixed. The task changes the sensor and motor interfaces in the supplied
hardware specification. The additional foot-contact inputs are held at zero and battery at 48 V.
Each trial includes five runs.

| Run | Robot and controller |
| --- | --- |
| stock | Original robot with its original policy |
| rewired | Changed interface with the original policy, truncating or zero-padding its input to 47 values |
| reference | Changed interface with the exact algebraic weight edit computed from the specification |
| base | Changed interface with the original language model's edit |
| trained | Changed interface with the fine-tuned language model's edit |

A fall by the stock or analytic control, or a displacement difference above 0.000001 m between them,
stops the batch. Missing, malformed and unstable edits count as failures. A separate score compares joint
commands on synthetic trajectories. The summary cross-tabulates scores strictly above 0.999 against walking.

## Reproduce the measurements

Use Python with NumPy and MuJoCo. We tested NumPy 2.4.6 and MuJoCo 3.3.7. Rendering also uses Pillow,
a working OpenGL context and ffmpeg with libx264. The example loop uses jq. Point `UNITREE_RL_GYM`
at the pinned checkout above. The scene uses the meshes alongside it.

Set `DATA` to a directory with the frozen `items.jsonl` of G1 `HwItem.to_dict()` values in order and
`weights/{base,trained}/seed{0,1,2}/<item_id>.npz`. Keep all six directories. Missing files indicate
answers with no usable edit. Only the isolated answer checker executes model code. These scripts
read finite numeric arrays with pickle disabled.

Run from the repository root. Each run writes new files outside the repository.

```bash
set -euo pipefail
ctrl=agentmimic_tasks/controller
scene="$UNITREE_RL_GYM/resources/robots/g1_description/scene.xml"
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

python "$ctrl/walking.py" --scene "$scene" --items "$DATA/items.jsonl" \
  --weights "$DATA/weights" --out "$out/trials.jsonl"
python "$ctrl/walking_stats.py" --items "$DATA/items.jsonl" \
  --trials "$out/trials.jsonl" --out "$out/summary.json"
cat "$out/summary.json"

jq -r '.examples[] | [.item_id, .seed] | @tsv' "$out/summary.json" |
while read -r item seed; do
  python "$ctrl/film_walking.py" --scene "$scene" --items "$DATA/items.jsonl" \
    --weights "$DATA/weights" --item-id "$item" --seed "$seed" --out "$out/films"
done
echo "$out"
```

`trials.jsonl` has one row per case and seed. The summary reports the trained walk rate minus the
base walk rate. For its 95% interval, average the three paired differences for each case, resample
cases with replacement 10,000 times using NumPy seed 0 and take the 2.5th and 97.5th percentiles.

For each observed outcome pair, the film loop takes the first case with two simulatable edits in
manifest and seed order, preferring distinct cases. The panels show stock, rewired, base and trained.
The accompanying JSON gives each panel's [seconds, forward metres, pelvis height in metres] samples
at 50 Hz, starting at 0.02 s. The movie runs at 25 fps. It shows up to one second of the landing and
then holds that panel still. Motion after a fall does not enter the measured distance.
