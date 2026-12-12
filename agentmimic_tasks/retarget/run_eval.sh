#!/usr/bin/env bash
# Score a model on joint retargeting: serve it with vLLM (Halo's Inkling 2 vLLM image), run eval.py once per sampling
# seed, then check every seed wrote all 60 answers for this model and print the mean over every answer. Serving flags
# match the runs the submission reports (agentmimic_tasks/modal_vllm.py).
# Usage: bash agentmimic_tasks/retarget/run_eval.sh <model id or path> [seeds, default "0 1 2"] [out dir]
#   ITEM_SEED (default 1000, the official set; fresh seeds such as 1001 also work, training seeds are refused)
#   The out dir must be new or empty; by default a fresh one is made under /tmp and printed.
set -euo pipefail
MODEL="$1"
SEEDS="${2:-0 1 2}"
ITEM_SEED="${ITEM_SEED:-1000}"
PORT="${PORT:-8000}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Check the arguments before anything is written or a GPU is touched.
[[ "$ITEM_SEED" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "ITEM_SEED must be a nonnegative integer, got '$ITEM_SEED'" >&2; exit 2; }
IFS=$' \t\n' read -r -d '' -a SEED_LIST <<< "$SEEDS" || true
[ "${#SEED_LIST[@]}" -gt 0 ] || { echo "no sampling seeds given" >&2; exit 2; }
for SEED in "${SEED_LIST[@]}"; do
  [[ "$SEED" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "sampling seeds must be nonnegative integers without leading zeros, got '$SEED'" >&2; exit 2; }
done
[ "$(printf '%s\n' "${SEED_LIST[@]}" | sort -u | wc -l)" -eq "${#SEED_LIST[@]}" ] \
  || { echo "sampling seeds repeat: $SEEDS" >&2; exit 2; }
python3 -c "import sys; sys.path.insert(0, sys.argv[1]); from eval import TRAIN_SEEDS; \
sys.exit(f'item seed {sys.argv[2]} is a training seed' if int(sys.argv[2]) in TRAIN_SEEDS['retarget'] else 0)" \
  "$HERE" "$ITEM_SEED"
if [ $# -ge 3 ]; then
  OUT="$3"
  mkdir -p "$OUT"
  [ -z "$(ls -A "$OUT")" ] || { echo "out dir $OUT is not empty; give a new one" >&2; exit 2; }
else
  OUT="$(mktemp -d "${TMPDIR:-/tmp}/retarget-eval.XXXXXX")"
fi
echo "writing to $OUT"

VLLM_SERVER_DEV_MODE=0 vllm serve "$MODEL" --port "$PORT" \
  --gpu-memory-utilization 0.90 --moe-backend triton --quantization inkling2 \
  --max-model-len 40960 --reasoning-parser inkling --enable-prefix-caching > "$OUT/vllm.log" 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true' EXIT

# Wait up to 25 minutes for the server (first start downloads the model).
for _ in $(seq 1 300); do
  if curl -sf "http://localhost:$PORT/health" > /dev/null; then break; fi
  if ! kill -0 "$SERVER" 2>/dev/null; then tail -50 "$OUT/vllm.log"; exit 1; fi
  sleep 5
done
curl -sf "http://localhost:$PORT/health" > /dev/null || { tail -50 "$OUT/vllm.log"; exit 1; }

for SEED in "${SEED_LIST[@]}"; do
  python3 "$HERE/eval.py" --base_url "http://localhost:$PORT/v1" --model "$MODEL" --task retarget \
    --item_seed "$ITEM_SEED" --seed "$SEED" --effort low --max_tokens 12000 --out "$OUT/seed$SEED"
done

python3 - "$HERE" "$OUT" "$MODEL" "$ITEM_SEED" "${SEED_LIST[@]}" <<'EOF'
import json
import statistics
import sys
from pathlib import Path

here, out, model, item_seed, seeds = sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5:]
sys.path.insert(0, here)
from items import generate  # noqa: E402

item_ids = {item.item_id for item in generate(item_seed, 60)}
scores = []
for seed in seeds:
    summary_path, answers_path = out / f"seed{seed}" / "summary.json", out / f"seed{seed}" / "answers.jsonl"
    if not summary_path.exists() or not answers_path.exists():
        sys.exit(f"seed {seed}: missing {summary_path} or {answers_path}; the run failed")
    summary = json.loads(summary_path.read_text())
    rows = [json.loads(line) for line in answers_path.read_text().splitlines() if line.strip()]
    expected = (model, item_seed, int(seed), 60, 60)
    found = (summary["model"], summary["item_seed"], summary["seed"], summary["n_answers"], len(rows))
    if found != expected or sorted(row["item_id"] for row in rows) != sorted(item_ids):
        sys.exit(f"seed {seed}: expected (model, item seed, seed, answers, rows) {expected}, found {found}")
    seed_scores = [row["score"] for row in rows]
    scores += seed_scores
    print(f"seed {seed}: {statistics.fmean(seed_scores):.4f} ({summary['refused']} refused, "
          f"{summary['no_code_block']} without code)")
print(f"mean over {len(seeds)} seeds, {len(scores)} answers: {statistics.fmean(scores):.4f}")
print(f"answers and summaries: {out}")
EOF
