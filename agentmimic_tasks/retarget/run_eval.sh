#!/usr/bin/env bash
# Score a model on joint retargeting: serve it with vLLM (Halo's Inkling 2 vLLM image), then run eval.py once per seed.
# Usage: bash agentmimic_tasks/retarget/run_eval.sh <model id or path> [seeds, default "0 1 2"] [out dir, default /tmp/retarget-eval]
set -euo pipefail
MODEL="$1"
SEEDS="${2:-0 1 2}"
OUT="${3:-/tmp/retarget-eval}"
PORT="${PORT:-8000}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$OUT"

VLLM_SERVER_DEV_MODE=0 vllm serve "$MODEL" --port "$PORT" \
  --gpu-memory-utilization 0.90 --moe-backend triton --quantization inkling2 \
  --max-model-len 16384 --reasoning-parser inkling --enable-prefix-caching > "$OUT/vllm.log" 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true' EXIT

# Wait up to 25 minutes for the server (first start downloads the model).
for _ in $(seq 1 300); do
  if curl -sf "http://localhost:$PORT/health" > /dev/null; then break; fi
  if ! kill -0 "$SERVER" 2>/dev/null; then tail -50 "$OUT/vllm.log"; exit 1; fi
  sleep 5
done
curl -sf "http://localhost:$PORT/health" > /dev/null || { tail -50 "$OUT/vllm.log"; exit 1; }

for SEED in $SEEDS; do
  python3 "$HERE/eval.py" --base_url "http://localhost:$PORT/v1" --model "$MODEL" \
    --seed "$SEED" --effort low --out "$OUT/seed$SEED"
done
