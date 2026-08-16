#!/bin/bash
# Serve the generator with vLLM on the local machine.
#
#   bash scripts/launch_vllm.sh                    # defaults
#   MODEL_PATH=outputs/gemma_med_lora_merged bash scripts/launch_vllm.sh
#
# On the cluster prefer: sbatch slurm/serve_vllm.sbatch
#
# vLLM is intentionally not in this project's .venv - its fastapi/pydantic pins
# collide with chromadb's. Point VLLM_PYTHON at an environment that has it.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-google/gemma-3-4b-it}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
MAX_LEN="${MAX_LEN:-8192}"
GPU_UTIL="${GPU_UTIL:-0.85}"
VLLM_PYTHON="${VLLM_PYTHON:-$HOME/infer/bin/python}"

# The old script hard-coded --tensor-parallel-size 4 on a two-GPU box, so it
# could never start. Derive it from what is actually visible instead.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  NUM_GPUS=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
else
  NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
fi
TP="${TP:-$NUM_GPUS}"
[ "$TP" -lt 1 ] && TP=1

# vLLM compiles kernels through torch inductor, which shells out to `ninja`.
# It is missing from the vLLM env here, so fall back to the copy in this
# project's venv (appended, so the interpreter on PATH is unchanged).
if ! command -v ninja >/dev/null 2>&1; then
  PROJECT_BIN="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.venv/bin"
  if [ -x "$PROJECT_BIN/ninja" ]; then
    export PATH="$PATH:$PROJECT_BIN"
    echo "using ninja from $PROJECT_BIN"
  else
    echo "warning: ninja not found - falling back to eager mode"
    EAGER=1
  fi
fi

EXTRA=()
[ "${EAGER:-0}" = "1" ] && EXTRA+=(--enforce-eager)

echo "model=$MODEL_PATH port=$PORT tensor_parallel=$TP max_len=$MAX_LEN eager=${EAGER:-0}"

exec "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" \
  --served-model-name "$MODEL_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --tensor-parallel-size "$TP" \
  --dtype bfloat16 \
  "${EXTRA[@]}"
