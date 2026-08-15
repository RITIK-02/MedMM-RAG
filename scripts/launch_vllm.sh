#!/bin/bash
MODEL_PATH="google/gemma-3-4b-it"  # merged or adapter-applied model
PORT=8000

python -m vllm.entrypoints.openai.api_server \
  --model $MODEL_PATH \
  --port $PORT \
  --max-model-len 4096 \
  --tensor-parallel-size 4
