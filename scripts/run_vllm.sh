#!/usr/bin/env bash
# Activate the separate vLLM CPU environment before running this script.
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false VLLM_TARGET_DEVICE=cpu
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
# The official CPU wheel installs Intel OpenMP inside its environment.
IOMP=$("${CPU_PYTHON:-python}" -c 'import sys; from pathlib import Path; print(Path(sys.prefix)/"lib/libiomp5.so")')
if [[ -f "$IOMP" ]]; then
  export LD_PRELOAD="$IOMP${LD_PRELOAD:+:$LD_PRELOAD}"
fi
CMD=("${VLLM_EXECUTABLE:-vllm}" serve "${MODEL_PATH:-outputs/merged}"
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" --served-model-name mvp
  --dtype bfloat16 --seed 3407 --max-model-len 1536 --max-num-seqs 4
  --kv-cache-memory-bytes 536870912 --enforce-eager --enable-chunked-prefill
  --language-model-only --mm-processor-cache-gb 0 --generation-config vllm)
if [[ "${BATCHED_TOKENS:-default}" != default ]]; then
  CMD+=(--max-num-batched-tokens "$BATCHED_TOKENS")
fi
if [[ "${PREFIX_CACHE:-0}" == 1 ]]; then
  CMD+=(--enable-prefix-caching)
else
  CMD+=(--no-enable-prefix-caching)
fi
exec "${CMD[@]}" "$@"
