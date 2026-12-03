#!/usr/bin/env bash
# 将 VoxMatrix 一键评测编排丢到 CPU 任务挂机跑。
#   bash scripts/submit_oneclick_s5_omni_eval.sh
#   MODELS=7b bash scripts/submit_oneclick_s5_omni_eval.sh
set -euo pipefail
VOX="${VOXMATRIX_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
EDGE_OMNI="${EDGE_OMNI25_ROOT:-/mnt/afs/wangyl/edge_eval_pipeline/omni25_s5_full}"
JOB="${JOB_BIN:-/mnt/afs/wangyl/job}"
MODELS="${MODELS:-3b,7b}"
PHASES="${PHASES:-infer,judge,report}"
BACKEND="${OMNI25_BACKEND:-vllm}"
ATTN="${OMNI25_ATTN:-}"
if [[ -z "$ATTN" ]]; then
  if [[ "$BACKEND" == "vllm" ]]; then ATTN=vllm; else ATTN=sdpa; fi
fi
REBUILD_QUEUE="${REBUILD_QUEUE:-0}"
SHARD_SIZE="${SHARD_SIZE:-}"
SKIP_WAIT="${SKIP_WAIT:-0}"

chmod +x "$VOX/scripts/oneclick_s5_omni_eval.sh"
args=(
  -g 0 -c 4 -m 16
  -N "vox-oneclick-s5-omni"
  --elastic=false
  --project-root "$VOX"
  --output-root "$EDGE_OMNI/output"
  -e "VOXMATRIX_ROOT=$VOX"
  -e "EDGE_OMNI25_ROOT=$EDGE_OMNI"
  -e "MODELS=$MODELS"
  -e "PHASES=$PHASES"
  -e "OMNI25_BACKEND=$BACKEND"
  -e "OMNI25_ATTN=$ATTN"
  -e "OMNI25_DIALOGUE_JUDGE=0"
  -e "REBUILD_QUEUE=$REBUILD_QUEUE"
  -e "SKIP_WAIT=$SKIP_WAIT"
)
[[ -n "$SHARD_SIZE" ]] && args+=(-e "SHARD_SIZE=$SHARD_SIZE")
exec "$JOB" submit "$VOX/scripts/oneclick_s5_omni_eval.sh" "${args[@]}" "$@"
