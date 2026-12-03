#!/usr/bin/env bash
# Formal entry: sharded dialogue judge (VoxMatrix protocols via judge_dialogue_preds.py).
#   bash scripts/submit_s5_omni_dialogue_judge.sh
#   TAGS=omni25-3b-vllm,omni25-7b-vllm NUM_SHARDS=4 bash scripts/submit_s5_omni_dialogue_judge.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "$ROOT/scripts/_edge_omni25.sh"
edge_require scripts/submit_dialogue_judge.sh >/dev/null
echo "[vox-s5] dialogue judge via edge submit (judge impl=$VOXMATRIX_ROOT/scripts/judge_dialogue_preds.py)"
exec bash "$EDGE_OMNI25_ROOT/scripts/submit_dialogue_judge.sh" "$@"
