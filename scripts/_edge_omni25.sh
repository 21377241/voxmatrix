#!/usr/bin/env bash
# Shared helpers: resolve edge omni25 runner root used by s5 oneclick wrappers.
EDGE_OMNI25_ROOT="${EDGE_OMNI25_ROOT:-/mnt/afs/wangyl/edge_eval_pipeline/omni25_s5_full}"
export EDGE_OMNI25_ROOT
export VOXMATRIX_ROOT="${VOXMATRIX_ROOT:-/mnt/afs/wangyl/VoxMatrix-clean}"
export PYTHONPATH="${VOXMATRIX_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

edge_require() {
  local rel="${1:?}"
  local path="$EDGE_OMNI25_ROOT/$rel"
  if [[ ! -e "$path" ]]; then
    echo "[vox-s5] missing edge artifact: $path" >&2
    exit 2
  fi
  printf '%s\n' "$path"
}
