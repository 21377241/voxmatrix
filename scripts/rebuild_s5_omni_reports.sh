#!/usr/bin/env bash
# Formal entry: merge judge shards → integrate → score-tail HTML + viewer pack.
#   bash scripts/rebuild_s5_omni_reports.sh
#   TAGS=omni25-3b-vllm,omni25-7b-vllm bash scripts/rebuild_s5_omni_reports.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "$ROOT/scripts/_edge_omni25.sh"
PY="${OMNI25_TOOL_PY:-/mnt/afs/conda/envs/audioeval/bin/python}"
TAGS="${TAGS:-omni25-3b-vllm,omni25-7b-vllm}"
EDGE="$EDGE_OMNI25_ROOT"

echo "[vox-s5] rebuild reports tags=$TAGS"
IFS=',' read -r -a TAG_ARR <<< "$TAGS"
for tag in "${TAG_ARR[@]}"; do
  tag=$(echo "$tag" | tr -d ' ')
  if [[ -f "$EDGE/scripts/merge_dialogue_judge_shards.py" ]]; then
    "$PY" "$EDGE/scripts/merge_dialogue_judge_shards.py" --tag "$tag" || true
  fi
  "$PY" "$EDGE/scripts/merge_preds.py" --tag "$tag"
done
"$PY" "$EDGE/scripts/integrate_results.py" --tags "$TAGS" --out-dir "$EDGE/reports"
"$PY" "$EDGE/scripts/build_score_tail_report.py"
"$PY" "$EDGE/scripts/build_eval_viewer_pack.py" --tags "$TAGS" || true
echo "[vox-s5] summary → $EDGE/reports/omni25_s5_full_summary.md"
echo "[vox-s5] score-tail → $EDGE/reports/index.html"
echo "[vox-s5] public URL file → $EDGE/reports/PUBLIC_URL.txt (after submit_s5_omni_report_serve.sh)"
