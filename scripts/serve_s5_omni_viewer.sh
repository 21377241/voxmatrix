#!/usr/bin/env bash
# 评测结果浏览页（总指标 / 口径·prompt / 低分抽样）。数据在 edge omni25 产出目录。
#   bash scripts/serve_s5_omni_viewer.sh
#
# 长期公网/节点挂机请用 score-tail 报告服务：
#   bash scripts/submit_s5_omni_report_serve.sh
#   cat $EDGE_OMNI25_ROOT/reports/PUBLIC_URL.txt
set -euo pipefail
VOX="${VOXMATRIX_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
EDGE_OMNI="${EDGE_OMNI25_ROOT:-/mnt/afs/wangyl/edge_eval_pipeline/omni25_s5_full}"
export VOXMATRIX_ROOT="$VOX"
exec bash "$EDGE_OMNI/scripts/serve_eval_viewer.sh" "$@"
