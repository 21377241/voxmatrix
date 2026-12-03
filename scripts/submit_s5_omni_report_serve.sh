#!/usr/bin/env bash
# Formal entry: long-lived score-tail report server on a CPU cluster node (+ bore URL).
#   bash scripts/submit_s5_omni_report_serve.sh
# URL written to: $EDGE_OMNI25_ROOT/reports/PUBLIC_URL.txt
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "$ROOT/scripts/_edge_omni25.sh"
edge_require scripts/submit_report_serve.sh >/dev/null
echo "[vox-s5] report serve on CPU node"
exec bash "$EDGE_OMNI25_ROOT/scripts/submit_report_serve.sh" "$@"
