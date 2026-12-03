#!/usr/bin/env bash
# Formal entry: ST COMET-DA (wmt22-comet-da) GPU scoring → edge reports/comet/.
#   bash scripts/submit_s5_omni_comet.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "$ROOT/scripts/_edge_omni25.sh"
edge_require scripts/submit_comet_gpu.sh >/dev/null
echo "[vox-s5] COMET GPU job via edge"
exec bash "$EDGE_OMNI25_ROOT/scripts/submit_comet_gpu.sh" "$@"
