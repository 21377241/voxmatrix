#!/usr/bin/env bash
# Formal entry: rebuild dialogue queues + re-infer with per-benchmark history protocol.
#   MTalk:     mtalk_audio_rollout_text  (all-turn user audio + self-generated assistant text)
#   VocalBench: dialogue_history_text_prior (oracle text history + last-turn audio; strip last gold)
#   VoiceBench: voicebench_mt_2turn
# Env: OMNI25_DLG_HISTORY=oracle|user_only|none  OMNI25_MTALK_AUDIO_ROLLOUT=1|0
#   bash scripts/submit_s5_omni_dialogue_history_rerun.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "$ROOT/scripts/_edge_omni25.sh"
edge_require scripts/submit_dialogue_history_rerun.sh >/dev/null
echo "[vox-s5] dialogue history rerun" \
  "OMNI25_DLG_HISTORY=${OMNI25_DLG_HISTORY:-oracle}" \
  "OMNI25_MTALK_AUDIO_ROLLOUT=${OMNI25_MTALK_AUDIO_ROLLOUT:-1}"
exec bash "$EDGE_OMNI25_ROOT/scripts/submit_dialogue_history_rerun.sh" "$@"
