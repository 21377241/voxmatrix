#!/usr/bin/env bash
# One-click submit: ASR + multi_turn_dialogue + speech_translation (no long_form_asr).
# Default text track = s2 (normalized ref); ASR also applies s4 LLM KEEP filter.
# AISHELL-1 is excluded from the default slot pool (unnatural read speech).
#
# Examples:
#   scripts/submit_native_asr_mt_translation.sh
#   NATIVE_FULL_LIMIT=10 scripts/submit_native_asr_mt_translation.sh          # smoke
#   MODE=quality scripts/submit_native_asr_mt_translation.sh
#   EDGE_EVAL_S4_FILTER= scripts/submit_native_asr_mt_translation.sh          # s2 all rows
#   EDGE_EVAL_TEXT_TRACK=s0 scripts/submit_native_asr_mt_translation.sh       # official gold
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VOXMATRIX_ROOT="$ROOT"
JOB="${JOB_BIN:-/mnt/afs/users/wangyl/job}"
GPUS="${GPUS:-4}"
MODE="${MODE:-all}"
NAME="${RUN_NAME:-asr-mt-st-${MODE}}"
OUT_ROOT="$ROOT/outputs/native_full${MODEL_TAG:+_$MODEL_TAG}"
JOB_NAME="vox-asr-mt-st${MODEL_TAG:+-${MODEL_TAG//_/-}}"
cd "$ROOT"
chmod +x "$ROOT/scripts/run_native_asr_mt_translation.sh"

EXTRA=()
[[ -n "${NATIVE_SLOT_FILTER:-}" ]] && EXTRA+=(-e "NATIVE_SLOT_FILTER=$NATIVE_SLOT_FILTER")
[[ -n "${NATIVE_CAPABILITY_FILTER:-}" ]] && EXTRA+=(-e "NATIVE_CAPABILITY_FILTER=$NATIVE_CAPABILITY_FILTER")
[[ -n "${NATIVE_FULL_LIMIT:-}" ]] && EXTRA+=(-e "NATIVE_FULL_LIMIT=$NATIVE_FULL_LIMIT")
[[ -n "${NATIVE_CONCURRENCY:-}" ]] && EXTRA+=(-e "NATIVE_CONCURRENCY=$NATIVE_CONCURRENCY")
[[ -n "${NATIVE_REPLICAS:-}" ]] && EXTRA+=(-e "NATIVE_REPLICAS=$NATIVE_REPLICAS")
[[ -n "${NATIVE_TTS_REPLICAS:-}" ]] && EXTRA+=(-e "NATIVE_TTS_REPLICAS=$NATIVE_TTS_REPLICAS")
[[ -n "${NATIVE_MODEL:-}" ]] && EXTRA+=(-e "NATIVE_MODEL=$NATIVE_MODEL")
[[ -n "${NATIVE_SPEECH_MODEL:-}" ]] && EXTRA+=(-e "NATIVE_SPEECH_MODEL=$NATIVE_SPEECH_MODEL")
[[ -n "${MODE:-}" ]] && EXTRA+=(-e "MODE=$MODE")
[[ -n "${EDGE_EVAL_TEXT_TRACK:-}" ]] && EXTRA+=(-e "EDGE_EVAL_TEXT_TRACK=$EDGE_EVAL_TEXT_TRACK")
[[ -n "${EDGE_EVAL_AUDIO_TRACK:-}" ]] && EXTRA+=(-e "EDGE_EVAL_AUDIO_TRACK=$EDGE_EVAL_AUDIO_TRACK")
# Allow explicitly emptying the filter via EDGE_EVAL_S4_FILTER=
if [[ -v EDGE_EVAL_S4_FILTER ]]; then
  EXTRA+=(-e "EDGE_EVAL_S4_FILTER=$EDGE_EVAL_S4_FILTER")
fi

exec "$JOB" submit "$ROOT/scripts/run_native_asr_mt_translation.sh" \
  -g "$GPUS" \
  -N "$JOB_NAME" \
  --project-root "$ROOT" \
  --output-root "$OUT_ROOT" \
  -e "NATIVE_OUTPUT_DIR=$OUT_ROOT/${NAME}_$(date +%Y%m%d_%H%M%S)" \
  -e "NATIVE_RUNS_ROOT=$OUT_ROOT" \
  -e "QWEN3_OMNI_DISABLE_CUSTOM_ALL_REDUCE=true" \
  ${EXTRA[@]+"${EXTRA[@]}"} \
  "$@"
