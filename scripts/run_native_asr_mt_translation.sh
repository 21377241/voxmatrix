#!/usr/bin/env bash
# GPU-node: one-click eval for ASR + multi_turn_dialogue + speech_translation.
# Defaults: s2 normalized text refs; ASR further filtered by s4 LLM KEEP.
# Does NOT include long_form_asr / windowed meeting slots.
#
# Env (optional):
#   NATIVE_FULL_LIMIT=10          smoke / timing probe (default: 0 = full index)
#   NATIVE_SLOT_FILTER=...        override slot ids (comma-separated)
#   MODE=quality                  higher-audio pool (no AISHELL-1; ASR needs s4 KEEP)
#   EDGE_EVAL_TEXT_TRACK=s0       revert to official gold (disables s4 filter)
#   EDGE_EVAL_S4_FILTER=          empty to use all s2 rows (no LLM KEEP filter)
#   NATIVE_CONCURRENCY=8
set -euo pipefail
ROOT="${VOXMATRIX_ROOT:-/mnt/afs/users/wangyl/VoxMatrix-clean}"
HERE="$ROOT/suites/native"
export VOXMATRIX_ROOT="$ROOT"
export NATIVE_RUNS_ROOT="${NATIVE_RUNS_ROOT:-$ROOT/outputs/native_full}"
# shellcheck disable=SC1091
source "$HERE/env.sh"
cd "$ROOT"

# AISHELL-1 excluded: studio read speech, weak edge naturalness (audio≈3.6).
DEFAULT_SLOTS="asr__magicdata_ramc,asr__wenetspeech,asr__sbcsae,asr__common_voice,asr__librispeech,asr__aishell_5,multi_turn_dialogue__audioagentbench_suite,multi_turn_dialogue__mtalk_bench,multi_turn_dialogue__vocalbench,multi_turn_dialogue__vocalbench_zh,multi_turn_dialogue__voicebench,speech_translation__covost2,speech_translation__covost2_en_zh,speech_translation__must_c,speech_translation__gigast,speech_translation__fleurs_en_zh,speech_translation__fleurs_zh_en,speech_translation__mmsu"
QUALITY_SLOTS="asr__magicdata_ramc,asr__wenetspeech,asr__sbcsae,asr__common_voice,asr__librispeech,multi_turn_dialogue__audioagentbench_suite,multi_turn_dialogue__mtalk_bench,multi_turn_dialogue__vocalbench,multi_turn_dialogue__vocalbench_zh,speech_translation__mmsu,speech_translation__covost2,speech_translation__covost2_en_zh,speech_translation__must_c,speech_translation__gigast,speech_translation__fleurs_en_zh,speech_translation__fleurs_zh_en"

export NATIVE_DATA=full
export QWEN3_OMNI_DISABLE_CUSTOM_ALL_REDUCE="${QWEN3_OMNI_DISABLE_CUSTOM_ALL_REDUCE:-true}"

# Processed refs (s2) + ASR LLM KEEP filter by default.
export EDGE_EVAL_TEXT_TRACK="${EDGE_EVAL_TEXT_TRACK:-s2}"
if [[ "${EDGE_EVAL_TEXT_TRACK}" == "s2" ]]; then
  export EDGE_EVAL_S4_FILTER="${EDGE_EVAL_S4_FILTER:-keep}"
else
  export EDGE_EVAL_S4_FILTER="${EDGE_EVAL_S4_FILTER:-}"
fi

MODE="${MODE:-all}"
if [[ -z "${NATIVE_SLOT_FILTER:-}" ]]; then
  if [[ "$MODE" == "quality" ]]; then
    export NATIVE_SLOT_FILTER="$QUALITY_SLOTS"
  else
    export NATIVE_SLOT_FILTER="$DEFAULT_SLOTS"
  fi
fi
unset NATIVE_CAPABILITY_FILTER || true

GPU_COUNT="$("$VOXMATRIX_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "no GPU"; print(torch.cuda.device_count())')"
export NATIVE_REPLICAS="${NATIVE_REPLICAS:-$GPU_COUNT}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((GPU_COUNT - 1)))}"
PY="${VOXMATRIX_PYTHON}"

echo "[asr-mt-st] caps=${NATIVE_CAPABILITY_FILTER:-} slots=${NATIVE_SLOT_FILTER:-} mode=$MODE"
echo "[asr-mt-st] text_track=$EDGE_EVAL_TEXT_TRACK s4_filter=${EDGE_EVAL_S4_FILTER:-} audio_track=${EDGE_EVAL_AUDIO_TRACK:-s0}"
echo "[asr-mt-st] gpus=$GPU_COUNT replicas=$NATIVE_REPLICAS concurrency=${NATIVE_CONCURRENCY:-1} full_limit=${NATIVE_FULL_LIMIT:-0}"
echo "[asr-mt-st] output=$NATIVE_OUTPUT_DIR"

"$PY" "$HERE/preflight.py"
SUITE_MAIN="$NATIVE_OUTPUT_DIR/suite.runtime.yaml"
SUITE_TTS="$NATIVE_OUTPUT_DIR/suite_tts.runtime.yaml"
[[ -f "$SUITE_MAIN" || -f "$SUITE_TTS" ]] || {
  echo "[asr-mt-st] no runtime suite generated" >&2
  exit 1
}

if [[ -f "$SUITE_MAIN" ]]; then
  echo "[asr-mt-st] running main suite (asr / multi_turn text / translation)"
  "$PY" -m audio_evals.session --config "$SUITE_MAIN"
fi
if [[ -f "$SUITE_TTS" ]]; then
  echo "[asr-mt-st] running tts suite (MTalk speech multi_turn)"
  "$PY" -m audio_evals.session --config "$SUITE_TTS"
fi

echo "[asr-mt-st] done -> $NATIVE_OUTPUT_DIR"
ls -la "$NATIVE_OUTPUT_DIR/main" "$NATIVE_OUTPUT_DIR/tts" 2>/dev/null || true
