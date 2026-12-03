#!/usr/bin/env bash
# VoxMatrix 主入口：Qwen2.5-Omni × edge s5_cleaned 一键评测（ASR / ST / dialogue）。
#
# 口径与 judge 在本仓（dialogue 分流：docs/capability_audit/multi_turn_dialogue_text_only_judge.md）；
# 推理队列 / shard runner / 报告写出暂由 edge_eval_pipeline/omni25_s5_full 执行。
# 日常请只从本仓 scripts/ 起跑。
#
# Related formal entries (also under this repo):
#   submit_s5_omni_dialogue_history_rerun.sh  # MTalk=audio rollout；VocalBench=oracle+末轮音频
#   submit_s5_omni_dialogue_judge.sh
#   submit_s5_omni_comet.sh
#   rebuild_s5_omni_reports.sh
#   submit_s5_omni_report_serve.sh
#
# Usage:
#   bash scripts/oneclick_s5_omni_eval.sh
#   MODELS=7b bash scripts/oneclick_s5_omni_eval.sh
#   PHASES=judge,report TAGS=omni25-7b-vllm bash scripts/oneclick_s5_omni_eval.sh
#   OMNI25_BACKEND=hf OMNI25_ATTN=sdpa bash ...   # 旧 HF 路径
#   PHASES=report bash scripts/oneclick_s5_omni_eval.sh
#
# Env: MODELS / PHASES / OMNI25_BACKEND=vllm|hf / SKIP_WAIT / TAGS / NUM_SHARDS / …
# 默认后端：vLLM-Omni thinker-only（tag: omni25-*-vllm）
# Docs: docs/capability_audit/s5_omni_oneclick.md
set -euo pipefail
VOX="${VOXMATRIX_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
EDGE_OMNI="${EDGE_OMNI25_ROOT:-/mnt/afs/wangyl/edge_eval_pipeline/omni25_s5_full}"
export VOXMATRIX_ROOT="$VOX"
export PYTHONPATH="${VOX}${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -x "$EDGE_OMNI/scripts/oneclick_eval.sh" ]] && [[ ! -f "$EDGE_OMNI/scripts/oneclick_eval.sh" ]]; then
  echo "[vox-oneclick] missing edge runner: $EDGE_OMNI/scripts/oneclick_eval.sh" >&2
  exit 2
fi

echo "[vox-oneclick] VOXMATRIX_ROOT=$VOX"
echo "[vox-oneclick] EDGE_OMNI25_ROOT=$EDGE_OMNI"
echo "[vox-oneclick] judge entry: $VOX/scripts/judge_dialogue_preds.py"
chmod +x "$EDGE_OMNI/scripts/oneclick_eval.sh"
exec bash "$EDGE_OMNI/scripts/oneclick_eval.sh" "$@"
