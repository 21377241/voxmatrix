# s5 × Qwen2.5-Omni 一键评测（VoxMatrix 主入口）

日期：2026-11-24（2026-11-29 同步 MTalk 音频 rollout 口径）

## 原则

- **评测主维护在本仓**（见 [`eval_ownership.md`](eval_ownership.md)）：入口、口径、judge、结果解读。
- **评测数据默认只用 pipeline s5 产物**：warehouse 下 `*/s5_cleaned_views/**/data.jsonl`（切段 WavPath），不把 s0/raw 当正式评测集。
- **`full_queue`**：把 ASR / ST / dialogue 的 s5 样本打成可分片推理的总队列（`edge_eval_pipeline/omni25_s5_full/queues/full_queue.jsonl` + `queues/shards/`）。由 `build_queue.py` 生成；meta 含 `source=s5_cleaned_views`、`queue_schema=2026-11-29-s5-mtalk-rollout`。一键若发现 schema/source 过期会自动重建。
- **一键入口**：`scripts/oneclick_s5_omni_eval.sh`。
- **对话正式分**：`mesh_eval/evaluator/dialogue.py`、`scripts/judge_dialogue_preds.py`。
- 当前推理分片实现仍可调用 `edge_eval_pipeline/omni25_s5_full`；**以后一律从本仓 scripts 起跑**，不要直接进 edge 目录当主入口。
- **对话推理分流口径**见 [`multi_turn_dialogue_text_only_judge.md`](multi_turn_dialogue_text_only_judge.md)（MTalk ≠ VocalBench）。

## 用法（以后都从这里起）

```bash
cd /mnt/afs/wangyl/VoxMatrix-clean

# 本机编排（会 job wait）
bash scripts/oneclick_s5_omni_eval.sh

# CPU 挂机编排
bash scripts/submit_oneclick_s5_omni_eval.sh

MODELS=7b bash scripts/oneclick_s5_omni_eval.sh
# 默认 OMNI25_BACKEND=vllm（tag: omni25-*-vllm）；旧 HF：OMNI25_BACKEND=hf OMNI25_ATTN=sdpa
PHASES=judge,report TAGS=omni25-3b-vllm,omni25-7b-vllm bash scripts/oneclick_s5_omni_eval.sh
PHASES=report bash scripts/oneclick_s5_omni_eval.sh
```

### 旁路能力（已同步为本仓正式入口）

| 能力 | VoxMatrix 入口 | 说明 |
|---|---|---|
| 多轮 dialogue 重推 | `scripts/submit_s5_omni_dialogue_history_rerun.sh` | **按 benchmark 分流**：MTalk=`mtalk_audio_rollout_text`（全轮 user 音频 + 自生成 assistant 文本）；VocalBench=`dialogue_history_text_prior`（oracle 文本历史 + 末轮音频，**剥离末轮 gold assistant**）；VoiceBench=两轮音频 |
| Dialogue judge（分片） | `scripts/submit_s5_omni_dialogue_judge.sh` | 默认 `NUM_SHARDS=4`，每卡独立写 `shard_*.jsonl`（避开 AFS 同写损坏） |
| ST COMET-DA | `scripts/submit_s5_omni_comet.sh` | `wmt22-comet-da` → `reports/comet/` |
| 重建报告 | `scripts/rebuild_s5_omni_reports.sh` | merge judge shards + integrate + score-tail HTML + viewer |
| 节点常驻网页 | `scripts/submit_s5_omni_report_serve.sh` | CPU 非弹性任务 + bore；URL 见 `PUBLIC_URL.txt` |
| 旧 viewer | `scripts/serve_s5_omni_viewer.sh` | 标注台风格 pack |

Judge 实现已在本仓：`scripts/judge_dialogue_preds.py`（`--workers` / `--num-shards` / `--resume-from`）。  
引擎进程内 `max_num_seqs>1` 默认关闭；需要时设 `OMNI25_DIALOGUE_ENGINE_CONCURRENT=1`。

环境变量（dialogue 相关）：

| 变量 | 默认 | 含义 |
|---|---|---|
| `OMNI25_DLG_HISTORY` | `oracle` | VocalBench 等：文本历史用 gold / `user_only` / `none` |
| `OMNI25_MTALK_AUDIO_ROLLOUT` | `1` | MTalk：全轮 user 音频 + 自生成文本历史；`0` 回退旧路径（不推荐） |

## 结果浏览

```bash
# 推荐：集群节点常驻 score-tail 报告
bash scripts/submit_s5_omni_report_serve.sh
cat /mnt/afs/wangyl/edge_eval_pipeline/omni25_s5_full/reports/PUBLIC_URL.txt

# 或本机 viewer
bash scripts/serve_s5_omni_viewer.sh
```

## 产物落盘（实现仍写 edge 目录）

- `edge_eval_pipeline/omni25_s5_full/preds/`
- `edge_eval_pipeline/omni25_s5_full/reports/`（含 `index.html` / `report_{3b,7b}.html` / `comet/` / `PUBLIC_URL.txt`）
- `edge_eval_pipeline/omni25_s5_full/viewer/`

## 口径同步纪要

### 2026-11-27

1. Dialogue：**最后一轮 gold assistant 不喂给模型**；VocalBench 等 oracle 仅注入此前轮 assistant 文本。
2. Judge：多卡数据并行分片写出，再 `merge_dialogue_judge_shards.py` 合并。
3. ST：COMET 缓存可接入 score-tail 分布页；主汇总仍含 BLEU。
4. 报告页：区分 “context given to model” vs “ref (NOT given to model)”。

### 2026-11-29（MTalk + full_queue 刷新）

1. **MTalk 无 gold assistant**：不能用「oracle 文本历史 + 末轮音频」；改为 **每轮 user 音频 + 模型自生成文本** 逐轮 rollout（`mtalk_audio_rollout_text`）。
2. 队列必须带齐每轮 user wav（`user_audio` / 末轮命名 `*-N.wav`），禁止只用 turn-0 `WavPath`。
3. 落盘 `pred={"responses":[...]}`，与 VoiceBench 两轮、`dialogue.py` 多轮对齐逻辑一致。
4. Judge 仍为 `mtalk_text_rubric`（text SUT）；S2S 官方分仍走 `mtalk_rubric`，二者不混报。
5. 近期重推分数（text rubric，仅作对照）：3B ≈ 0.505，7B ≈ 0.528（相对旧错轮约 +0.17 / +0.20）。
6. **`full_queue` 已按 `queue_schema=2026-11-29-s5-mtalk-rollout` 从 s5 重建**（含 age-diversity ASR 等 s5 集；dialogue protocols 已写入行内）。旧 shard 归档在 `queues/archive_pre_rebuild_*`。
