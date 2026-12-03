# multi_turn_dialogue：文本 SUT 评判主口径

日期：2026-11-24（2026-11-29 同步 MTalk 音频 rollout 推理口径）  
范围：端侧 / edge_eval / Omni（`disable_talker`）等 **助手只出文本** 的评测路径。  
实现：`mesh_eval/evaluator/dialogue.py`（judge）；推理组话见 edge `dialogue_conversation.py`（由本仓 `submit_s5_omni_*` 转调）。

## 原则

1. **主口径与评测维护在本仓库**；数据从存储直读；edge_eval 等 pipeline **只处理数据 / 落盘推理**，不另立正式分（见 `eval_ownership.md`）。
2. **外壳统一、题面分流**：同一 judge 模型 / 解析失败语义 / `not_evaluated`；**不**把不同题型塞进一条万能 prompt。
3. **不要用 EM / ROUGE / nonempty 当正式分。**
4. **推理与 judge 对齐**：judge 看到的多轮 transcript，必须与模型实际吃到的历史一致（尤其助手轮不能空垫）。

## 路由（`resolve_dialogue_protocol`）

| benchmark | `answer_type=text`（默认） | `answer_type=audio` |
|---|---|---|
| vocalbench / vocalbench_zh | `vocalbench_multi_round` | 同左（本就文本 judge） |
| voicebench | `voicebench_mtbench` | 同左 |
| audioagentbench(_suite) | `audioagentbench` | 同左 |
| mtalk_bench | **`mtalk_text_rubric`** | `mtalk_rubric`（官方 S2S） |

Registry：
- `mesh-dialogue-vocalbench` / `mesh-dialogue-mtbench` / `mesh-dialogue-aab`
- `mesh-dialogue-mtalk-rubric`（官方语音）
- `mesh-dialogue-mtalk-text-rubric`（文本变体）

Slot：`t4-dialogue-mtalk-text`（text SUT）；原 `t4-dialogue-mtalk` 仍为 audio S2S。

## 推理组话口径（text SUT，2026-11-29）

按 benchmark **分流**，不要统一成「文本历史 + 末轮音频」：

| benchmark | 协议名（edge `protocol`） | 喂给模型的历史 | 当前轮 | 助手历史来源 |
|---|---|---|---|---|
| **mtalk_bench** | `mtalk_audio_rollout_text` | 此前每轮 **user 音频** + 模型已生成的 **assistant 文本** | 本轮 user 音频 | **无 gold** → 必须逐轮 rollout 自生成；`pred={"responses":[r1,…,rT]}` |
| vocalbench / zh | `dialogue_history_text_prior` | 此前轮 **文本**（默认 oracle 含 gold assistant；可 `user_only`） | **末轮** user 音频 | 有 gold；**剥离末轮** gold assistant |
| voicebench | `voicebench_mt_2turn` | turn1 音频 → 模型文本 → turn2 音频 | 两轮均音频 | 自生成两轮文本 |

MTalk 开关：`OMNI25_MTALK_AUDIO_ROLLOUT=1`（默认开）。关闭则回退旧行为（不推荐，易答错轮）。  
实现：`edge_eval_pipeline/.../scripts/dialogue_conversation.py`（`build_mtalk_audio_rollout_turn`）+ `run_vllm_shard.py`；音频解析：`resolve_dialogue_user_audios`（末轮/`*-N.wav`，禁止只用 turn-0 `WavPath`）。

原生 full-index `input.multi_turn`（每轮 user 音频、无 assistant）在带 `multi_turn` 循环的模型适配器上（如 `audio_evals/models/qwen2_5.py`）同样应：**每轮生成后 append assistant 文本再进下一轮**。

## 各协议题面（保持独立 prompt）

| protocol | 题面 | 主指标 |
|---|---|---|
| vocalbench_multi_round | 历史 + 问题 + 金标 + 模型答 → Correct/Wrong | `multi_round_acc` |
| voicebench_mtbench | FastChat single/multi 1–10 | `mtbench_score` |
| audioagentbench | 维度 JSON | `turn_pass` 等 |
| mtalk_text_rubric | general+specific 准则 + **齐轮文本 transcript** | `rubric_*` + `judge_modality=text` |
| mtalk_rubric | 同上准则 + **拼接对话音频** | `rubric_*` + `judge_modality=audio` |

`mtalk_text_rubric` 要求：优先 **一个 assistant 文本对应一个 user 轮**；仅兼容旧的「单段末轮 pred」（中间轮空垫）。轮数既非 1 也对不齐 → `not_evaluated`。  
`mtalk_text_rubric` **不得**与官方 S2S `mtalk_rubric` 分数直接混报为同一官方分；报告须标明 text-only。

## 与 edge_eval / Omni 评测脚本的衔接

- **一键入口（本仓）**：`scripts/oneclick_s5_omni_eval.sh`（见 `s5_omni_oneclick.md`）。edge 目录只作供数/推理落盘。
- **多轮重推入口**：`scripts/submit_s5_omni_dialogue_history_rerun.sh` → edge `submit_dialogue_history_rerun.sh`（含 MTalk rollout）。
- s5 `TRACK_HINT`：有金标轨 ≈ VocalBench；无金标轨 ≈ MTalk / VoiceBench。
- Judge：本仓 `scripts/judge_dialogue_preds.py`；路由 `resolve_dialogue_protocol(dataset, answer_type="text")`；reference 来自 `mesh_eval/data/full/multi_turn_dialogue/*.jsonl`。
- VoiceBench 官方 MT-Bench 需要 **两轮** assistant 回复；一键内含两轮补齐。
