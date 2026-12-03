# 评测归属与数据流（约定）

日期：2026-11-24（2026-11-29：对话推理分流口径以本仓 docs 为准）

## 一句话

**以后评测主维护在 `VoxMatrix-clean`；数据从实际存储位置直读；`edge_eval_pipeline`（及同类 pipeline）只负责数据处理，不承载正式评测入口与口径。**

## 分工

| 层级 | 仓库 / 路径 | 职责 |
|---|---|---|
| 评测主仓 | **VoxMatrix-clean** | 一键评测入口、协议/指标口径、evaluator、judge、registry、报告与结果浏览编排、对 SUT 的正式打分 |
| 数据存储 | `/mnt/afs/eval_data/...` 等实际落盘位置 | 权威样本、音频、金标、full-index / s5_cleaned 等；评测时 **直读** |
| 数据 pipeline | `edge_eval_pipeline` 等 | 清洗、切分、质检、写出 views / handoff；**不为正式评测另立口径**，也不作为日常评测主入口 |

## 数据读法

- 评测脚本 / suite / judge **优先读存储侧路径**（如 `mesh_eval/data/full/...`、`VOXMATRIX_*_ROOT`、`/mnt/afs/eval_data/...`）。
- **Omni 三任务正式评测集 = warehouse 的 `s5_cleaned_views`**（pipeline s5 之后）；`full_queue` 只是把这些 s5 行打成推理分片，不是另一套数据口径。
- 不要把 pipeline 工作目录或临时 jsonl 当成唯一数据源；pipeline 产物应落回存储约定位置后再被评测消费。
- Omni × s5 一键入口：`scripts/oneclick_s5_omni_eval.sh`（实现可暂调用 edge runner，但入口与口径归属本仓；后续推理/汇总实现也应迁到本仓维护）。
- **日常操作一律 `cd /mnt/afs/wangyl/VoxMatrix-clean` 再跑 `scripts/…`**。edge 目录可以改实现，但不要把它当用户入口。
- 旁路入口（history / COMET / 分片 judge / 节点报告）见 `scripts/submit_s5_omni_*.sh`、`rebuild_s5_omni_reports.sh`（说明：`s5_omni_oneclick.md`）。
- 对话推理组话：**MTalk** = 全轮 user 音频 + 自生成文本；**VocalBench** = oracle 文本历史 + 末轮音频。细则见 `multi_turn_dialogue_text_only_judge.md`。

## 不要做的事

- 在 pipeline 仓维护第二套正式 dialogue / ASR / ST 口径。
- 以 nonempty / EM 等占位指标代替 VoxMatrix judge 正式分。
- 让「跑评测」依赖进入 pipeline 工程目录才能找到入口（入口应在本仓 `scripts/`）。
- 在 edge 侧直接 `bash scripts/oneclick_eval.sh` / `submit_*` 作为团队默认流程（应走本仓同名包装）。
