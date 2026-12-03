# 评测仓重组方案（采用 edge_audio_data 形态）

> **决策（2026-10-28）**：按 `/mnt/afs/data/edge_audio_data` 的组织形态重组评测资产，目标是 **统一、稳定、可复现**。  
> 本文是执行草案；与早期「尽量不迁、只 runtime 处理」的口径（见 02）不同——**以本决策为准**。

---

## 1. 目标

| 目标 | 含义 |
|------|------|
| **统一** | 评测音频/索引落在单一逻辑树；相对路径；规格与 schema 有明文契约 |
| **稳定** | 不依赖 `oss_data` 散路径、用户目录临时 clips；根路径变更不扯断评测 |
| **可复现** | 冻结布局 + inventory/指纹 + 版本 tag；同 commit/tag 可重跑出同输入集 |

非目标（避免照搬训练仓踩坑）：

- **不**把改写后的文本冒充「官方 gold」而不加标注。  
- **不**为了对齐训练而静默抹掉立体声/高采样等协议相关声学条件（若做统一规格，须版本化并允许双轨出分）。

---

## 2. 从训练仓「照搬什么 / 改造什么」

| 训练仓做法 | 评测仓是否采用 | 说明 |
|------------|----------------|------|
| `<域或能力>/<数据集>/` 树 + 阶段目录 | **采用** | 能力轴可用 VoxMatrix capability，或沿用 8 域；二选一写死 |
| s0 硬链接迁入（零拷贝） | **采用** | 从 `oss_data` / 现有 `eval_data` 多根收编进评测仓 |
| 行内 **相对路径**（禁散落绝对外链） | **采用** | full/native 只写仓内相对路径或 `dataset_root`+相对 |
| inventory / 台账 / 迁移日志 | **采用** | 对平文件数、字节、inode 来源 |
| 版本 tag（如 `<ds>-eval-v1`） | **采用** | 可复现锚点 |
| s1 强制 16k mono pcm16 | **待裁定（双轨）** | 建议默认保留 `s0` 原规格轨 + 可选 `s1_eval` 统一轨 |
| s2 R01–R23 改写 gold | **默认不采用** | 可做「质检报告」；改写须进 `errata` 轨且分数分栏 |
| s3–s5 QC | **轻量采用** | 解码可达、路径存在、时长；不做训练向文本质检硬门禁 |
| registry.yaml 物化进度 | **采用简化版** | 评测 registry：数据集、split、capability、阶段、行数、sha256 |

---

## 3. 根目录命名与放置位置

### 3.1 「根目录名字」是什么含义？

草案里的 `edge_eval_warehouse` 只是**工作名**，拆开看：

| 词 | 含义 |
|----|------|
| **edge** | 对齐你们「端侧 / edge」评测与选样语境（也可不用，避免和训练仓 `edge_audio_data` 混淆） |
| **eval** | 评测资产，不是训练语料 |
| **warehouse** | 强调「收编进仓、相对路径、可版本化」，对照现在多根外指 |

它**不是**协议专有名词；叫什么都可以，关键是：**一个稳定根 + 其下按 capability 收编**。

更直白的候选名（任选）：

| 候选 | 语感 |
|------|------|
| `eval_warehouse` | 评测仓（推荐，短、不含 edge） |
| `eval_repo` / `eval_store` | 同义 |
| `voxmatrix_eval_data` | 强调归属 VoxMatrix |
| 继续散落在现有 `eval_data/*` 子目录 | **不推荐**——起不到「单根统一」 |

### 3.2 放在哪？

两种都可，**不要**放进 `/mnt/afs/data/edge_audio_data`（训练仓）：

| 方案 | 路径示例 | 优点 | 注意 |
|------|----------|------|------|
| **A. 挂在 eval_data 下** | `/mnt/afs/eval_data/edge_eval_data/` | 和现有评测资产同大区；迁移时就近硬链 | 根下旧散装目录迁完再归档 |
| **B. 与 eval_data 同级** | `/mnt/afs/edge_eval_data/` 或 `/mnt/afs/data/edge_eval_data/` | 与训练仓 `edge_audio_data` 命名成对、边界更清 | 权限/挂载单独约定 |

**已定名：`edge_eval_data`**（2026-10-28）。放置优先 A：`/mnt/afs/eval_data/edge_eval_data/`；若希望与 `edge_audio_data` 同级对称，可选 B：`/mnt/afs/data/edge_eval_data/`。

仓库根配置：`EDGE_EVAL_ROOT`（或同义），禁止再写死多条 `/mnt/afs/oss_data/...`。

## 3b. 仓内物理布局（按 capability）

```
$EDGE_EVAL_ROOT/                         # 例：/mnt/afs/eval_data/edge_eval_data
  registry.yaml
  MIGRATION_LOG.md
  <capability>/<Dataset>/                # 例：asr/aishell_1、acoustic_scene/dcase2013_scenes
    s0_raw/<batch>/                      # 原规格音频（硬链收编）
      inventory.jsonl
      audio/...
    s0_views/<protocol>/                 # 指向 s0 音频的评测索引（相对路径）
      data.jsonl
    s1_standardized/<batch>/audio/...    # 【可选稍后】统一规格音频
    s1_views/<protocol>/                 # 【可选稍后】指向 s1 的索引
    reports/
```

目录轴：**按 VoxMatrix capability**（与 full/ 一致），不用训练仓 01–08 域——评测是按能力出分的。

索引层（VoxMatrix）逐渐改为相对 `$EVAL_WAREHOUSE_ROOT` 的路径，或 `dataset_id` + `audio_rel` 由 loader 拼接。

## 3c. s0 和 s1 的区别（评测仓语境）

对齐训练仓的「阶段」概念，但评测侧语义更窄：

| | **s0** | **s1**（可选） |
|--|--------|----------------|
| **一句话** | **收编后的原样** | **统一规格后的副本** |
| 音频 | 尽量硬链自官方/oss/旧 eval 路径；**不重采样、不改封装**（除非源损坏另案） | 转成约定规格（建议与训练一致：16k / mono / pcm16 WAV）；已达标可硬链 |
| 索引 | `s0_views`：`audios`/`WavPath` 指向 `s0_raw/...` | `s1_views`：指向 `s1_standardized/...` |
| 目的 | **稳定可复现 + 尽量保官方声学条件** | **评测输入规格统一**（与训练特征栈对齐、少踩解码差异） |
| 出分 | 主报告默认轨（若要官方可比） | 分栏：`audio_track=s1`；或团队裁定后升为主轨 |
| 必须吗 | **必须**（重组的最小闭环） | **可选**；也可 Phase 1 只做 s0，Phase 3 再上 s1 |

易混点：

- s0 **不是**「未整理的垃圾堆」：已经在评测仓树内、有 inventory、相对路径、可 tag。  
- s1 **不是**「更干净的标签」：默认 **只动音频规格**，不动 gold 文本。  
- 训练仓还有 s2 洗文本、s3–s5 QC；评测仓 **不默认照搬**；需要时另开质检报告/errata 轨。

### 3d. 先 s0 再 s1，会不会冗余浪费？

**基本不会浪费。** 两阶段做的事不同，s1 是叠加，不是推翻重来：

| 工作 | 做一次就长期有效？ | 上 s1 时还要重做吗？ |
|------|-------------------|----------------------|
| 从多根硬链收编 → `s0_raw` | ✅ | 否（s1 读 s0） |
| inventory / 对平 / tag | ✅ | 否（可追加 s1 段） |
| `s0_views` 相对路径索引 + gold | ✅ | **不必重迁 gold**；s1_views 多半是改 `audios` 前缀或批量替换根 |
| loader 只认仓内相对路径 | ✅ | 否（加 `audio_track=s0\|s1` 即可） |
| 16k 转码 | 仅 s1 | 那时才做 |

真正可能「多花一点」的只有：

1. **索引生成两次**：`s0_views` 与 `s1_views`——成本低（改路径，不动音频）。可用同一构建脚本加 `--track s0|s1`。  
2. **若 s0 阶段把绝对路径写死进太多下游缓存**：切 s1 要扫一遍——规范是相对路径 + 仓根配置，可避免。  
3. **磁盘**：s1 仅对不达标文件产生新 wav；已 16k mono pcm16 的继续硬链，不双份。

**结论：先 s0 再 s1 是正常流水线，不是返工。**  
s0 交付的是「统一入口、稳定可复现」；s1 交付的是「可选统一规格」。跳过 s0 直接只做 s1，反而失去原规格保真轨，以后要对齐公开分数还得再收编一版原件。

---

## 4. 评测行格式（相对训练仓的差异）

在训练 `data.jsonl` 与现有 `full-index/1.0` 之间取交集，建议最低字段：

| 字段 | 要求 |
|------|------|
| `sample_id` | 稳定、跨版本不变（或变更必 bump） |
| `dataset` / `benchmark` / `capability` / `protocol` | 同现 full |
| `audios` 或 `WavPath` | **仅仓内相对路径** |
| `text` / `answer` / `closed_labels` | gold；改写必须另字段或 errata |
| `source_file` | `old:` + 原绝对/旧树路径（溯源，类似训练仓） |
| `audio_id` / 可选 `fingerprint` | 收编后内容身份，便于复验 |
| `split` / `subset` / scenario metadata | 同现 full_index_meta |

迁移期可双写：旧绝对路径字段 `WavPath_legacy`（只读追溯）+ 新相对路径。

---

## 5. 音频规格策略（统一 vs 保真）

为同时满足「统一可复现」与「官方可比」，建议 **双轨**：

| 轨 | 内容 | 用途 |
|----|------|------|
| **A. `s0_raw`** | 收编后的原规格（可硬链） | 对齐公开协议、主报告默认 |
| **B. `s1_eval`** | 统一 16k/mono/pcm16（转码或硬链快路径，复用训练仓脚本） | 与训练同预处理的内部对比、加速 |

出分时强制带：`audio_track=s0|s1_eval`。  
若团队决定「评测只认统一轨」，须书面接受 **与多数公开数字不可直接比**。

---

## 6. 文本策略

| 动作 | 默认 |
|------|------|
| 收编官方/现有 gold | 原样进入 `s0_views` |
| 空文本、路径失效、解码失败 | **门禁**：剔除或标记不可跑，留报告 |
| s2 式标点/大小写/繁简改写 | **默认关闭**；若开启 → `errata_views` + 分栏 |
| 人工选样（usable/core） | 保留，作为子集视图或 manifest 过滤器 |

---

## 7. 迁移阶段（建议）

### Phase 0 — 冻结契约（约数天）

1. 定仓库根路径与命名（`edge_eval_warehouse` 等）。  
2. 定 capability/域目录轴、行 schema、双轨政策。  
3. 导出当前 full/native 全部 `WavPath` 根清单与按数据集计数（已有 §01.1 基线）。

### Phase 1 — 试点收编（1–2 个 capability）

任选：`asr`（含 oss 依赖重的 AISHELL-1 / LibriSpeech）+ `acoustic_scene`（eval_data/benchmarks）。

1. spec 驱动硬链 → `s0_raw`。  
2. 生成 `s0_views` 相对路径索引；VoxMatrix loader 打通 `EDGE_EVAL_ROOT`。  
3. inventory 对平；冒烟跑通 native/full 各一小切片。  
4. 记录：耗时、坏链、与旧绝对路径结果是否 bit 一致（同模型、同 runtime）。

### Phase 2 — 全量收编

1. 按 `slot_map` 55 slot 分批迁；优先切断对 `oss_data` 的绝对依赖。  
2. `utt_clips` / `windowed_ondevice` 等派生集：迁入时保留「派生」标记与生成脚本指纹。  
3. 旧多根路径改为只读兼容层（警告日志），限期删除。

### Phase 3 — 统一规格轨（可选并行）

1. 复用 `edge_audio_data/scripts/s1/transcode_16k.py` 思路建 `s1_eval`。  
2. 报告双轨；CI 校验「相对路径均落在仓库根内」。

### Phase 4 — 治理

1. registry + tag；`MIGRATION_LOG`。  
2. 禁止新索引再写入 `/mnt/afs/oss_data` / 用户临时目录。  
3. 与 `edge_annotation_platform` 选样对齐到仓内 `sample_id`。

---

## 8. 风险与门禁

| 风险 | 缓解 |
|------|------|
| 硬链误写伤旧树 | 与训练仓相同：禁止对共享 inode 原地写；修复 = unlink 后重建 |
| 磁盘暴涨 | 优先硬链；仅 s1_eval 对新文件计空间 |
| 「统一」后分数不可比 | 默认出分用 s0；s1 分栏 |
| 迁移中断导致半套路径 | 按数据集原子切换：registry 标记 `migrated` 后 loader 才走新根 |
| 与训练仓混淆 | **独立根目录**；文档写明评测仓 ≠ 训练仓 |

---

## 9. 已定 / 进度

**已定**

- 仓名 / 路径：**`/mnt/afs/eval_data/edge_eval_data`**
- 形态：按 capability；**先只做 s0**

**s0 全量收编（2026-10-28）**

- `slot_map` 全部 **55** 个 full slot → **55/55 migrated**
- 约 **183,256** 行视图、**146,964** 条 inventory 音频记录（硬链）
- 脚本：`scripts/s0_ingest_from_index.py`、`scripts/s0_batch_ingest.py`
- 台账：仓内 `registry.yaml`

**索引切换（2026-10-28）**

- `slot_map.yaml`：`full` → 仓内 `s0_views`；原路径保留为 `full_legacy`（查验用）
- 备份：`slot_map.before_edge_eval.yaml`
- `NativeClipDataset` 解析相对 `WavPath`；`audit_slot_map` 通过

**s1 双轨（2026-10-28）**

- `s1_standardized`：16k/mono/pcm16；不覆盖 s0
- `slot_map.full` = s0（默认）；`full_s1` = 统一轨
- 选择：`EDGE_EVAL_AUDIO_TRACK=s0|s1`

**s2 文本轨（2026-10-28，可选）**

- 不覆盖 s0 gold；`s2_views` + `full_s2`；`EDGE_EVAL_TEXT_TRACK=s0|s2`
- 复用训练仓规则引擎；样例见各集 `reports/s2_text_fix_examples.jsonl`
- **全量 55/55** 已生成 `s2_views` / `full_s2`（改写约 28.7% 行）

**s1+s2 合并轨（2026-10-28）**

- `s1_s2_views` / `full_s1_s2`：16k 音频 + 规范文本；单轨仍保留
- 选择：`EDGE_EVAL_AUDIO_TRACK=s1` + `EDGE_EVAL_TEXT_TRACK=s2`

**Phase 4 轻量质检（2026-10-28）**

- `qc_gate.py`：s1 全量头扫 + 四视图路径存在 → **55/55 通过**（见仓内 `ISSUES.md`）

**s3 解码 + 行级 QC（2026-10-28，分批）**

- 输入默认 `s1_s2_views`；输出 `s3_qc_basic/<protocol>/data.jsonl` + `reports/s3_decode.jsonl` / `s3_qc_basic_summary.json`
- `slot_map.full_s3`；选轨：`EDGE_EVAL_QC_STAGE=s3`（优先 filtered 视图）
- 脚本：`s3_qc_decode.py` / `s3_qc_rows.py` / `s3_batch_build.py` / `s3_update_slot_map.py --allow-missing` / `s3_update_registry.py`
- **已完成 9/55**（4 acoustic_scene + aishell_1/5、common_voice、librispeech、magicdata_ramc）；其余待续跑（`--skip-decode-if-present`）
- s4 LLM 文本质检仍可选、未默认启用

**出分轨标记（2026-10-28）**

- preflight / suite 配置 / `session.json` / `suite-overall.json` 强制写入 `audio_track`×`text_track`×`qc_stage`（及 `edge_eval`）
- 另落 `edge_eval_tracks.json` 于 `NATIVE_OUTPUT_DIR`

**下一步**

1. 治理：禁止新索引写 oss/临时目录；与选样 `sample_id` 对齐
2. （可选）s4 LLM 文本质检报告轨

---

## 10. 与文档 01/02 的关系

| 文档 | 角色 |
|------|------|
| 01 | 现状（多根绝对路径）— 迁移前基线 |
| 02 | 早期利弊讨论 — 历史；其中「不必整迁」已被本决策取代 |
| **03（本文）** | **现行方案** |
