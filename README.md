# stronghold-protocol-rl (`weishu-train`)

Real-game Reinforcement Learning & Offline Imitation framework for **Arknights: Stronghold Protocol Season 3 — Regulation (《明日方舟》卫戍协议·规程)**, built around **MAA (`MaaAssistantArknights`)** and streamer gameplay VODs — **without relying on fan-simulator pretrained policies**.

---

## 核心特性

1. **完整建模规程三阶段开局与 Ban 位耦合**：
   - **`1/3 确认本局信息` (`opening_bans`)**：记录被禁核心/附加盟约与 `1280×720` UI 槽位坐标 `[x, y, w, h]`。
   - **`2/3 选择策略` (`strategy_selection`)**：通过 [`strategy_catalog.py`](weishu_train/data/strategy_catalog.py) 与 `STRATEGY_FEAT_DIM = 20` 特征编码，显式建模盟约 Ban 位导致的红标禁用（`StrategyDisabledMarker` / `disabled_by_ban`）、队友已选策略冲突、Boss 与特训敌人。
   - **`3/3 确定自选编队` (`banned_opers` & `squad`)**：记录 V/VI 阶自选池中的 `本局禁用` 干员与实际携带编队。
2. **支持主动策略技、装备分配与 2D 阵型**：
   - 整备编码器（`GLOBAL_FEAT_DIM = 34`, `ACTION_FEAT_DIM = 33`）覆盖 7 类整备动作：`buy`、`upgrade`、`refresh`、`done`、`strategy_skill`（如怒潮凛冬【无惧风雪】、大嘴莫布【全场聚焦】、焰尾【骑士团长】）、`freeze`、`sell`。
   - 支持装备目标分配（`equip_to`）与每回合 2D 战前布阵快照（`final_board` + `bench`，含朝向与携带装备）。
3. **两阶段自动抽帧 + 严格校验的视频转 JSON 管线**：
   - [`auto_extract_video.py`](weishu_train/scripts/auto_extract_video.py) / [`batch_extract_videos.py`](weishu_train/scripts/batch_extract_videos.py)：自动定位 `1/3`、`2/3`、`3/3`、结算界面以及全部「休息一下」整备窗口，跳过战斗过程并生成商店稳态网格、拖拽装备高亮与战前阵型图。
   - [`import_manual.py`](weishu_train/scripts/import_manual.py)：结合 MAA 原生 `battle_data.json` 执行 `--strict-names` 干员名校验，自动追踪金币、合星晋升、主动策略减费/重置与合法动作集，编译为标准 JSONL + SQLite 数据集。
4. **低样本真机三段式训练闭环 + MAA 零依赖桥接**：
   - **Stage 0**：MAA `record` 模式影子录制 + 主播实录 JSON 种子数据导入。
   - **Stage 1**：BC / Return-Weighted BC 冷启动（[`train_bc.py`](weishu_train/train/train_bc.py)）+ 回合胜负监督布阵打分器（[`train_deploy.py`](weishu_train/train/train_deploy.py)）。
   - **Stage 2**：离线强化学习 **IQL + AWR（带 BC KL 锚定）**（[`train_iql.py`](weishu_train/train/train_iql.py)），支持 `/admin/reload` 热更新策略权重。
   - 零外部依赖核心（纯 Python 标准库即可运行全部单测、服务端、线性训练与数据编译；安装 PyTorch 后启用 GPU 神经网络训练）。

---

## 目录结构

```text
stronghold-protocol-rl/
├── AGENTS.md                           # 面向 AI 编程/标注 Agent 的协作与规范说明
├── config.default.json                 # MAA 路径、服务端端口、奖励塑形参数
├── data/
│   └── manual/                         # 已严格校验的真实对局 JSON 种子数据集（P001-P005, P007）
├── maa_bridge/
│   ├── StrongholdPolicyClient.hpp      # 零新增依赖的 C++ 本地 HTTP 客户端（对接 MaaCore）
│   └── INTEGRATION.md                  # 对齐 MAA dev-v2 的接入说明
├── templates/
│   └── manual_episode.example.json     # v2 手工/VLM 标注标准 Schema 示例
├── tests/                              # 单元测试与端到端服务/训练回归测试
└── weishu_train/
    ├── assets/                         # 720p 开局/整备界面模板图
    ├── data/
    │   ├── battle_data.py              # 读取 MAA battle_data.json / purchase.json / tiles.json
    │   └── strategy_catalog.py         # 规程策略目录（盟约型/泛用型、Ban位联动、主动技参数）
    ├── features/encoder.py             # 属性化泛化编码器（Global / PrepAction / DeployTile / Strategy）
    ├── models/                         # 纯 Python 线性打分器 + PyTorch 神经网络
    ├── policies/                       # rule_baseline / linear_policy / neural_policy
    ├── protocol.py                     # 严格类型化 RPC 与数据集协议
    ├── server/app.py                   # 多 Worker 本地 HTTP Policy Server
    ├── storage/                        # 密集奖励塑形、RTG、JSONL + SQLite 数据集管理
    ├── train/                          # sample_builder / train_bc / train_iql / train_deploy
    └── scripts/                        # auto_extract_video / batch_extract_videos / import_manual / run_server / inspect_dataset
```

---

## 内置种子数据（`data/manual/`）

当前仓库附带 **6 局** 已通过 `--strict-names` 校验的终极模拟通关实录（覆盖卡西米尔 / 乌萨斯 / 阿戈尔 / 莱塔尼亚 4 套核心盟约与 3 个主动策略，共 `709` 步整备、`42` 步部署、`6` 局 Ban-Aware 选策略、`22` 次主动策略技触发、`56` 组 2D 阵型快照）：

- [`p1_mlynar_kazimierz.json`](data/manual/p1_mlynar_kazimierz.json) — 玛恩纳 · 卡西米尔（15 回合）
- [`p2_zima_ursus.json`](data/manual/p2_zima_ursus.json) — 怒潮凛冬 · 乌萨斯（14 回合，主动技【无惧风雪】×6）
- [`p003_emperor_aegir.json`](data/manual/p003_emperor_aegir.json) — 大帝 · 阿戈尔（15 回合）
- [`p004_mob_leithanien.json`](data/manual/p004_mob_leithanien.json) — 大嘴莫布 · 莱塔尼亚（15 回合，主动技【全场聚焦】×10）
- [`p005_damazti_ursus.json`](data/manual/p005_damazti_ursus.json) — “变形者集群” · 乌萨斯（14 回合）
- [`p007_flametail_kazimierz.json`](data/manual/p007_flametail_kazimierz.json) — 焰尾 · 卡西米尔（14 回合，主动技【骑士团长】×6）

---

## 快速开始

### 1. 运行测试（无需 PyTorch）

```powershell
python -m unittest discover -s tests -v
```

### 2. 从 `data/manual/` 重建本地训练数据集并查看统计

```powershell
python -m weishu_train.scripts.import_manual data\manual --strict-names
python -m weishu_train.scripts.inspect_dataset
```

### 3. 批量抽取新录像关键帧（需安装 `imageio-ffmpeg` 与 `pillow`）

```powershell
pip install imageio-ffmpeg pillow
python -m weishu_train.scripts.batch_extract_videos --video-dir "<你的录像目录>" --workers 4 --skip-prefixes 001,002
```

---

## 对局 JSON 生成方式与格式约束

本项目**不依赖易碎的传统 OCR/CV 脚本直接识别整局视频**，而是采用 **「两阶段自动抽帧 → VLM/人工视觉标注 → `--strict-names` 强校验编译」** 流程生成 `data/manual/*.json`：

### 1. 生成流程（3 步）

1. **自动抽帧（`auto_extract_video.py` / `batch_extract_videos.py`）**
   - **Pass 1（0.2 fps 粗扫）**：自动定位并输出 `opening_info.jpg`（`1/3 确认本局信息` + 灰标 Ban 槽位坐标）、`strategy_select.jpg`（`2/3 选择策略` 4 宫格）、`squad_select.jpg`（`3/3 确定自选编队` 2 宫格）、`ending_settlement.jpg`（末尾 6 宫格结算）以及每个「休息一下」整备窗口起止时间（自动跳过战斗）。
   - **Pass 2（2.0 fps 整备精扫）**：按回合输出 `grids/r01..rXX_grid_*.jpg`（商店稳态拼图）、`grids/rXX_drags_grid_*.jpg`（装备/布阵拖拽高亮）和 `prebattle/rXX_board_*.jpg`（无遮挡战前阵型），并汇总至 `manifest.json`。
2. **视觉标注为紧凑 JSON（参考 [`templates/manual_episode.example.json`](templates/manual_episode.example.json) 与 [`data/manual/p2_zima_ursus.json`](data/manual/p2_zima_ursus.json)）**
   - 依据 `manifest.json` + 关键帧拼图逐回合记录开局 Ban 位、选策略、商店每次刷新与买卖、主动策略技释放、装备目标及 2D 战前阵型。
3. **严格校验与编译入库（`import_manual.py`）**
   ```powershell
   # 单局校验（不写库，适合多子任务并行校验）
   python -m weishu_train.scripts.import_manual data\manual\<file>.json --strict-names --dry-run

   # 全量重建本地 JSONL + SQLite 数据集
   python -m weishu_train.scripts.import_manual data\manual --strict-names
   ```

### 2. JSON v2 核心结构与格式约束

| 区块 | 必填 / 关键字段 | 约束说明 |
| :--- | :--- | :--- |
| **顶层元信息** | `source`, `worker_id`, `policy_name`, `theme`, `mode`, `strategy`, `boss`, `elite_enemies`, `cleared`, `max_hp`, `squad` | `theme` 固定 `"Regulation"`；`squad` 为 `3/3` 自选 V/VI 干员字典（如 `{"丰川祥子": 6}`，未选则为 `{}`）。 |
| **主动策略配置** `strategy_info` | `skill_name`, `is_active`, `initial_cost`, `reset_cost`, `discount_on_buy_pact`, `pos` | 被动策略设 `is_active: false`；主动策略填 `pos: [1192, 190, 79, 88]` 及费用/减费规则（如怒潮凛冬买 `乌萨斯` `-1` 费、释放重置 `5`）。 |
| **开局禁选** `opening_bans` | `banned_opers`, `banned_pacts`, `regulation_bans` | 每项需保留 `slot` 与 1280×720 坐标 `pos`：<br>- `1/3` 核心盟约 slot 0–9：`[47 + i*82, 204, 72, 72]`<br>- `1/3` 附加盟约 slot 0–9 上排 `y=419`、slot 10–15 下排 `y=559`<br>- `3/3` 禁用干员（`本局禁用`）填 `tier`（5/6）、`slot`、`pos`。 |
| **选策略决策** `strategy_selection` | `pick_order`, `teammate_strategies`, `candidates` | 显式记录 `2/3` 候选池中每个策略的 `disabled_by_ban`（对应红标 `StrategyDisabledMarker`）与 `taken_by_teammate`（`已被选择`）；若省略则由 `strategy_catalog.py` 根据 `banned_pacts` 自动推导。 |
| **回合整备** `rounds[]` | `round`, `gold`, `hp`, `maxed`, `upgrade_cost`, `equip_count`, `active_pacts`, `strategy_skill`, `shop`, `steps`, `round_won`, `hp_delta` | - **商店卡片 `shop`**：干员简写 `["干员名", cost, tier, ["盟约1", ...]]`；装备必须用对象 `{"name": "装备名", "cost": c, "tier": t, "is_oper": false}`。<br>- **动作序列 `steps`**：支持 `"buy:i"`（可带 `deploy` 或 `equip_to`）、`{"action": "upgrade", "after_upgrade_cost": N}`、`{"action": "refresh", "refresh_cost": 1, "new_shop": [...]}`（规程刷新为 **1 金**）、`{"action": "reward_pick", "slot": i, "reward_shop": [...]}`、`{"action": "strategy_skill", "cost": c, "gained_oper": "...", "after_cost": 5, "after_ready": false}`、`{"action": "sell", "oper": "...", "gold_gain": 1}`、`"freeze"`、`"done"`。 |
| **2D 阵型快照** `final_board` / `bench` | `oper`, `tile` (`[row, col]`), `tier`, `elite`, `dir`, `equips` | 建议每局至少在早/中/后及 Boss 回合记录 4–6 组 `final_board` + `bench`，完整保留干员站位、朝向与装备归属。 |

### 3. 强校验规则
- **干员名零容错**：`--strict-names` 会校验 `shop`、`new_shop`、`reward_shop`、`gained_oper`、`final_board` 中的全部干员名，必须与 MAA `resource/battle_data.json` 完全一致（如 `冰酿`、`旅骨`、`锡人`、`吉星`、`予愿安洁莉娜`）。
- **经济与状态自洽**：`import_manual.py` 会自动追踪金币、三合一合星晋升、主动技减费以及 `buy / sell / upgrade / refresh` 后的 `strategy_ready` 状态；每回合起始 `gold` / `hp` 必须与画面 HUD 对齐。

---

### 4. 启动本地策略服务 & 训练模型

```powershell
# 线性基线快速验证（纯标准库）
python -m weishu_train.train.train_bc --backend linear --out checkpoints/prep_bc.json --return-weighted
python -m weishu_train.train.train_deploy --backend linear --out checkpoints/deploy.json
python -m weishu_train.scripts.run_server --backend linear --prep-ckpt checkpoints/prep_bc.json --deploy-ckpt checkpoints/deploy.json

# GPU 神经网络训练（安装 PyTorch CUDA 后）
python -m weishu_train.train.train_bc --backend torch --out checkpoints/prep_bc.pt --return-weighted
python -m weishu_train.train.train_iql --init checkpoints/prep_bc.pt --out checkpoints/prep_iql.pt
python -m weishu_train.scripts.run_server --backend torch --prep-ckpt checkpoints/prep_iql.pt --deploy-ckpt checkpoints/deploy.pt
```

### 5. 接入 MAA 真机运行

参考 [`maa_bridge/INTEGRATION.md`](maa_bridge/INTEGRATION.md) 接入 `StrongholdPolicyClient` 并编译 `MaaCore` 后，通过环境变量启用：

```powershell
$env:MAA_STRONGHOLD_POLICY_URL  = "http://127.0.0.1:8765"
$env:MAA_STRONGHOLD_POLICY_MODE = "record"   # 采集阶段用 record，接管决策用 rpc
$env:MAA_STRONGHOLD_WORKER_ID   = "maa-0"
```
