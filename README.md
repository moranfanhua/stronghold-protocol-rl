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
