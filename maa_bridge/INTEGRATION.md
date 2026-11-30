# MAA `StrongholdProtocolTaskPlugin` 接入指南

本文档针对 `MaaAssistantArknights` `dev-v2`（commit `eed033f210` 及之后版本）。
因为 `MaaCore` 在 Windows 上已经链接了 `ws2_32` 且自带 `meojson/json.hpp`，所以接入 **不需要新增任何第三方库、不需要修改 `CMakeLists.txt`**。

---

## 1. 放入头文件

将本目录的 [`StrongholdPolicyClient.hpp`](./StrongholdPolicyClient.hpp) 复制到：

```text
MaaAssistantArknights/src/MaaCore/Task/Stronghold/StrongholdPolicyClient.hpp
```

---

## 2. 在 `StrongholdProtocolTaskPlugin.h` 增加成员

在 `StrongholdProtocolTaskPlugin` 类中增加（约 L290 附近）：

```cpp
#include "StrongholdPolicyClient.hpp"

// private 成员:
stronghold::StrongholdPolicyClient m_policy;
std::string m_episode_id;
```

并在 `StrongholdProtocolTaskPlugin::_run()` 开头调用：

```cpp
m_policy.configure_from_env();
```

> 使用环境变量启用，无需改动 `MaaWpfGui`：
> ```powershell
> $env:MAA_STRONGHOLD_POLICY_URL  = "http://127.0.0.1:8765"
> $env:MAA_STRONGHOLD_POLICY_MODE = "record"   # 先用 record 影子录制，训练后再改 rpc
> $env:MAA_STRONGHOLD_WORKER_ID   = "maa-0"
> ```

---

## 3. 序列化辅助函数（放入 `StrongholdProtocolTaskPlugin.cpp`）

直接把 MAA 已解析好的 `BoardState`、`ShopInfo`、`ShopCard` 打包成 JSON：

```cpp
static json::value serialize_stronghold_state(
    const std::string& worker_id,
    const std::string& episode_id,
    const std::string& strategy,
    int round,
    const StrongholdProtocolTaskPlugin::ShopInfo& shop,
    int slots_left,
    bool is_opening,
    bool is_reward_shop,
    const std::vector<StrongholdProtocolTaskPlugin::ShopCard>& cards,
    const StrongholdProtocolTaskPlugin::BoardState& board,
    const std::vector<std::string>& legal_actions)
{
    json::array shop_arr;
    for (size_t i = 0; i < cards.size(); ++i) {
        const auto& c = cards[i];
        shop_arr.emplace_back(json::object {
            { "slot_idx", static_cast<int>(i) },
            { "x", c.x },
            { "name", c.name },
            { "cost", c.cost },
            { "tier", c.tier },
            { "is_oper", c.is_oper },
            { "empty", c.empty },
        });
    }

    json::object occ_obj;
    for (const auto& [tile_key, info] : board.occ) {
        occ_obj[tile_key] = json::object {
            { "name", info.first },
            { "tier", info.second },
            { "elite", board.elite_tiles.contains(tile_key) },
            { "promotion_pending", board.promotion_tiles.contains(tile_key) },
        };
    }

    json::array bench_arr;
    for (const auto& slot : board.bench_roster) {
        bench_arr.emplace_back(json::object {
            { "name", slot.name.value_or("") },
            { "tier", slot.rank ? slot.rank->tier : 0 },
            { "elite", slot.rank ? slot.rank->elite : false },
            { "level_unread", slot.level_unread },
        });
    }

    json::object purchases_obj;
    for (const auto& [name, cnt] : board.purchases) {
        purchases_obj[name] = json::object {
            { "total", cnt.total },
            { "unmerged", cnt.unmerged },
            { "promotions", cnt.promotions },
        };
    }

    json::object squad_obj;
    for (const auto& [name, tier] : board.squad) {
        squad_obj[name] = tier;
    }

    json::array legal_arr;
    for (const auto& a : legal_actions) {
        legal_arr.emplace_back(a);
    }

    return json::object {
        { "worker_id", worker_id },
        { "episode_id", episode_id },
        { "strategy", strategy },
        { "round", round },
        { "gold", shop.gold.value_or(-1) },
        { "maxed", shop.maxed },
        { "upgrade_cost", shop.upgrade_cost.value_or(-1) },
        { "slots_left", slots_left },
        { "is_opening", is_opening },
        { "is_reward_shop", is_reward_shop },
        { "shop_cards", std::move(shop_arr) },
        { "board_occ", std::move(occ_obj) },
        { "bench", std::move(bench_arr) },
        { "purchases", std::move(purchases_obj) },
        { "squad", std::move(squad_obj) },
        { "legal_actions", std::move(legal_arr) },
    };
}
```

---

## 4. 四个核心 Hook 切入点

### Hook 1: 对局开始 (`pick_strategy` 选中策略后 / `prep_phase` 首回合)
当 `m_episode_id.empty()` 且进入新对局时调用：
```cpp
if (m_policy.enabled() && m_episode_id.empty()) {
    if (auto resp = m_policy.post_json("/episode/start", json::object {
            { "worker_id", m_policy.worker_id() },
            { "strategy", m_current_strategy },
            { "theme", "Regulation" },
            { "target", m_target },
        })) {
        m_episode_id = resp->get("episode_id", std::string());
    }
}
```

### Hook 2: 回合切换反馈 (`prep_phase` 入口，L1904 附近)
当 `board.round_done >= 1 && round > board.round_done` 时，说明上一回合战斗刚结束且活到了新回合：
```cpp
if (m_policy.enabled() && !m_episode_id.empty() && board.round_done >= 1 && round > board.round_done) {
    m_policy.post_json("/feedback/round", json::object {
        { "worker_id", m_policy.worker_id() },
        { "episode_id", m_episode_id },
        { "round", board.round_done },
        { "next_round", round },
        { "gold", shop.gold.value_or(-1) },
        { "slots_left", slots.value_or(-1) },
        { "board_size", static_cast<int>(board.occ.size()) },
        { "elite_count", static_cast<int>(board.elite_tiles.size()) },
    });
}
```

### Hook 3: 商店决策 (`prep_phase` 满级商店循环 L2113 附近 & 升级决策 L2025 附近)
- **`Record` 模式（先跑这个攒冷启动数据！）**：
  保持原有 `shop_pick` / `vacancy_pick` / `RefreshClick` 不变，只在做出决定后发一条：
  ```cpp
  m_policy.post_json("/record/transition", json::object {
      { "kind", "prep" },
      { "state", state_json },
      { "action", chosen_action_id }, // 如 "buy:2", "upgrade", "refresh", "done"
  });
  ```
- **`Rpc` 模式（模型接管）**：
  调用 `m_policy.post_json("/act/prep", state_json)`：
  - 返回 `{"action": "buy", "slot_idx": k}` → 走 `buy_and_deploy(board, cards[k], phase)`
  - 返回 `{"action": "upgrade"}` → 执行现有升级分支
  - 返回 `{"action": "refresh"}` → `ProcessTask(*this, { "StrongholdProtocol@RefreshClick" }).run()`
  - 返回 `{"action": "done"}` → 跳出商店循环进入准备就绪
  - 若请求超时/失败（返回 `std::nullopt`）→ **无缝回退 MAA 原生逻辑**，绝不卡死。

### Hook 4: 站位选择 (`choose_tile` L2484 附近) & 对局结算 (`handle_settlement` L3408 附近)
- **站位选择**：把 `tiles.path` / `tiles.safe` / `tiles.rear` 中所有合法候选格打包发往 `/act/deploy`（`Record` 模式在选定后发 `/record/transition` with `kind: "deploy"`）。
- **对局结算**（L3408 `callback(AsstMsg::SubTaskExtraInfo, info);` 之后）：
  ```cpp
  if (m_policy.enabled() && !m_episode_id.empty()) {
      m_policy.post_json("/feedback/match", json::object {
          { "worker_id", m_policy.worker_id() },
          { "episode_id", m_episode_id },
          { "cleared", cleared },
          { "final_round", std::max(1, board.round_done) },
          { "strategy", m_current_strategy },
          { "board_size", static_cast<int>(board.occ.size()) },
          { "elite_count", static_cast<int>(board.elite_tiles.size()) },
      });
      m_episode_id.clear();
  }
  ```

## 5. 「追随者们」回合选策略接口

MAA 在回合开始识别到策略候选弹窗后，可以在点击前调用 `POST /act/round_strategy`。`strategy` 填开局选择的策略，`round` 填当前回合，`candidates` 按界面顺序传入，`slot` 使用本次弹窗内唯一的非负整数。不可选的候选标记 `selectable: false`，省略时默认可选。

```json
{
  "worker_id": "maa-0",
  "episode_id": "ep-example",
  "strategy": "追随者们",
  "round": 4,
  "candidates": [
    {"slot": 0, "name": "候选策略 A", "selectable": false},
    {"slot": 1, "name": "候选策略 B"}
  ]
}
```

当前默认策略返回列表中第一个可选槽位，示例响应为 `{"ok": true, "episode_id": "ep-example", "round": 4, "slot": 1}`。`slot` 为 `null` 或请求失败时，由 MAA 原生逻辑处理。收到有效槽位后，MAA 仍需确认弹窗和槽位有效，再用本地坐标点击。

此接口只返回本次选择建议。`episode_id` 用于关联当前对局，调用接口不会创建对局或写入轨迹。后续可在策略后端覆盖 `BasePolicy.select_round_strategy`。

### 离线标注 JSON

手工样本在对应的 `rounds[]` 对象内加入可选的 `round_strategy_pick`。顶层 `strategy` 填开局选择的「追随者们」，候选按实机画面顺序填写，`chosen_slot` 填实选候选的槽位。以下名称仅用于说明格式。

```json
{
  "round_strategy_pick": {
    "candidates": [
      {"slot": 0, "name": "候选策略 A"},
      {"slot": 1, "name": "候选策略 B"}
    ],
    "chosen_slot": 1
  }
}
```

候选或结果无法从回放确认时，省略该回合的 `round_strategy_pick`。导入器校验实选槽位是否存在且可选，并将已标注的回合写入轨迹的 `round_strategy_pick_transitions`。
