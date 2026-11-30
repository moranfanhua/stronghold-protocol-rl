# AGENTS.md

Guidelines for AI coding and annotation agents working in **stronghold-protocol-rl (`weishu-train`)**.

---

## 1. Project Mission & Hard Constraints

- **Real-game data only**: This project trains policies for original *Arknights* **Stronghold Protocol Season 3: Regulation (卫戍协议·规程)** using real-game trajectories (MAA `record` mode + annotated streamer VODs). **Never** reuse weights or policies pretrained on fan simulators (e.g., `Stronghold-RL`).
- **Stdlib-first core**: All core modules (`protocol.py`, `features/encoder.py`, `storage/`, `models/linear_scorer.py`, `server/app.py`, `scripts/import_manual.py`, and `tests/`) must remain runnable with **zero third-party dependencies** (PyTorch is strictly optional for GPU training; `pillow` + `imageio-ffmpeg` are only for video keyframe extraction).
- **No brittle OCR/CV video parsers**: Video-to-JSON conversion uses a two-pass keyframe extractor (`auto_extract_video.py`) followed by VLM visual annotation and strict catalog validation (`import_manual.py --strict-names`). Do not replace VLM annotation with fragile traditional OCR pipelines.
- **Keep MAA C++ untouched unless explicitly requested**: MAA bridge source lives in a separate repo (`D:\Documents\MaaAssistantArknights`, branch `feat/stronghold-rl-bridge`). Only modify `weishu_train/` and `maa_bridge/` here unless asked to update MAA itself.

---

## 2. Key Architecture & Invariants

| Module | Responsibility | Key Invariants |
| :--- | :--- | :--- |
| `weishu_train/protocol.py` | Typed dataclasses (`OpeningBans`, `StrategyPickState`, `PrepState`, `DeployState`) | `infer_legal_prep_actions` includes `"strategy_skill"` when `strategy_is_active and strategy_ready`. |
| `weishu_train/data/battle_data.py` | Loads MAA `battle_data.json`, `purchase.json`, `tiles.json` | Gracefully falls back to `BattleDataCatalog.empty()` if MAA root is absent. |
| `weishu_train/data/strategy_catalog.py` | Regulation strategy registry (`pact` vs `general`, `required_pacts`, active skill metadata) | `is_strategy_disabled_by_bans` derives red `StrategyDisabledMarker` status from `opening_bans.banned_pacts`. |
| `weishu_train/features/encoder.py` | Attribute-based generalizable feature vectors | Fixed dims: `GLOBAL_FEAT_DIM=34`, `ACTION_FEAT_DIM=33`, `TILE_FEAT_DIM=22`, `STRATEGY_FEAT_DIM=20`. Update tests if changed. |
| `weishu_train/storage/dataset.py` | Append-only JSONL + SQLite index | Always wrap `sqlite3.connect(...)` in `contextlib.closing(...)` to avoid Windows file locks. |
| `weishu_train/scripts/import_manual.py` | Compiles compact manual JSONs into standard episodes | Auto-tracks gold, 3-copy promotions, `discount_on_buy_pact`, and `strategy_ready` across `buy`/`sell`/`upgrade`/`refresh`/`strategy_skill`. |

---

## 3. Video-to-JSON Pipeline & Strict Format Constraints

When generating manual episode JSONs (`data/manual/p0XX_<slug>.json`) from videos:

### 3.1 Generation Pipeline (Never Skip Steps)
1. **Extract keyframes** via `auto_extract_video.py` / `batch_extract_videos.py` into `work/batch/p0XX_.../`:
   - Outputs `manifest.json`, `opening_info.jpg` (`1/3`), `strategy_select.jpg` (`2/3` 4-tile sheet), `squad_select.jpg` (`3/3` 2-tile sheet), `ending_settlement.jpg` (last-45s 6-tile sheet), `grids/r*_grid_*.jpg` (settled shop states), `grids/r*_drags_grid_*.jpg` (drag/equip highlights), and `prebattle/r*_board_*.jpg`.
2. **Annotate visually** following `templates/manual_episode.example.json` and `data/manual/p002_zima_ursus.json` (use unified naming `pNNN_<strategy>_<pact>.json`, e.g. `p001_mlynar_kazimierz.json`).
3. **Validate strictly before finishing**:
   - Subagents MUST run `--dry-run` only (NEVER write `data/index.sqlite` concurrently on Windows):
     ```powershell
     python -m weishu_train.scripts.import_manual data\manual\<file>.json --strict-names --dry-run
     ```
   - Only the coordinator rebuilds `data/index.sqlite` and `data/episodes/` sequentially after all annotations pass.

### 3.2 Mandatory JSON v2 Schema & Constraints
- **Top-level fields**: `source` (`"bilibili_BV..._P0XX"`), `worker_id`, `policy_name`, `theme` (`"Regulation"`), `mode` (`"coop_abyss"` / `"solo"`), `strategy`, `strategy_info`, `boss`, `elite_enemies`, `cleared` (bool), `max_hp` (int), `squad` (dict `{oper_name: tier}`, `{}` if none).
- **`opening_bans`** (must preserve 1280×720 `slot` and `pos` `[x, y, w, h]`):
  - `banned_pacts`: read `manifest.json` `ban_slots_detected` and cross-check against `opening_info.jpg` text. Core slots 0–9 are at `[47 + i*82, 204, 72, 72]`; sub slots 0–9 at `y=419`, slots 10–15 at `y=559`.
  - `banned_opers`: record any V/VI operator marked `本局禁用` in `squad_select.jpg` with `tier`, `slot`, `pos`.
- **`strategy_selection`** (`2/3 选择策略` — ban-aware):
  - Record `pick_order`, `teammate_strategies`, and `candidates` (8 pact strategies + key general strategies), setting `disabled_by_ban` (`StrategyDisabledMarker` red icon) and `taken_by_teammate` (`已被选择`). Never leave pact-ban coupling unmodeled.
- **`strategy_info`** (active vs passive):
  - Passive strategies: `{"skill_name": "...", "is_active": false}`.
  - Active strategies: include `is_active: true`, `skill_name`, `initial_cost`, `reset_cost`, `discount_on_buy_pact` (if any), `pos: [1192, 190, 79, 88]`, and per-round `strategy_skill: {"ready": bool, "cost": int}` + every `{"action": "strategy_skill", "cost": c, "gained_oper": "...", "after_cost": ..., "after_ready": ...}` step.
- **`rounds[]` shop & step grammar**:
  - `shop` cards: operators use shorthand `["干员名", cost, tier, ["盟约", ...]]`; equipments MUST be objects `{"name": "装备名", "cost": c, "tier": t, "is_oper": false}` (otherwise `--strict-names` treats them as operators and fails).
  - Regulation shop refresh cost is **`1` gold** (`{"action": "refresh", "refresh_cost": 1, "new_shop": [...]}`).
  - Promotion/reward popups use `{"action": "reward_pick", "slot": i, "reward_shop": [...]}` (costs `0`).
  - Equipment assignments use `{"action": "buy:i", "equip_to": "干员名"}` and are also mirrored in `final_board[].equips`.
  - Include 4–6 representative `final_board` (`[{"oper", "tile": [r, c], "tier", "elite", "dir", "equips"}]`) + `bench` (`["干员名", ...]`) snapshots per episode, always covering early, mid, and final boss rounds.
  - Round-start `gold` and `hp` must match the in-game HUD; `hp_delta` and `round_won` must match round-to-round HP changes (in co-op phase 2 pooled HP rounds, set `hp` directly to the HUD value).
- **Strict name validation & common 720p traps**:
  - Every operator name in `shop`, `new_shop`, `reward_shop`, `gained_oper`, `final_board` must exist in MAA `resource/battle_data.json`. When uncertain on 720p frames, query `BattleDataCatalog.from_maa_root(r'D:\Documents\MaaAssistantArknights')`.
  - Known 720p misreads to watch for: `冰酿` (not `冰河`), `旅骨` (not `旅者`), `锡人` (not `铁人`), `吉星`, `维式重锤` (not `锤式重锤`), `予愿安洁莉娜`.
- **Catalog enrichment**: Whenever a newly annotated video reveals exact `initial_hp`, `is_active`, `skill_name`, `active_cost`, or `required_pacts` for a strategy, update `weishu_train/data/strategy_catalog.py`.

---

## 4. Verification Checklist (Run Before Every Commit)

```powershell
# 1. Run full unit & end-to-end test suite
python -m unittest discover -s tests -v

# 2. Validate all manual JSONs strictly against MAA battle_data.json
python -m weishu_train.scripts.import_manual data\manual --strict-names --dry-run

# 3. Rebuild local dataset & inspect summary (when data/manual changed)
Remove-Item -Force -ErrorAction SilentlyContinue data\index.sqlite, data\episodes\*.jsonl
python -m weishu_train.scripts.import_manual data\manual --strict-names
python -m weishu_train.scripts.inspect_dataset
```

Never commit `work/`, `data/episodes/`, `data/index.sqlite`, or `checkpoints/` (all ignored in `.gitignore`).
