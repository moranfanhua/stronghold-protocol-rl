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

## 3. Video Annotation & Multi-Agent Workflow Rules

When annotating extracted video folders (`work/batch/p0XX_...`) into `data/manual/p0XX_<slug>.json`:

1. **Reference schema**: Follow `templates/manual_episode.example.json` and `data/manual/p2_zima_ursus.json`.
2. **Capture all three opening phases**:
   - `opening_info.jpg` (`1/3 确认本局信息`): `boss`, `elite_enemies`, and `opening_bans.banned_pacts` (exact slot & `[x, y, w, h]` from `manifest.json` `ban_slots_detected`).
   - `strategy_select.jpg` (`2/3 选择策略`): `strategy`, `strategy_info` (`skill_name`, `is_active`, `initial_cost`, `reset_cost`, `discount_on_buy_pact`, `pos=[1192, 190, 79, 88]`), and `strategy_selection` (`pick_order`, `teammate_strategies`, `candidates` with `disabled_by_ban` & `taken_by_teammate`).
   - `squad_select.jpg` (`3/3 确定自选编队`): `squad` (picked V/VI ops) and `opening_bans.banned_opers` (any `本局禁用` ops with tier, slot, pos).
3. **Never write SQLite concurrently from subagents**:
   - Subagents MUST validate strictly with `--dry-run`:
     ```powershell
     python -m weishu_train.scripts.import_manual data\manual\<file>.json --strict-names --dry-run
     ```
   - Only the coordinator rebuilds `data/index.sqlite` and `data/episodes/` in a single sequential pass after all subagents finish.
4. **Common 720p Chinese name misreads** (always verify via `--strict-names` / `BattleDataCatalog`):
   - `冰酿` (not `冰河`), `旅骨` (not `旅者`), `锡人` (not `铁人`), `吉星`, `维式重锤` (not `锤式重锤`), `予愿安洁莉娜`.
5. **Enrich `strategy_catalog.py`**: Whenever a newly annotated video reveals exact `initial_hp`, `is_active`, `skill_name`, `active_cost`, or `required_pacts` for a strategy, update `weishu_train/data/strategy_catalog.py`.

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
