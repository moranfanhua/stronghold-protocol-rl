"""Compile compact human-annotated streamer JSON files into standard weishu-train episodes.

Features:
  - Preserves opening_bans (banned_opers, banned_pacts, regulation_bans) with UI slot & pos/roi
  - Preserves observed round-start strategy candidates and the chosen slot
  - Automatically tracks gold, board_occ, purchases, promotions (3 copies -> elite), legal_actions
  - Validates operator names against MAA battle_data.json and catches economy / slot errors early
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from weishu_train.config import AppConfig
from weishu_train.data.battle_data import BattleDataCatalog
from weishu_train.data.strategy_catalog import (
    DEFAULT_PACT_STRATEGY_POOL,
    compute_available_pacts,
    is_strategy_disabled_by_bans,
    lookup_strategy,
)
from weishu_train.protocol import (
    BoardOccupant,
    DeployCandidate,
    DeployState,
    OpeningBans,
    PrepState,
    PurchaseEntry,
    RoundStrategyPickState,
    ShopCard,
    StrategyCandidate,
    StrategyPickState,
    infer_legal_prep_actions,
)
from weishu_train.storage.dataset import EpisodeDataset


def _parse_shop_entry(raw: Any, slot_idx: int) -> ShopCard:
    if isinstance(raw, list):
        # Shorthand: [name, cost, tier] or [name, cost, tier, [pacts...]]
        name = str(raw[0])
        cost = int(raw[1]) if len(raw) > 1 else 0
        tier = int(raw[2]) if len(raw) > 2 else max(1, min(6, cost))
        pacts = [str(p) for p in raw[3]] if len(raw) > 3 and isinstance(raw[3], list) else []
        return ShopCard(
            slot_idx=slot_idx,
            x=260 + slot_idx * 160,
            name=name,
            cost=cost,
            tier=tier,
            is_oper=True,
            empty=False,
            pacts=pacts,
        )
    if isinstance(raw, dict):
        d = dict(raw)
        d.setdefault("slot_idx", slot_idx)
        d.setdefault("x", 260 + slot_idx * 160)
        return ShopCard.from_dict(d, slot_idx)
    raise ValueError(f"Invalid shop card entry at slot {slot_idx}: {raw!r}")


def _parse_round_strategy_pick(
    raw: Any,
    *,
    strategy: str,
    round_num: int,
    worker_id: str,
    episode_id: str,
) -> dict[str, Any]:
    try:
        if not isinstance(raw, dict):
            raise ValueError("expected an object")
        state = RoundStrategyPickState.from_dict(
            {
                "strategy": strategy,
                "round": round_num,
                "worker_id": worker_id,
                "episode_id": episode_id,
                "candidates": raw.get("candidates"),
            }
        )
        chosen = state.selectable_candidate(raw.get("chosen_slot"))
        if chosen is None:
            raise ValueError("chosen_slot must identify a selectable candidate")
    except ValueError as exc:
        raise ValueError(f"Round {round_num} round_strategy_pick: {exc}") from exc

    return {
        "ts": time.time(),
        "round": round_num,
        "state": state.to_dict(),
        "chosen_slot": chosen.slot,
        "chosen_strategy": chosen.name,
    }


def compile_manual_episode(
    raw: dict[str, Any],
    catalog: BattleDataCatalog,
    strict_names: bool = False,
) -> dict[str, Any]:
    """Expand a compact manual JSON dict into a full weishu-train episode dict."""
    worker_id = str(raw.get("worker_id", "manual"))
    source = str(raw.get("source", "manual"))
    policy_name = str(raw.get("policy_name", "human_streamer"))
    strategy = str(raw.get("strategy", ""))
    strategy_info = raw.get("strategy_info", {}) if isinstance(raw.get("strategy_info"), dict) else {}
    strategy_is_active = bool(strategy_info.get("is_active", False))
    strategy_pos_raw = strategy_info.get("pos", [1192, 190, 79, 88])
    strategy_pos = [int(v) for v in strategy_pos_raw] if isinstance(strategy_pos_raw, list) else [1192, 190, 79, 88]
    strategy_cost_discount_pact = str(strategy_info.get("discount_on_buy_pact", ""))
    strategy_reset_cost = int(strategy_info.get("reset_cost", -1))
    theme = str(raw.get("theme", "Regulation"))
    map_id = str(raw.get("map_id", ""))
    cleared = bool(raw.get("cleared", False))
    max_hp = int(raw.get("max_hp", 30))

    # Squad accepts either dict {"维什戴尔": 6} or list ["维什戴尔", "陈"]
    squad_raw = raw.get("squad", {})
    if isinstance(squad_raw, list):
        squad = {str(name): 6 for name in squad_raw}
    else:
        squad = {str(k): int(v) for k, v in squad_raw.items()}

    opening_bans = OpeningBans.from_dict(raw.get("opening_bans"))
    banned_pact_set = opening_bans.banned_pact_names()
    avail_core_pacts, avail_sub_pacts = compute_available_pacts(banned_pact_set)

    # Build ban-aware `2/3 选择策略` transition (explicitly modeling ban -> strategy coupling)
    strat_sel_raw = raw.get("strategy_selection") if isinstance(raw.get("strategy_selection"), dict) else {}
    teammate_strategies = [str(s) for s in strat_sel_raw.get("teammate_strategies", []) if s]
    cand_raw_list = strat_sel_raw.get("candidates")
    if not isinstance(cand_raw_list, list) or not cand_raw_list:
        default_names = list(DEFAULT_PACT_STRATEGY_POOL)
        if strategy and strategy not in default_names:
            default_names.append(strategy)
        cand_raw_list = [{"name": n} for n in default_names]

    strategy_candidates: list[StrategyCandidate] = []
    seen_cands: set[str] = set()
    for idx_c, c_raw in enumerate(cand_raw_list):
        if isinstance(c_raw, str):
            c_dict: dict[str, Any] = {"name": c_raw}
        elif isinstance(c_raw, dict):
            c_dict = dict(c_raw)
        else:
            continue
        c_name = str(c_dict.get("name", "")).strip()
        if not c_name or c_name in seen_cands:
            continue
        seen_cands.add(c_name)
        meta_s = lookup_strategy(c_name)
        inferred_disabled, _ = is_strategy_disabled_by_bans(c_name, banned_pact_set)
        disabled_flag = bool(c_dict["disabled_by_ban"]) if "disabled_by_ban" in c_dict else inferred_disabled
        taken_flag = bool(c_dict.get("taken_by_teammate", c_name in teammate_strategies))
        req_pacts = [str(p) for p in c_dict.get("required_pacts", meta_s.required_pacts) if p]
        syn_pacts = [str(p) for p in c_dict.get("synergy_sub_pacts", meta_s.synergy_sub_pacts) if p]
        pos_raw = c_dict.get("pos", [])
        strategy_candidates.append(
            StrategyCandidate(
                name=c_name,
                category=str(c_dict.get("category", meta_s.category)),
                required_pacts=req_pacts,
                synergy_sub_pacts=syn_pacts,
                is_active=bool(c_dict.get("is_active", meta_s.is_active)),
                initial_hp=int(c_dict.get("initial_hp", meta_s.initial_hp)),
                active_cost=int(c_dict.get("active_cost", meta_s.active_cost)),
                disabled_by_ban=disabled_flag,
                taken_by_teammate=taken_flag,
                slot=int(c_dict.get("slot", idx_c)),
                pos=[int(v) for v in pos_raw] if isinstance(pos_raw, (list, tuple)) else [],
            )
        )
    if strategy and strategy not in seen_cands:
        meta_s = lookup_strategy(strategy)
        inferred_disabled, _ = is_strategy_disabled_by_bans(strategy, banned_pact_set)
        strategy_candidates.append(
            StrategyCandidate(
                name=strategy,
                category=meta_s.category,
                required_pacts=list(meta_s.required_pacts),
                synergy_sub_pacts=list(meta_s.synergy_sub_pacts),
                is_active=meta_s.is_active,
                initial_hp=meta_s.initial_hp,
                active_cost=meta_s.active_cost,
                disabled_by_ban=inferred_disabled,
                taken_by_teammate=False,
                slot=len(strategy_candidates),
            )
        )

    chosen_disabled, chosen_banned_pacts = is_strategy_disabled_by_bans(strategy, banned_pact_set)
    strategy_pick_state = StrategyPickState(
        worker_id=worker_id,
        mode=str(raw.get("mode", "coop_abyss")),
        map_id=map_id,
        boss=str(raw.get("boss", "")),
        elite_enemies=[str(e) for e in raw.get("elite_enemies", []) if e],
        opening_bans=opening_bans,
        available_core_pacts=avail_core_pacts,
        available_sub_pacts=avail_sub_pacts,
        teammate_strategies=teammate_strategies,
        candidates=strategy_candidates,
    )
    strategy_pick_transition = {
        "ts": time.time(),
        "state": strategy_pick_state.to_dict(),
        "chosen_strategy": strategy,
        "chosen_disabled_by_ban": chosen_disabled,
        "chosen_banned_pacts": chosen_banned_pacts,
        "policy_name": policy_name,
        "source": source,
    }
    all_tiles = catalog.get_all_tiles() or [
        ("path0", "path", 872, 233),
        ("path1", "path", 883, 297),
        ("path2", "path", 995, 439),
        ("safe0", "safe", 802, 297),
        ("safe1", "safe", 810, 365),
        ("safe2", "safe", 894, 365),
        ("safe3", "safe", 907, 439),
        ("rear0", "rear", 795, 233),
    ]
    max_slots = len(all_tiles)

    board_occ: dict[str, BoardOccupant] = {}
    purchases: dict[str, PurchaseEntry] = {}
    prep_transitions: list[dict[str, Any]] = []
    deploy_transitions: list[dict[str, Any]] = []
    equip_transitions: list[dict[str, Any]] = []
    round_strategy_pick_transitions: list[dict[str, Any]] = []
    strategy_skill_transitions: list[dict[str, Any]] = []
    board_snapshots: list[dict[str, Any]] = []
    round_feedbacks: list[dict[str, Any]] = []

    rounds_raw = raw.get("rounds", [])
    if not rounds_raw:
        raise ValueError("Manual episode JSON must contain a non-empty 'rounds' array")

    ep_id = str(raw.get("episode_id") or EpisodeDataset.new_episode_id(worker_id))
    final_round = 1
    current_hp = max_hp
    maxed = False
    strat_ready = False
    strat_cost = int(strategy_info.get("initial_cost", -1))
    strat_charge = int(strategy_info.get("initial_charge", 0))
    strat_charge_max = int(strategy_info.get("charge_max", 0))

    for r_idx, r_data in enumerate(rounds_raw):
        round_num = int(r_data.get("round", r_idx + 1))
        final_round = round_num
        if "round_strategy_pick" in r_data:
            round_strategy_pick_transitions.append(
                _parse_round_strategy_pick(
                    r_data["round_strategy_pick"],
                    strategy=strategy,
                    round_num=round_num,
                    worker_id=worker_id,
                    episode_id=ep_id,
                )
            )
        gold = int(r_data.get("gold", 0))
        if "hp" in r_data:
            current_hp = int(r_data["hp"])
        if "maxed" in r_data:
            maxed = bool(r_data["maxed"])
        upgrade_cost = int(r_data.get("upgrade_cost", -1 if maxed else 4))
        equip_count = int(r_data.get("equip_count", 0))
        is_reward = bool(r_data.get("reward_shop", False))
        active_pacts = {str(k): int(v) for k, v in r_data.get("active_pacts", {}).items()}
        if isinstance(r_data.get("strategy_skill"), dict):
            sk = r_data["strategy_skill"]
            strategy_is_active = True
            if "ready" in sk:
                strat_ready = bool(sk["ready"])
            if "cost" in sk:
                strat_cost = int(sk["cost"])
            if "charge" in sk:
                strat_charge = int(sk["charge"])
            if "charge_max" in sk:
                strat_charge_max = int(sk["charge_max"])
        cards = [_parse_shop_entry(c, i) for i, c in enumerate(r_data.get("shop", []))]

        if strict_names and catalog.by_name:
            for c in cards:
                if c.is_oper and c.name and catalog.lookup(c.name) is None:
                    raise ValueError(f"Round {round_num}: unknown operator name '{c.name}' (not in battle_data.json)")

        for step_raw in r_data.get("steps", []):
            if isinstance(step_raw, str):
                step_obj: dict[str, Any] = {"action": step_raw}
            elif isinstance(step_raw, dict):
                step_obj = step_raw
            else:
                raise ValueError(f"Round {round_num}: invalid step {step_raw!r}")

            action_id = str(step_obj.get("action", "done"))
            slots_left = max(0, max_slots - len(board_occ))
            state = PrepState(
                worker_id=worker_id,
                map_id=map_id,
                strategy=strategy,
                strategy_is_active=strategy_is_active,
                strategy_ready=strat_ready,
                strategy_cost=strat_cost,
                strategy_charge=strat_charge,
                strategy_charge_max=strat_charge_max,
                strategy_pos=list(strategy_pos),
                round=round_num,
                gold=gold,
                hp=current_hp,
                max_hp=max_hp,
                maxed=maxed,
                upgrade_cost=upgrade_cost,
                slots_left=slots_left,
                equip_count=equip_count,
                is_opening=(round_num == 1 and len(board_occ) < 2),
                is_reward_shop=is_reward,
                active_pacts=dict(active_pacts),
                opening_bans=opening_bans,
                shop_cards=[ShopCard.from_dict(c.__dict__, c.slot_idx) for c in cards],
                board_occ={k: BoardOccupant.from_dict(v.__dict__) for k, v in board_occ.items()},
                bench=[],
                purchases={k: PurchaseEntry.from_dict(v.__dict__) for k, v in purchases.items()},
                squad=dict(squad),
                legal_actions=[],
            )
            state.legal_actions = infer_legal_prep_actions(state)
            if action_id not in state.legal_actions:
                state.legal_actions.append(action_id)

            prep_transitions.append(
                {
                    "ts": time.time(),
                    "round": round_num,
                    "state": state.to_dict(),
                    "action_id": action_id,
                    "log_prob": 0.0,
                    "value": 0.0,
                    "policy_name": policy_name,
                    "source": source,
                }
            )

            # Advance simulated state according to the annotated action
            if action_id == "upgrade":
                if upgrade_cost >= 0:
                    gold = max(0, gold - upgrade_cost)
                if "after_maxed" in step_obj:
                    maxed = bool(step_obj["after_maxed"])
                if "after_upgrade_cost" in step_obj:
                    upgrade_cost = int(step_obj["after_upgrade_cost"])
                if strategy_is_active and strat_cost >= 0:
                    strat_ready = gold >= strat_cost
            elif action_id == "refresh":
                refresh_cost = int(step_obj.get("refresh_cost", 1))
                gold = max(0, gold - refresh_cost)
                if strategy_is_active and strat_cost >= 0:
                    strat_ready = gold >= strat_cost
                if "new_shop" in step_obj:
                    cards = [_parse_shop_entry(c, i) for i, c in enumerate(step_obj["new_shop"])]
                    if strict_names and catalog.by_name:
                        for c in cards:
                            if c.is_oper and c.name and catalog.lookup(c.name) is None:
                                raise ValueError(f"Round {round_num} refresh: unknown operator name '{c.name}'")
            elif action_id == "freeze":
                pass
            elif action_id == "strategy_skill":
                strategy_is_active = True
                used_cost = int(step_obj.get("cost", strat_cost if strat_cost >= 0 else 0))
                if used_cost > 0:
                    gold = max(0, gold - used_cost)
                gained_oper = str(step_obj.get("gained_oper", ""))
                if strict_names and catalog.by_name and gained_oper and catalog.lookup(gained_oper) is None:
                    raise ValueError(f"Round {round_num} strategy_skill: unknown gained_oper '{gained_oper}'")
                if gained_oper:
                    p_g = purchases.setdefault(gained_oper, PurchaseEntry())
                    p_g.total += 1
                    p_g.unmerged += 1
                strategy_skill_transitions.append(
                    {
                        "ts": time.time(),
                        "round": round_num,
                        "strategy": strategy,
                        "cost": used_cost,
                        "tile": step_obj.get("tile"),
                        "gained_oper": gained_oper,
                        "pos": list(strategy_pos),
                        "policy_name": policy_name,
                        "source": source,
                    }
                )
                if "after_cost" in step_obj:
                    strat_cost = int(step_obj["after_cost"])
                elif strategy_reset_cost >= 0:
                    strat_cost = strategy_reset_cost
                if "after_charge" in step_obj:
                    strat_charge = int(step_obj["after_charge"])
                if "after_ready" in step_obj:
                    strat_ready = bool(step_obj["after_ready"])
                else:
                    strat_ready = strat_cost >= 0 and gold >= strat_cost
            elif action_id == "sell":
                gold += int(step_obj.get("gold_gain", 1))
                sold_tile = step_obj.get("tile")
                if sold_tile and str(sold_tile) in board_occ:
                    del board_occ[str(sold_tile)]
                if strategy_is_active and strat_cost >= 0:
                    strat_ready = gold >= strat_cost
            elif action_id == "reward_pick" and "reward_shop" in step_obj:
                # Record an inline promotion-reward choice transition
                rew_cards = [_parse_shop_entry(c, i) for i, c in enumerate(step_obj["reward_shop"])]
                if strict_names and catalog.by_name:
                    for c in rew_cards:
                        if c.is_oper and c.name and catalog.lookup(c.name) is None:
                            raise ValueError(f"Round {round_num} reward_shop: unknown operator name '{c.name}'")
                pick_slot = int(step_obj.get("slot", 0))
                rew_state = PrepState(
                    worker_id=worker_id,
                    strategy=strategy,
                    round=round_num,
                    gold=gold,
                    hp=current_hp,
                    max_hp=max_hp,
                    maxed=maxed,
                    upgrade_cost=upgrade_cost,
                    slots_left=max(0, max_slots - len(board_occ)),
                    equip_count=equip_count,
                    is_opening=False,
                    is_reward_shop=True,
                    active_pacts=dict(active_pacts),
                    opening_bans=opening_bans,
                    shop_cards=rew_cards,
                    board_occ={k: BoardOccupant.from_dict(v.__dict__) for k, v in board_occ.items()},
                    bench=[],
                    purchases={k: PurchaseEntry.from_dict(v.__dict__) for k, v in purchases.items()},
                    squad=dict(squad),
                    legal_actions=[f"buy:{c.slot_idx}" for c in rew_cards],
                )
                # Replace the generic reward_pick placeholder we appended above with the real reward transition
                prep_transitions[-1] = {
                    "ts": time.time(),
                    "round": round_num,
                    "state": rew_state.to_dict(),
                    "action_id": f"buy:{pick_slot}",
                    "log_prob": 0.0,
                    "value": 0.0,
                    "policy_name": policy_name,
                    "source": source,
                }
                picked = next((c for c in rew_cards if c.slot_idx == pick_slot), None)
                if picked is not None:
                    p_e = purchases.setdefault(picked.name, PurchaseEntry())
                    p_e.total += 1
                    p_e.unmerged += 1
                    if step_obj.get("deploy"):
                        board_occ[str(step_obj["deploy"])] = BoardOccupant(
                            name=picked.name, tier=picked.tier, elite=False
                        )
            elif action_id.startswith("buy:"):
                slot_idx = int(action_id.split(":", 1)[1])
                card = next((c for c in cards if c.slot_idx == slot_idx), None)
                if card is None:
                    raise ValueError(f"Round {round_num}: buy slot {slot_idx} out of range")
                if card.cost > 0:
                    gold = max(0, gold - card.cost)
                card.empty = True
                # Auto-apply active strategy cost discount when buying matching pact (e.g. 怒潮凛冬 + 乌萨斯)
                if strategy_cost_discount_pact and strategy_cost_discount_pact in card.pacts and strat_cost > 0:
                    strat_cost = max(0, strat_cost - 1)
                if "after_strategy_cost" in step_obj:
                    strat_cost = int(step_obj["after_strategy_cost"])
                if "after_strategy_ready" in step_obj:
                    strat_ready = bool(step_obj["after_strategy_ready"])
                elif strategy_is_active and strat_cost >= 0:
                    strat_ready = gold >= strat_cost
                if not card.is_oper:
                    equip_count += 1
                    equip_to = step_obj.get("equip_to")
                    if equip_to:
                        equip_transitions.append(
                            {
                                "ts": time.time(),
                                "round": round_num,
                                "equip_name": card.name,
                                "equip_tier": card.tier,
                                "target_oper": str(equip_to),
                                "board_opers": [o.name for o in board_occ.values()],
                                "policy_name": policy_name,
                                "source": source,
                            }
                        )
                        for occ in board_occ.values():
                            if occ.name == str(equip_to) and card.name not in occ.equips:
                                occ.equips.append(card.name)
                                break
                    continue

                p_entry = purchases.setdefault(card.name, PurchaseEntry())
                p_entry.total += 1
                p_entry.unmerged += 1
                elite = False
                if p_entry.unmerged >= 3:
                    p_entry.unmerged -= 3
                    p_entry.promotions += 1
                    elite = True

                deploy_tile = step_obj.get("deploy")
                if deploy_tile:
                    candidates = [
                        DeployCandidate(
                            tile_key=tk,
                            group=grp,
                            x=tx,
                            y=ty,
                            empty=tk not in board_occ,
                            occupant_name=board_occ[tk].name if tk in board_occ else "",
                            occupant_tier=board_occ[tk].tier if tk in board_occ else 0,
                            occupant_elite=board_occ[tk].elite if tk in board_occ else False,
                        )
                        for tk, grp, tx, ty in all_tiles
                    ]
                    dep_state = DeployState(
                        worker_id=worker_id,
                        map_id=map_id,
                        round=round_num,
                        oper_name=card.name,
                        oper_tier=card.tier,
                        oper_elite=elite,
                        slots_left=slots_left,
                        board_occ={k: BoardOccupant.from_dict(v.__dict__) for k, v in board_occ.items()},
                        candidates=candidates,
                    )
                    deploy_transitions.append(
                        {
                            "ts": time.time(),
                            "round": round_num,
                            "state": dep_state.to_dict(),
                            "tile_key": str(deploy_tile),
                            "score": 0.0,
                            "policy_name": policy_name,
                            "source": source,
                        }
                    )
                    board_occ[str(deploy_tile)] = BoardOccupant(name=card.name, tier=card.tier, elite=elite)
            elif action_id == "done":
                break

        # Optional end-of-prep full board & bench snapshot (for 2D placement + equipment training)
        if "final_board" in r_data or "bench" in r_data:
            fb_units = []
            new_occ: dict[str, BoardOccupant] = {}
            for unit in r_data.get("final_board", []):
                oper_name = str(unit.get("oper", unit.get("name", "")))
                if strict_names and catalog.by_name and oper_name and catalog.lookup(oper_name) is None:
                    raise ValueError(f"Round {round_num} final_board: unknown operator name '{oper_name}'")
                tile_raw = unit.get("tile", "")
                tile_key = (
                    f"r{tile_raw[0]}c{tile_raw[1]}"
                    if isinstance(tile_raw, list) and len(tile_raw) >= 2
                    else str(tile_raw)
                )
                occ_obj = BoardOccupant(
                    name=oper_name,
                    tier=int(unit.get("tier", 1)),
                    elite=bool(unit.get("elite", False)),
                    direction=str(unit.get("dir", unit.get("direction", ""))),
                    equips=[str(e) for e in unit.get("equips", []) if e],
                )
                new_occ[tile_key] = occ_obj
                fb_units.append(
                    {
                        "oper": oper_name,
                        "tile": tile_raw,
                        "tile_key": tile_key,
                        "dir": occ_obj.direction,
                        "tier": occ_obj.tier,
                        "elite": occ_obj.elite,
                        "equips": occ_obj.equips,
                    }
                )
            if new_occ:
                board_occ = new_occ
            bench_list = [str(b) for b in r_data.get("bench", []) if b]
            board_snapshots.append(
                {
                    "round": round_num,
                    "final_board": fb_units,
                    "bench": bench_list,
                    "round_won": r_data.get("round_won"),
                    "hp_delta": int(r_data.get("hp_delta", 0)),
                }
            )

        # Round battle feedback
        hp_delta = int(r_data.get("hp_delta", 0))
        current_hp = max(0, current_hp + hp_delta)
        round_feedbacks.append(
            {
                "worker_id": worker_id,
                "round": round_num,
                "next_round": round_num + 1,
                "round_won": r_data.get("round_won"),
                "hp": current_hp,
                "hp_delta": hp_delta,
                "gold": gold,
                "slots_left": max(0, max_slots - len(board_occ)),
                "board_size": len(board_occ),
                "elite_count": sum(1 for o in board_occ.values() if o.elite),
            }
        )

    episode = {
        "episode_id": ep_id,
        "worker_id": worker_id,
        "strategy": strategy,
        "theme": theme,
        "map_id": map_id,
        "target": int(raw.get("target", 3)),
        "policy_name": policy_name,
        "opening_bans": opening_bans.to_dict(),
        "strategy_pick_transition": strategy_pick_transition,
        "started_at": time.time(),
        "ended_at": time.time(),
        "cleared": cleared,
        "final_round": final_round,
        "prep_transitions": prep_transitions,
        "deploy_transitions": deploy_transitions,
        "equip_transitions": equip_transitions,
        "strategy_skill_transitions": strategy_skill_transitions,
        "board_snapshots": board_snapshots,
        "round_feedbacks": round_feedbacks,
        "meta": {"source": source, "manual": True, "strategy_info": strategy_info},
    }
    if round_strategy_pick_transitions:
        episode["round_strategy_pick_transitions"] = round_strategy_pick_transitions
    return episode


def main() -> None:
    parser = argparse.ArgumentParser(description="Import manual streamer JSON episodes into weishu-train dataset")
    parser.add_argument("inputs", nargs="+", help="One or more manual JSON files (or directories of *.json)")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--strict-names", action="store_true", help="Fail if any operator name is not in battle_data.json")
    parser.add_argument("--dry-run", action="store_true", help="Validate & compile without saving to dataset")
    args = parser.parse_args()

    cfg = AppConfig.load(args.config)
    catalog = BattleDataCatalog.from_maa_root(cfg.maa_root)
    dataset = EpisodeDataset(cfg.data_dir, reward_cfg=cfg.reward)

    files: list[Path] = []
    for inp in args.inputs:
        p = Path(inp)
        if p.is_dir():
            files.extend(sorted(p.glob("*.json")))
        else:
            files.append(p)

    imported = []
    for f in files:
        raw = json.loads(f.read_text(encoding="utf-8"))
        ep = compile_manual_episode(raw, catalog, strict_names=args.strict_names)
        if not args.dry_run:
            saved = dataset.save_episode(ep)
            imported.append(
                {
                    "file": str(f),
                    "episode_id": saved["episode_id"],
                    "cleared": saved["cleared"],
                    "prep_steps": len(saved["prep_transitions"]),
                    "deploy_steps": len(saved["deploy_transitions"]),
                    "total_return": saved["total_return"],
                    "opening_bans": saved["opening_bans"],
                }
            )
        else:
            imported.append(
                {
                    "file": str(f),
                    "episode_id": ep["episode_id"],
                    "valid": True,
                    "prep_steps": len(ep["prep_transitions"]),
                    "deploy_steps": len(ep["deploy_transitions"]),
                    "opening_bans": ep["opening_bans"],
                }
            )
    print(json.dumps(imported, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
