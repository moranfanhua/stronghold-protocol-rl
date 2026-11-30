"""Attribute-based generalizable feature encoder for low-sample real-game RL.

Encodes:
  - Economy, board, role balance, HP, equipment, active pact progress
  - Opening bans (banned operators, banned pacts, regulation bans) as generalizable impact features
  - Per-action semantic features (cost, tier, role, merge progress, pact match, ban conflict)
"""

from __future__ import annotations

from weishu_train.data.battle_data import PROFESSION_TO_IDX, PROFESSIONS, BattleDataCatalog
from weishu_train.data.strategy_catalog import ALL_CORE_PACTS, ALL_SUB_PACTS, lookup_strategy
from weishu_train.protocol import DeployCandidate, DeployState, PrepState, StrategyCandidate, StrategyPickState

MAX_SLOTS = 8
MAX_ROUNDS = 12

# Dimensions are fixed and explicitly exported so models & checkpoints stay compatible.
GLOBAL_FEAT_DIM = 34  # 26 scalar economy/board/HP/pact/ban/strategy features + 8 role counts
ACTION_FEAT_DIM = 33  # 7 action-type one-hot + 18 semantic/pact/ban/strategy features + 8 role one-hot
TILE_FEAT_DIM = 22    # 3 tile-group one-hot + 19 placement/swap features
STRATEGY_FEAT_DIM = 20  # Ban-aware strategy selection features (match bans/boss/elites + candidate status)


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, val))


class FeatureEncoder:
    def __init__(self, catalog: BattleDataCatalog) -> None:
        self.catalog = catalog

    def encode_global(self, state: PrepState) -> list[float]:
        role_counts = [0.0] * len(PROFESSIONS)
        tier_sum = 0.0
        elite_count = 0
        melee_count = 0
        ranged_count = 0
        medic_count = 0

        for occ in state.board_occ.values():
            tier_sum += max(0, occ.tier)
            if occ.elite:
                elite_count += 1
            meta = self.catalog.lookup(occ.name)
            if meta is not None:
                idx = PROFESSION_TO_IDX.get(meta.profession)
                if idx is not None:
                    role_counts[idx] += 1.0
                if meta.is_medic:
                    medic_count += 1
                if meta.is_melee:
                    melee_count += 1
                else:
                    ranged_count += 1

        board_size = len(state.board_occ)
        avg_tier = (tier_sum / board_size / 6.0) if board_size > 0 else 0.0
        gold = max(0, state.gold) if state.gold >= 0 else 0
        upg_cost = max(0, state.upgrade_cost) if state.upgrade_cost >= 0 else 0
        slots = max(0, state.slots_left) if state.slots_left >= 0 else 0
        hp_known = 1.0 if state.hp >= 0 else 0.0
        hp_ratio = _clamp(state.hp / max(1, state.max_hp)) if state.hp >= 0 else 1.0

        # Active pact summary
        pact_vals = sorted(state.active_pacts.values(), reverse=True)
        top_pact = _clamp(pact_vals[0] / 6.0) if pact_vals else 0.0
        second_pact = _clamp(pact_vals[1] / 6.0) if len(pact_vals) >= 2 else 0.0

        # Opening bans summary (generalizable impact rather than raw IDs)
        bans = state.opening_bans
        banned_opers = bans.banned_oper_names()
        banned_pacts = bans.banned_pact_names()
        banned_roles = bans.banned_role_names()
        medic_banned = 1.0 if (
            "MEDIC" in banned_roles
            or any((m := self.catalog.lookup(n)) is not None and m.is_medic for n in banned_opers)
        ) else 0.0

        strat_cost_norm = _clamp(state.strategy_cost / 10.0) if state.strategy_cost >= 0 else 0.0
        strat_charge_ratio = (
            _clamp(state.strategy_charge / max(1, state.strategy_charge_max))
            if state.strategy_charge_max > 0
            else 0.0
        )

        scalars = [
            _clamp(state.round / MAX_ROUNDS),
            _clamp(gold / 20.0),
            1.0 if state.maxed else 0.0,
            _clamp(upg_cost / 20.0),
            1.0 if (not state.maxed and state.upgrade_cost >= 0 and gold >= state.upgrade_cost) else 0.0,
            _clamp(slots / MAX_SLOTS),
            _clamp(board_size / MAX_SLOTS),
            _clamp(avg_tier),
            _clamp(elite_count / MAX_SLOTS),
            1.0 if medic_count > 0 else 0.0,
            _clamp(melee_count / MAX_SLOTS),
            _clamp(ranged_count / MAX_SLOTS),
            1.0 if state.is_opening else 0.0,
            1.0 if state.is_reward_shop else 0.0,
            hp_known,
            hp_ratio,
            _clamp(state.equip_count / 5.0),
            top_pact,
            second_pact,
            _clamp(len(banned_opers) / 8.0),
            _clamp((len(banned_pacts) + len(bans.regulation_bans)) / 6.0),
            medic_banned,
            1.0 if state.strategy_is_active else 0.0,
            1.0 if state.strategy_ready else 0.0,
            strat_cost_norm,
            strat_charge_ratio,
        ]
        norm_roles = [_clamp(c / 4.0) for c in role_counts]
        vec = scalars + norm_roles
        assert len(vec) == GLOBAL_FEAT_DIM
        return vec

    def encode_prep_action(self, state: PrepState, action_id: str) -> list[float]:
        gold = max(0, state.gold) if state.gold >= 0 else 0
        slots = max(0, state.slots_left) if state.slots_left >= 0 else 0

        has_medic = any(
            (meta := self.catalog.lookup(occ.name)) is not None and meta.is_medic
            for occ in state.board_occ.values()
        )
        valid_cards = [c for c in state.shop_cards if not c.empty and c.is_oper and c.cost >= 0]
        avg_shop_tier = (
            sum(max(0, c.tier) for c in valid_cards) / len(valid_cards) / 6.0 if valid_cards else 0.0
        )
        has_high_tier_in_shop = 1.0 if any(c.tier >= 5 for c in valid_cards) else 0.0

        sorted_pacts = sorted(state.active_pacts.items(), key=lambda kv: kv[1], reverse=True)
        main_pact = sorted_pacts[0][0] if sorted_pacts else ""
        sub_pact = sorted_pacts[1][0] if len(sorted_pacts) >= 2 else ""

        banned_opers = state.opening_bans.banned_oper_names()
        banned_pacts = state.opening_bans.banned_pact_names()
        banned_roles = state.opening_bans.banned_role_names()

        # [buy, upgrade, refresh, done, strategy_skill, freeze, sell]
        action_type = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        role_oh = [0.0] * len(PROFESSIONS)

        # 18 semantic scalars + 8 role one-hot = 26 -> +7 action_type = 33
        cost_norm = 0.0
        cost_ratio = 0.0
        is_free = 0.0
        tier_norm = 0.0
        rarity_norm = 0.0
        is_melee = 0.0
        is_medic = 0.0
        fills_missing_medic = 0.0
        in_squad = 0.0
        maa_prio_norm = 0.0
        is_substitute = 0.0
        owned_unmerged = 0.0
        would_promote = 0.0
        extra_context = 0.0
        matches_main_pact = 0.0
        matches_sub_pact = 0.0
        pact_is_banned = 0.0
        oper_or_role_banned = 0.0

        if action_id.startswith("buy:"):
            action_type[0] = 1.0
            slot_idx = int(action_id.split(":", 1)[1])
            card = next((c for c in state.shop_cards if c.slot_idx == slot_idx), None)
            if card is not None:
                c_cost = max(0, card.cost)
                cost_norm = _clamp(c_cost / 10.0)
                cost_ratio = _clamp(c_cost / max(1, gold)) if gold > 0 else 0.0
                is_free = 1.0 if c_cost == 0 else 0.0
                tier_norm = _clamp(card.tier / 6.0)
                meta = self.catalog.lookup(card.name)
                if meta is not None:
                    r_idx = PROFESSION_TO_IDX.get(meta.profession)
                    if r_idx is not None:
                        role_oh[r_idx] = 1.0
                    rarity_norm = _clamp(meta.rarity / 6.0)
                    is_melee = 1.0 if meta.is_melee else 0.0
                    is_medic = 1.0 if meta.is_medic else 0.0
                    fills_missing_medic = 1.0 if (meta.is_medic and not has_medic) else 0.0
                    maa_prio_norm = _clamp(meta.maa_priority / self.catalog.max_priority)
                    is_substitute = 1.0 if meta.is_substitute else 0.0
                    if meta.profession in banned_roles:
                        oper_or_role_banned = 1.0
                if card.name in banned_opers:
                    oper_or_role_banned = 1.0
                if card.pacts:
                    matches_main_pact = 1.0 if (main_pact and main_pact in card.pacts) else 0.0
                    matches_sub_pact = 1.0 if (sub_pact and sub_pact in card.pacts) else 0.0
                    pact_is_banned = 1.0 if any(p in banned_pacts for p in card.pacts) else 0.0
                in_squad = 1.0 if card.name in state.squad else 0.0
                p_entry = state.purchases.get(card.name)
                if p_entry is not None:
                    owned_unmerged = _clamp(p_entry.unmerged / 3.0)
                    would_promote = 1.0 if p_entry.unmerged >= 2 else 0.0
                extra_context = 1.0 if slots > 0 else 0.0

        elif action_id == "upgrade":
            action_type[1] = 1.0
            upg = max(0, state.upgrade_cost)
            cost_norm = _clamp(upg / 20.0)
            cost_ratio = _clamp(upg / max(1, gold)) if gold > 0 else 0.0
            extra_context = 1.0 - _clamp(state.round / MAX_ROUNDS)

        elif action_id == "refresh":
            action_type[2] = 1.0
            cost_norm = 0.1
            cost_ratio = _clamp(1.0 / max(1, gold)) if gold > 0 else 0.0
            tier_norm = avg_shop_tier
            extra_context = 1.0 - has_high_tier_in_shop

        elif action_id == "strategy_skill":
            action_type[4] = 1.0
            sc = max(0, state.strategy_cost) if state.strategy_cost >= 0 else 0
            cost_norm = _clamp(sc / 10.0)
            cost_ratio = _clamp(sc / max(1, gold)) if gold > 0 else 0.0
            is_free = 1.0 if state.strategy_cost == 0 else 0.0
            extra_context = (
                _clamp(state.strategy_charge / max(1, state.strategy_charge_max))
                if state.strategy_charge_max > 0
                else (1.0 if state.strategy_ready else 0.0)
            )

        elif action_id == "freeze":
            action_type[5] = 1.0
            tier_norm = avg_shop_tier
            extra_context = has_high_tier_in_shop

        elif action_id == "sell":
            action_type[6] = 1.0
            cost_norm = _clamp(gold / 20.0)
            extra_context = _clamp(len(state.board_occ) / MAX_SLOTS)

        else:  # "done"
            action_type[3] = 1.0
            cost_norm = _clamp(gold / 20.0)
            tier_norm = avg_shop_tier
            extra_context = _clamp(slots / MAX_SLOTS)

        scalars = [
            cost_norm,
            cost_ratio,
            is_free,
            tier_norm,
            rarity_norm,
            is_melee,
            is_medic,
            fills_missing_medic,
            in_squad,
            maa_prio_norm,
            is_substitute,
            owned_unmerged,
            would_promote,
            extra_context,
            matches_main_pact,
            matches_sub_pact,
            pact_is_banned,
            oper_or_role_banned,
        ]
        vec = action_type + scalars + role_oh
        assert len(vec) == ACTION_FEAT_DIM
        return vec

    def encode_prep_pair(self, state: PrepState, action_id: str) -> list[float]:
        return self.encode_global(state) + self.encode_prep_action(state, action_id)

    def encode_deploy_candidate(self, state: DeployState, cand: DeployCandidate) -> list[float]:
        group_oh = [
            1.0 if cand.group == "path" else 0.0,
            1.0 if cand.group == "safe" else 0.0,
            1.0 if cand.group == "rear" else 0.0,
        ]
        suffix = cand.tile_key[len(cand.group) :] if cand.tile_key.startswith(cand.group) else "0"
        tile_idx = int(suffix) if suffix.isdigit() else 0

        oper_meta = self.catalog.lookup(state.oper_name)
        occ_meta = self.catalog.lookup(cand.occupant_name) if not cand.empty else None

        oper_melee = 1.0 if (oper_meta and oper_meta.is_melee) else 0.0
        oper_medic = 1.0 if (oper_meta and oper_meta.is_medic) else 0.0
        oper_front = _clamp((oper_meta.front_priority + 1) / 4.0) if oper_meta else 0.25

        occ_melee = 1.0 if (occ_meta and occ_meta.is_melee) else 0.0
        occ_medic = 1.0 if (occ_meta and occ_meta.is_medic) else 0.0

        role_tile_match = 0.0
        if oper_melee > 0.5 and cand.group == "path":
            role_tile_match = 1.0
        elif oper_melee < 0.5 and cand.group == "safe":
            role_tile_match = 1.0
        elif cand.group == "rear":
            role_tile_match = 0.5

        tier_gain = _clamp((state.oper_tier - cand.occupant_tier + 6) / 12.0) if not cand.empty else 1.0
        elite_gain = 1.0 if (state.oper_elite and not cand.occupant_elite) else 0.0
        would_drop_elite = 1.0 if (not state.oper_elite and cand.occupant_elite) else 0.0

        board_size = len(state.board_occ)
        elite_count = sum(1 for o in state.board_occ.values() if o.elite)

        scalars = [
            _clamp(tile_idx / 4.0),
            1.0 if cand.empty else 0.0,
            1.0 if cand.promotion_pending else 0.0,
            _clamp(state.round / MAX_ROUNDS),
            _clamp(state.oper_tier / 6.0),
            1.0 if state.oper_elite else 0.0,
            oper_melee,
            oper_medic,
            oper_front,
            _clamp(cand.occupant_tier / 6.0) if not cand.empty else 0.0,
            1.0 if cand.occupant_elite else 0.0,
            occ_melee,
            occ_medic,
            role_tile_match,
            tier_gain,
            elite_gain,
            would_drop_elite,
            _clamp(state.slots_left / MAX_SLOTS),
            _clamp((board_size + elite_count) / (2.0 * MAX_SLOTS)),
        ]
        vec = group_oh + scalars
        assert len(vec) == TILE_FEAT_DIM
        return vec

    def encode_strategy_candidate(
        self,
        state: StrategyPickState,
        cand: StrategyCandidate,
    ) -> list[float]:
        """Encode one candidate strategy conditioned on 1/3 opening bans, enemies, and co-op picks."""
        banned_pacts = state.opening_bans.banned_pact_names()
        banned_opers = state.opening_bans.banned_oper_names()
        avail_core = set(state.available_core_pacts) if state.available_core_pacts else (set(ALL_CORE_PACTS) - banned_pacts)
        avail_sub = set(state.available_sub_pacts) if state.available_sub_pacts else (set(ALL_SUB_PACTS) - banned_pacts)

        req_pacts = list(cand.required_pacts)
        syn_pacts = list(cand.synergy_sub_pacts)
        is_pact_strat = 1.0 if (cand.category == "pact" or bool(req_pacts)) else 0.0
        disabled_by_ban = 1.0 if (
            cand.disabled_by_ban or any(p in banned_pacts for p in req_pacts)
        ) else 0.0
        req_pact_unbanned = 1.0 if (
            bool(req_pacts) and all(p in avail_core or p in avail_sub for p in req_pacts) and disabled_by_ban < 0.5
        ) else 0.0
        syn_ratio = (
            sum(1.0 for p in syn_pacts if p in avail_sub or p in avail_core) / len(syn_pacts)
            if syn_pacts
            else _clamp(len(avail_sub) / max(1, len(ALL_SUB_PACTS)))
        )

        # Check if any teammate already picked a strategy sharing the same core pact
        teammate_pacts: set[str] = set()
        for ts in state.teammate_strategies:
            teammate_pacts.update(lookup_strategy(ts).required_pacts)
        teammate_pact_conflict = 1.0 if (req_pacts and any(p in teammate_pacts for p in req_pacts)) else 0.0
        taken = 1.0 if (cand.taken_by_teammate or cand.name in state.teammate_strategies) else 0.0

        elites_joined = " ".join(state.elite_enemies)
        has_elem = 1.0 if "元素" in elites_joined else 0.0
        has_freq = 1.0 if "频次" in elites_joined else 0.0
        has_stealth = 1.0 if "隐匿" in elites_joined else 0.0
        has_revive = 1.0 if "复苏" in elites_joined else 0.0

        is_coop = 1.0 if "coop" in state.mode.lower() else 0.0
        cost_norm = _clamp(cand.active_cost / 10.0) if cand.active_cost >= 0 else 0.0

        vec = [
            # Match ban & enemy environment (9 dims)
            _clamp(len(avail_core) / max(1, len(ALL_CORE_PACTS))),
            _clamp(len(avail_sub) / max(1, len(ALL_SUB_PACTS))),
            _clamp(len(banned_pacts) / 15.0),
            _clamp(len(banned_opers) / 8.0),
            is_coop,
            _clamp(len(state.teammate_strategies) / 3.0),
            has_elem,
            has_freq,
            has_stealth,
            has_revive,
            # Candidate strategy & ban interaction (10 dims)
            is_pact_strat,
            disabled_by_ban,
            req_pact_unbanned,
            syn_ratio,
            taken,
            teammate_pact_conflict,
            1.0 if cand.is_active else 0.0,
            _clamp(cand.initial_hp / 30.0),
            cost_norm,
            1.0 if (disabled_by_ban < 0.5 and taken < 0.5) else 0.0,  # cleanly playable
        ]
        assert len(vec) == STRATEGY_FEAT_DIM
        return vec
