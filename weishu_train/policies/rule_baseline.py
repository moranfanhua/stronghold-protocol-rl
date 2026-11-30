"""Python mirror of MAA's StrongholdProtocolTaskPlugin heuristic policy.

Used for:
  1. Verifying the MAA <-> Python RPC loop end-to-end before training any model
  2. Safe fallback when a checkpoint is missing or exploration needs a baseline
"""

from __future__ import annotations

from weishu_train.data.battle_data import BattleDataCatalog
from weishu_train.policies.base import BasePolicy, parse_prep_action_id
from weishu_train.protocol import (
    DeployActionResponse,
    DeployCandidate,
    DeployState,
    PrepActionResponse,
    PrepState,
)

MIN_GOLD_TO_REFRESH = 4


class RuleBaselinePolicy(BasePolicy):
    def __init__(self, catalog: BattleDataCatalog) -> None:
        self.catalog = catalog
        self.name = "rule_baseline"

    def _has_field_medic(self, state: PrepState) -> bool:
        for occ in state.board_occ.values():
            meta = self.catalog.lookup(occ.name)
            if meta and meta.is_medic:
                return True
        return False

    def select_prep(self, state: PrepState) -> PrepActionResponse:
        legal = state.legal_actions or ["done"]

        # 1. Reward shop: always pick highest-priority free card
        if state.is_reward_shop:
            best_id = self._pick_best_buy(state, legal, allow_low_tier=True)
            return self._wrap_prep(state, best_id or legal[0])

        # 2. Not maxed: upgrade whenever affordable
        if not state.maxed and "upgrade" in legal:
            return self._wrap_prep(state, "upgrade")

        # 3. Buy high-tier / squad / priority cards (or opening cards)
        allow_low = (not state.maxed) or state.is_opening
        best_buy = self._pick_best_buy(state, legal, allow_low_tier=allow_low)
        if best_buy is not None:
            return self._wrap_prep(state, best_buy)

        # 4. Maxed & enough gold -> refresh
        if state.maxed and "refresh" in legal and (state.gold < 0 or state.gold >= MIN_GOLD_TO_REFRESH):
            return self._wrap_prep(state, "refresh")

        # 5. Vacancy fill with leftover gold (< 4) when slots remain
        if state.slots_left > 0 and state.gold > 0:
            vac = self._pick_best_buy(state, legal, allow_low_tier=True)
            if vac is not None:
                return self._wrap_prep(state, vac)

        return self._wrap_prep(state, "done" if "done" in legal else legal[-1])

    def _pick_best_buy(self, state: PrepState, legal: list[str], allow_low_tier: bool) -> str | None:
        missing_medic = not self._has_field_medic(state)
        best_id: str | None = None
        best_score: tuple[int, int, int, int, int] | None = None

        for aid in legal:
            if not aid.startswith("buy:"):
                continue
            slot_idx = int(aid.split(":", 1)[1])
            card = next((c for c in state.shop_cards if c.slot_idx == slot_idx), None)
            if card is None or card.empty or not card.is_oper:
                continue
            free = card.cost == 0
            if not free and not allow_low_tier and card.tier < 5:
                continue

            meta = self.catalog.lookup(card.name)
            prio = meta.maa_priority if meta else 0
            is_sub = meta.is_substitute if meta else False
            is_medic = meta.is_medic if meta else False

            if prio > 0:
                group = 6
            elif card.name in state.squad:
                group = 5 if state.squad[card.name] == 6 else 4
            elif card.tier == 6:
                group = 3
            elif is_sub:
                group = 2
            elif card.tier == 5:
                group = 1
            else:
                group = 0

            unmerged = state.purchases[card.name].unmerged if card.name in state.purchases else 0
            score = (
                1 if free else 0,
                group,
                prio,
                1 if (missing_medic and is_medic) else 0,
                unmerged * 10 + card.tier,
            )
            if best_score is None or score > best_score:
                best_score = score
                best_id = aid

        return best_id

    def _wrap_prep(self, state: PrepState, action_id: str) -> PrepActionResponse:
        action, slot_idx, card_x = parse_prep_action_id(state, action_id)
        return PrepActionResponse(
            action_id=action_id,
            action=action,
            slot_idx=slot_idx,
            card_x=card_x,
            log_prob=0.0,
            value=0.0,
            probs={action_id: 1.0},
            policy_name=self.name,
        )

    def select_deploy(self, state: DeployState) -> DeployActionResponse:
        if not state.candidates:
            return DeployActionResponse(tile_key=None, policy_name=self.name)

        meta = self.catalog.lookup(state.oper_name)
        is_melee = meta.is_melee if meta else False
        is_medic = meta.is_medic if meta else False

        def score_cand(c: DeployCandidate) -> float:
            s = 0.0
            if c.empty:
                s += 10.0
            else:
                # Only favor replacing weaker non-elite operators
                if c.occupant_elite and not state.oper_elite:
                    s -= 20.0
                s += float(state.oper_tier - c.occupant_tier) * 2.0
                if state.oper_elite and not c.occupant_elite:
                    s += 4.0

            if is_medic:
                if c.group == "safe":
                    s += 5.0
                elif c.group == "path":
                    s -= 5.0
            elif is_melee:
                if c.group == "path":
                    s += 5.0
                elif c.group == "rear":
                    s += 2.0
            else:
                if c.group == "safe":
                    s += 5.0
                elif c.group == "rear":
                    s += 2.0
            return round(s, 4)

        scores = {c.tile_key: score_cand(c) for c in state.candidates}
        best_key = max(scores, key=lambda k: scores[k])
        return DeployActionResponse(
            tile_key=best_key,
            score=scores[best_key],
            scores=scores,
            policy_name=self.name,
        )
