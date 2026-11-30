"""Abstract policy interface shared by rule, linear, and PyTorch neural backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

from weishu_train.protocol import (
    DeployActionResponse,
    DeployState,
    PrepActionResponse,
    PrepState,
    RoundStrategyPickState,
)


def parse_prep_action_id(state: PrepState, action_id: str) -> tuple[str, int, int]:
    """Convert action_id ('buy:2' / 'upgrade' / 'refresh' / 'strategy_skill' / 'freeze' / 'sell' / 'done')."""
    if action_id.startswith("buy:"):
        slot_idx = int(action_id.split(":", 1)[1])
        card = next((c for c in state.shop_cards if c.slot_idx == slot_idx), None)
        return "buy", slot_idx, (card.x if card else 0)
    if action_id in ("upgrade", "refresh", "strategy_skill", "freeze", "sell", "done"):
        return action_id, -1, 0
    return "done", -1, 0


class BasePolicy(ABC):
    name: str = "base"

    @abstractmethod
    def select_prep(self, state: PrepState) -> PrepActionResponse:
        ...

    @abstractmethod
    def select_deploy(self, state: DeployState) -> DeployActionResponse:
        ...

    def select_round_strategy(self, state: RoundStrategyPickState) -> int | None:
        """Return a selectable slot, defaulting to the first one offered by the client."""
        return next((candidate.slot for candidate in state.candidates if candidate.selectable), None)
