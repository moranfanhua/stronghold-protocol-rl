"""Typed RPC protocol mirroring MAA StrongholdProtocolTaskPlugin structures.

Includes full support for:
  - Opening bans (banned_opers, banned_pacts, regulation_bans) with UI slot & [x, y] / [x, y, w, h] positions
  - Round prep state (gold, HP, active pacts, equipment count, shop cards with optional pact tags)
  - Deploy candidate tiles and battle round / match outcomes
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class BanEntry:
    """Single opening ban / regulation restriction with its UI position metadata."""

    name: str
    kind: str = "oper"  # "oper" | "pact" | "role" | "rule"
    target: str = ""  # Optional normalized target (e.g. role "MEDIC", pact name, or rule id)
    tier: int = 0  # Relevant for banned V/VI tier operators
    slot: int = -1  # Logical index / slot position in the UI grid or ban list
    pos: list[int] = field(default_factory=list)  # [x, y] center or [x, y, w, h] ROI in 1280x720

    @classmethod
    def from_any(cls, raw: Any, default_kind: str = "oper", default_slot: int = -1) -> "BanEntry":
        if isinstance(raw, str):
            return cls(name=raw, kind=default_kind, target=raw, slot=default_slot)
        if not isinstance(raw, dict):
            return cls(name=str(raw), kind=default_kind, slot=default_slot)
        name = str(raw.get("name", raw.get("target", "")))
        kind = str(raw.get("kind", default_kind))
        target = str(raw.get("target", name))
        tier = int(raw.get("tier", 0))
        slot = int(raw.get("slot", default_slot))
        pos_raw = raw.get("pos", raw.get("roi", []))
        pos = [int(v) for v in pos_raw] if isinstance(pos_raw, (list, tuple)) else []
        return cls(name=name, kind=kind, target=target, tier=tier, slot=slot, pos=pos)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OpeningBans:
    """All opening bans & regulation restrictions for a match, preserving their UI positions."""

    banned_opers: list[BanEntry] = field(default_factory=list)
    banned_pacts: list[BanEntry] = field(default_factory=list)
    regulation_bans: list[BanEntry] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "OpeningBans":
        if not d or not isinstance(d, dict):
            return cls()
        opers = [BanEntry.from_any(x, "oper", i) for i, x in enumerate(d.get("banned_opers", []))]
        pacts = [BanEntry.from_any(x, "pact", i) for i, x in enumerate(d.get("banned_pacts", []))]
        regs = [BanEntry.from_any(x, "rule", i) for i, x in enumerate(d.get("regulation_bans", []))]
        return cls(banned_opers=opers, banned_pacts=pacts, regulation_bans=regs)

    def is_empty(self) -> bool:
        return not (self.banned_opers or self.banned_pacts or self.regulation_bans)

    def banned_oper_names(self) -> set[str]:
        names = {b.name for b in self.banned_opers if b.name}
        names.update(b.target or b.name for b in self.regulation_bans if b.kind == "oper" and (b.target or b.name))
        return names

    def banned_pact_names(self) -> set[str]:
        names = {b.name for b in self.banned_pacts if b.name}
        names.update(b.target or b.name for b in self.regulation_bans if b.kind == "pact" and (b.target or b.name))
        return names

    def banned_role_names(self) -> set[str]:
        return {
            (b.target or b.name).upper()
            for b in self.regulation_bans
            if b.kind == "role" and (b.target or b.name)
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "banned_opers": [b.to_dict() for b in self.banned_opers],
            "banned_pacts": [b.to_dict() for b in self.banned_pacts],
            "regulation_bans": [b.to_dict() for b in self.regulation_bans],
        }


@dataclass
class ShopCard:
    slot_idx: int
    x: int = 0
    name: str = ""
    cost: int = -1
    tier: int = 0
    is_oper: bool = True
    empty: bool = False
    pacts: list[str] = field(default_factory=list)  # Bond/pact labels shown on this card

    @classmethod
    def from_dict(cls, d: dict[str, Any], default_idx: int = 0) -> "ShopCard":
        pacts_raw = d.get("pacts", [])
        if isinstance(pacts_raw, str):
            pacts = [pacts_raw] if pacts_raw else []
        else:
            pacts = [str(p) for p in pacts_raw if p]
        return cls(
            slot_idx=int(d.get("slot_idx", default_idx)),
            x=int(d.get("x", 0)),
            name=str(d.get("name", "")),
            cost=int(d.get("cost", -1)),
            tier=int(d.get("tier", 0)),
            is_oper=bool(d.get("is_oper", True)),
            empty=bool(d.get("empty", False)),
            pacts=pacts,
        )


@dataclass
class BoardOccupant:
    name: str
    tier: int = 0
    elite: bool = False
    promotion_pending: bool = False
    direction: str = ""  # "right" | "left" | "up" | "down" | ""
    equips: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BoardOccupant":
        equips_raw = d.get("equips", [])
        equips = [str(e) for e in equips_raw if e] if isinstance(equips_raw, list) else []
        return cls(
            name=str(d.get("name", d.get("oper", ""))),
            tier=int(d.get("tier", 0)),
            elite=bool(d.get("elite", False)),
            promotion_pending=bool(d.get("promotion_pending", False)),
            direction=str(d.get("direction", d.get("dir", ""))),
            equips=equips,
        )


@dataclass
class BenchEntry:
    name: str = ""
    tier: int = 0
    elite: bool = False
    level_unread: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BenchEntry":
        return cls(
            name=str(d.get("name", "")),
            tier=int(d.get("tier", 0)),
            elite=bool(d.get("elite", False)),
            level_unread=bool(d.get("level_unread", False)),
        )


@dataclass
class PurchaseEntry:
    total: int = 0
    unmerged: int = 0
    promotions: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PurchaseEntry":
        return cls(
            total=int(d.get("total", 0)),
            unmerged=int(d.get("unmerged", 0)),
            promotions=int(d.get("promotions", 0)),
        )


@dataclass
class PrepState:
    worker_id: str = "maa-0"
    episode_id: str = ""
    map_id: str = ""
    strategy: str = ""
    strategy_is_active: bool = False
    strategy_ready: bool = False
    strategy_cost: int = -1  # -1 = N/A or unread; >=0 = gold cost (e.g. 怒潮凛冬 5..0)
    strategy_charge: int = 0
    strategy_charge_max: int = 0
    strategy_pos: list[int] = field(default_factory=lambda: [1192, 190, 79, 88])
    round: int = 1
    gold: int = 0
    hp: int = -1  # -1 if unread
    max_hp: int = 30
    maxed: bool = False
    upgrade_cost: int = -1
    slots_left: int = 0
    equip_count: int = 0
    is_opening: bool = False
    is_reward_shop: bool = False
    active_pacts: dict[str, int] = field(default_factory=dict)
    opening_bans: OpeningBans = field(default_factory=OpeningBans)
    shop_cards: list[ShopCard] = field(default_factory=list)
    board_occ: dict[str, BoardOccupant] = field(default_factory=dict)
    bench: list[BenchEntry] = field(default_factory=list)
    purchases: dict[str, PurchaseEntry] = field(default_factory=dict)
    squad: dict[str, int] = field(default_factory=dict)
    legal_actions: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PrepState":
        cards = [ShopCard.from_dict(c, idx) for idx, c in enumerate(d.get("shop_cards", []))]
        occ = {k: BoardOccupant.from_dict(v) for k, v in d.get("board_occ", {}).items()}
        bench = [BenchEntry.from_dict(b) for b in d.get("bench", [])]
        purchases = {k: PurchaseEntry.from_dict(v) for k, v in d.get("purchases", {}).items()}
        squad = {str(k): int(v) for k, v in d.get("squad", {}).items()}
        legal = [str(a) for a in d.get("legal_actions", [])]
        active_pacts = {str(k): int(v) for k, v in d.get("active_pacts", {}).items()}
        opening_bans = OpeningBans.from_dict(d.get("opening_bans"))
        s_pos_raw = d.get("strategy_pos", [1192, 190, 79, 88])
        s_pos = [int(v) for v in s_pos_raw] if isinstance(s_pos_raw, (list, tuple)) else [1192, 190, 79, 88]
        state = cls(
            worker_id=str(d.get("worker_id", "maa-0")),
            episode_id=str(d.get("episode_id", "")),
            map_id=str(d.get("map_id", "")),
            strategy=str(d.get("strategy", "")),
            strategy_is_active=bool(d.get("strategy_is_active", False)),
            strategy_ready=bool(d.get("strategy_ready", False)),
            strategy_cost=int(d.get("strategy_cost", -1)),
            strategy_charge=int(d.get("strategy_charge", 0)),
            strategy_charge_max=int(d.get("strategy_charge_max", 0)),
            strategy_pos=s_pos,
            round=int(d.get("round", 1)),
            gold=int(d.get("gold", 0)),
            hp=int(d.get("hp", -1)),
            max_hp=int(d.get("max_hp", 30)),
            maxed=bool(d.get("maxed", False)),
            upgrade_cost=int(d.get("upgrade_cost", -1)),
            slots_left=int(d.get("slots_left", 0)),
            equip_count=int(d.get("equip_count", 0)),
            is_opening=bool(d.get("is_opening", False)),
            is_reward_shop=bool(d.get("is_reward_shop", False)),
            active_pacts=active_pacts,
            opening_bans=opening_bans,
            shop_cards=cards,
            board_occ=occ,
            bench=bench,
            purchases=purchases,
            squad=squad,
            legal_actions=legal,
        )
        if not state.legal_actions:
            state.legal_actions = infer_legal_prep_actions(state)
        return state

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def infer_legal_prep_actions(state: PrepState) -> list[str]:
    """Infer valid prep actions from parsed state if MAA did not supply an explicit mask."""
    actions: list[str] = []
    gold = state.gold
    for card in state.shop_cards:
        if card.empty or not card.is_oper or card.cost < 0:
            continue
        if state.is_reward_shop and card.cost != 0:
            continue
        if gold < 0 or card.cost <= gold:
            actions.append(f"buy:{card.slot_idx}")
    if not state.is_reward_shop:
        if not state.maxed and state.upgrade_cost >= 0 and (gold < 0 or gold >= state.upgrade_cost):
            actions.append("upgrade")
        if gold < 0 or gold >= 1:
            actions.append("refresh")
        if state.strategy_ready and (state.strategy_cost < 0 or gold < 0 or gold >= state.strategy_cost):
            actions.append("strategy_skill")
        actions.append("done")
    elif not actions:
        actions.append("done")
    return actions


@dataclass
class DeployCandidate:
    tile_key: str
    group: str = ""  # "path" | "safe" | "rear"
    x: int = 0
    y: int = 0
    empty: bool = True
    occupant_name: str = ""
    occupant_tier: int = 0
    occupant_elite: bool = False
    promotion_pending: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DeployCandidate":
        tile_key = str(d.get("tile_key", ""))
        group = str(d.get("group", ""))
        if not group:
            for prefix in ("path", "safe", "rear"):
                if tile_key.startswith(prefix):
                    group = prefix
                    break
        return cls(
            tile_key=tile_key,
            group=group,
            x=int(d.get("x", 0)),
            y=int(d.get("y", 0)),
            empty=bool(d.get("empty", True)),
            occupant_name=str(d.get("occupant_name", "")),
            occupant_tier=int(d.get("occupant_tier", 0)),
            occupant_elite=bool(d.get("occupant_elite", False)),
            promotion_pending=bool(d.get("promotion_pending", False)),
        )


@dataclass
class DeployState:
    worker_id: str = "maa-0"
    episode_id: str = ""
    map_id: str = ""
    round: int = 1
    oper_name: str = ""
    oper_tier: int = 1
    oper_elite: bool = False
    slots_left: int = 0
    board_occ: dict[str, BoardOccupant] = field(default_factory=dict)
    candidates: list[DeployCandidate] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DeployState":
        return cls(
            worker_id=str(d.get("worker_id", "maa-0")),
            episode_id=str(d.get("episode_id", "")),
            map_id=str(d.get("map_id", "")),
            round=int(d.get("round", 1)),
            oper_name=str(d.get("oper_name", "")),
            oper_tier=int(d.get("oper_tier", 1)),
            oper_elite=bool(d.get("oper_elite", False)),
            slots_left=int(d.get("slots_left", 0)),
            board_occ={k: BoardOccupant.from_dict(v) for k, v in d.get("board_occ", {}).items()},
            candidates=[DeployCandidate.from_dict(c) for c in d.get("candidates", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PrepActionResponse:
    action_id: str  # e.g. "buy:2", "upgrade", "refresh", "done"
    action: str  # "buy" | "upgrade" | "refresh" | "done"
    slot_idx: int = -1
    card_x: int = 0
    log_prob: float = 0.0
    value: float = 0.0
    probs: dict[str, float] = field(default_factory=dict)
    policy_name: str = "rule"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StrategyCandidate:
    """One candidate strategy in `2/3 选择策略`, explicitly tracking ban & teammate status."""

    name: str
    category: str = "general"  # "pact" (盟约型策略) | "general" (泛用型策略)
    required_pacts: list[str] = field(default_factory=list)
    synergy_sub_pacts: list[str] = field(default_factory=list)
    is_active: bool = False
    initial_hp: int = 24
    active_cost: int = -1
    disabled_by_ban: bool = False  # True when required pact is banned in 1/3 (red StrategyDisabledMarker)
    taken_by_teammate: bool = False  # True when another co-op player already picked this strategy
    slot: int = -1
    pos: list[int] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StrategyCandidate":
        pos_raw = d.get("pos", d.get("roi", []))
        return cls(
            name=str(d.get("name", "")),
            category=str(d.get("category", "general")),
            required_pacts=[str(p) for p in d.get("required_pacts", []) if p],
            synergy_sub_pacts=[str(p) for p in d.get("synergy_sub_pacts", []) if p],
            is_active=bool(d.get("is_active", False)),
            initial_hp=int(d.get("initial_hp", 24)),
            active_cost=int(d.get("active_cost", -1)),
            disabled_by_ban=bool(d.get("disabled_by_ban", False)),
            taken_by_teammate=bool(d.get("taken_by_teammate", False)),
            slot=int(d.get("slot", -1)),
            pos=[int(v) for v in pos_raw] if isinstance(pos_raw, (list, tuple)) else [],
        )


@dataclass
class StrategyPickState:
    """Decision state at `2/3 选择策略`, conditioned on `1/3` bans, boss, elites & co-op picks."""

    worker_id: str = "maa-0"
    mode: str = "coop_abyss"
    map_id: str = ""
    boss: str = ""
    elite_enemies: list[str] = field(default_factory=list)
    opening_bans: OpeningBans = field(default_factory=OpeningBans)
    available_core_pacts: list[str] = field(default_factory=list)
    available_sub_pacts: list[str] = field(default_factory=list)
    teammate_strategies: list[str] = field(default_factory=list)
    candidates: list[StrategyCandidate] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StrategyPickState":
        return cls(
            worker_id=str(d.get("worker_id", "maa-0")),
            mode=str(d.get("mode", "coop_abyss")),
            map_id=str(d.get("map_id", "")),
            boss=str(d.get("boss", "")),
            elite_enemies=[str(e) for e in d.get("elite_enemies", []) if e],
            opening_bans=OpeningBans.from_dict(d.get("opening_bans")),
            available_core_pacts=[str(p) for p in d.get("available_core_pacts", []) if p],
            available_sub_pacts=[str(p) for p in d.get("available_sub_pacts", []) if p],
            teammate_strategies=[str(s) for s in d.get("teammate_strategies", []) if s],
            candidates=[StrategyCandidate.from_dict(c) for c in d.get("candidates", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RoundStrategyCandidate:
    """A strategy offered by the round-start selection screen."""

    slot: int
    name: str
    selectable: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RoundStrategyCandidate":
        if not isinstance(d, dict):
            raise ValueError("Each round strategy candidate must be an object")
        slot = d.get("slot")
        name = d.get("name")
        selectable = d.get("selectable", True)
        if type(slot) is not int or slot < 0:
            raise ValueError("Round strategy candidate slot must be a non-negative integer")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Round strategy candidate name must be a non-empty string")
        if not isinstance(selectable, bool):
            raise ValueError("Round strategy candidate selectable must be a boolean")
        return cls(slot=slot, name=name.strip(), selectable=selectable)


@dataclass
class RoundStrategyPickState:
    """A round-start choice offered by the strategy selected at match opening."""

    strategy: str
    round: int
    candidates: list[RoundStrategyCandidate]
    worker_id: str = "maa-0"
    episode_id: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RoundStrategyPickState":
        if not isinstance(d, dict):
            raise ValueError("Round strategy request must be an object")
        strategy = d.get("strategy")
        round_num = d.get("round")
        candidates_raw = d.get("candidates")
        if not isinstance(strategy, str) or not strategy.strip():
            raise ValueError("Opening strategy must be a non-empty string")
        if type(round_num) is not int or round_num < 1:
            raise ValueError("Round must be a positive integer")
        if not isinstance(candidates_raw, list):
            raise ValueError("Round strategy candidates must be an array")
        candidates = [RoundStrategyCandidate.from_dict(candidate) for candidate in candidates_raw]
        if len({candidate.slot for candidate in candidates}) != len(candidates):
            raise ValueError("Round strategy candidate slots must be unique")
        return cls(
            strategy=strategy.strip(),
            round=round_num,
            candidates=candidates,
            worker_id=str(d.get("worker_id", "maa-0")),
            episode_id=str(d.get("episode_id", "")),
        )

    def selectable_candidate(self, slot: object) -> RoundStrategyCandidate | None:
        if type(slot) is not int:
            return None
        return next((c for c in self.candidates if c.slot == slot and c.selectable), None)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DeployActionResponse:
    tile_key: str | None
    score: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
    policy_name: str = "rule"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
