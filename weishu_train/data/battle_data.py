"""Loads real operator metadata and Stronghold Protocol configs directly from MAA resources."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROFESSIONS = (
    "PIONEER",
    "WARRIOR",
    "TANK",
    "SNIPER",
    "CASTER",
    "MEDIC",
    "SUPPORT",
    "SPECIAL",
)
PROFESSION_TO_IDX = {p: i for i, p in enumerate(PROFESSIONS)}
MELEE_PROFESSIONS = {"TANK", "WARRIOR", "PIONEER"}


@dataclass(frozen=True)
class OperatorMeta:
    char_id: str
    name: str
    profession: str
    position: str  # "MELEE" | "RANGED" | "ALL"
    rarity: int
    sub_profession: str = ""
    maa_priority: int = 0
    is_squad_priority: bool = False
    is_substitute: bool = False
    is_squad_blacklisted: bool = False

    @property
    def is_medic(self) -> bool:
        return self.profession == "MEDIC"

    @property
    def is_melee(self) -> bool:
        return self.profession in MELEE_PROFESSIONS or self.position == "MELEE"

    @property
    def front_priority(self) -> int:
        if self.profession == "TANK":
            return 3
        if self.profession == "WARRIOR":
            return 2
        if self.profession == "PIONEER":
            return 1
        if self.profession == "MEDIC":
            return -1
        return 0


class BattleDataCatalog:
    """Reads MAA's `resource/battle_data.json` and `resource/stronghold_protocol/regulation/*.json`."""

    def __init__(
        self,
        by_id: dict[str, OperatorMeta],
        by_name: dict[str, OperatorMeta],
        tiles: dict[str, list[tuple[int, int]]],
        max_priority: int,
    ) -> None:
        self.by_id = by_id
        self.by_name = by_name
        self.tiles = tiles
        self.max_priority = max(1, max_priority)

    @classmethod
    def from_maa_root(cls, maa_root: str | Path, theme: str = "regulation") -> "BattleDataCatalog":
        root = Path(maa_root)
        battle_path = root / "resource" / "battle_data.json"
        purchase_path = root / "resource" / "stronghold_protocol" / theme / "purchase.json"
        tiles_path = root / "resource" / "stronghold_protocol" / theme / "tiles.json"

        raw_battle: dict[str, Any] = {}
        if battle_path.exists():
            raw_battle = json.loads(battle_path.read_text(encoding="utf-8")).get("chars", {})

        raw_purchase: dict[str, Any] = {}
        if purchase_path.exists():
            raw_purchase = json.loads(purchase_path.read_text(encoding="utf-8"))

        raw_tiles: dict[str, Any] = {}
        if tiles_path.exists():
            raw_tiles = json.loads(tiles_path.read_text(encoding="utf-8"))

        priority_list = raw_purchase.get("priority", [])
        priority_map: dict[str, tuple[int, bool]] = {}
        total_prio = len(priority_list)
        for idx, entry in enumerate(priority_list):
            cid = entry.get("id", "")
            priority_map[cid] = (total_prio - idx, bool(entry.get("squad", False)))

        substitutes = set(raw_purchase.get("substitutes", []))
        forms = set(raw_purchase.get("forms", []))
        blacklist = set(raw_purchase.get("squad_blacklist", []))

        by_id: dict[str, OperatorMeta] = {}
        name_candidates: dict[str, list[OperatorMeta]] = {}

        for cid, info in raw_battle.items():
            name = str(info.get("name", ""))
            if not name:
                continue
            prio, squad_flag = priority_map.get(cid, (0, False))
            meta = OperatorMeta(
                char_id=cid,
                name=name,
                profession=str(info.get("profession", "UNKNOWN")).upper(),
                position=str(info.get("position", "RANGED")).upper(),
                rarity=int(info.get("rarity", 0)),
                sub_profession=str(info.get("subProfessionId", "")),
                maa_priority=prio,
                is_squad_priority=squad_flag,
                is_substitute=cid in substitutes,
                is_squad_blacklisted=cid in blacklist,
            )
            by_id[cid] = meta
            name_candidates.setdefault(name, []).append(meta)

        # Resolve duplicate names (e.g. Amiya forms) using MAA's exact season precedence: forms > substitutes > priority > highest rarity
        by_name: dict[str, OperatorMeta] = {}
        for name, metas in name_candidates.items():
            if len(metas) == 1:
                by_name[name] = metas[0]
                continue
            chosen = None
            for m in metas:
                if m.char_id in forms:
                    chosen = m
                    break
            if chosen is None:
                for m in metas:
                    if m.is_substitute or m.maa_priority > 0:
                        chosen = m
                        break
            if chosen is None:
                chosen = max(metas, key=lambda m: (m.rarity, m.char_id))
            by_name[name] = chosen

        tiles: dict[str, list[tuple[int, int]]] = {}
        for group in ("safe", "path", "rear"):
            pts = raw_tiles.get(group, [])
            tiles[group] = [(int(p[0]), int(p[1])) for p in pts if len(p) >= 2]

        return cls(by_id=by_id, by_name=by_name, tiles=tiles, max_priority=max(1, total_prio))

    @classmethod
    def empty(cls) -> "BattleDataCatalog":
        return cls(by_id={}, by_name={}, tiles={"safe": [], "path": [], "rear": []}, max_priority=1)

    def lookup(self, name_or_id: str) -> OperatorMeta | None:
        if not name_or_id:
            return None
        if name_or_id in self.by_name:
            return self.by_name[name_or_id]
        return self.by_id.get(name_or_id)

    def get_all_tiles(self) -> list[tuple[str, str, int, int]]:
        out: list[tuple[str, str, int, int]] = []
        for group in ("path", "safe", "rear"):
            for idx, (x, y) in enumerate(self.tiles.get(group, [])):
                out.append((f"{group}{idx}", group, x, y))
        return out
