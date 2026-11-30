"""Operator -> Pact lookup table and PrepState auto-enrichment for MAA RPC payloads.

MAA's C++ StrongholdProtocolTaskPlugin does not OCR per-card pact badges or top-bar pact
stacks. Loading this canonical table (derived from validated Regulation episodes) allows
the Python Policy Server to transparently populate `card.pacts` and estimate `active_pacts`
from `board_occ` so BC / IQL models see consistent features between offline data and live MAA.
"""

from __future__ import annotations

import json
from pathlib import Path

from weishu_train.protocol import PrepState

DEFAULT_PACTS_FILE = Path(__file__).resolve().parent.parent / "assets" / "operator_pacts.json"


def load_operator_pacts(path: str | Path | None = None) -> dict[str, list[str]]:
    p = Path(path) if path is not None else DEFAULT_PACTS_FILE
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    return {str(k): [str(x) for x in v if x] for k, v in raw.items() if isinstance(v, list)}


def enrich_prep_state(state: PrepState, pacts_by_oper: dict[str, list[str]]) -> PrepState:
    """In-place fill missing `card.pacts` and estimate `active_pacts` from `board_occ`."""
    if not pacts_by_oper:
        return state
    for card in state.shop_cards:
        if card.is_oper and not card.empty and card.name and not card.pacts:
            known = pacts_by_oper.get(card.name)
            if known:
                card.pacts = list(known)

    if not state.active_pacts and state.board_occ:
        counts: dict[str, int] = {}
        seen_names: set[str] = set()
        for occ in state.board_occ.values():
            if not occ.name or occ.name in seen_names:
                continue
            seen_names.add(occ.name)
            for pact in pacts_by_oper.get(occ.name, ()):
                counts[pact] = counts.get(pact, 0) + 1
        if counts:
            state.active_pacts = counts
    return state
