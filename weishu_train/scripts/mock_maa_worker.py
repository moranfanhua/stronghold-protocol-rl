"""Mock MAA StrongholdProtocol worker for verifying the HTTP RPC + dataset + training loop."""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from typing import Any

from weishu_train.config import AppConfig
from weishu_train.data.battle_data import BattleDataCatalog


def _post(base_url: str, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url=base_url.rstrip("/") + endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_mock_episodes(
    base_url: str,
    catalog: BattleDataCatalog,
    num_episodes: int = 5,
    mode: str = "rpc",
    worker_id: str = "mock-0",
    seed: int = 123,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    all_tiles = catalog.get_all_tiles() or [
        ("path0", "path", 872, 233),
        ("path1", "path", 883, 297),
        ("safe0", "safe", 802, 297),
        ("safe1", "safe", 810, 365),
        ("rear0", "rear", 795, 233),
    ]
    pool_names = [m.name for m in catalog.by_name.values() if m.rarity >= 4][:40] or [
        "维什戴尔",
        "逻各斯",
        "凯尔希",
        "陈",
        "煌",
        "阿米娅",
    ]
    medics = [m.name for m in catalog.by_name.values() if m.is_medic and m.rarity >= 5][:6] or ["凯尔希"]
    prio_names = [m.name for m in catalog.by_name.values() if m.maa_priority > 0] or pool_names[:4]

    results: list[dict[str, Any]] = []
    for ep_idx in range(num_episodes):
        start_resp = _post(
            base_url,
            "/episode/start",
            {
                "worker_id": worker_id,
                "strategy": f"mock_strategy_{ep_idx % 3}",
                "theme": "Regulation",
                "target": 3,
                "policy_name": "maa_native" if mode == "record" else "rpc_mock",
            },
        )
        ep_id = start_resp["episode_id"]
        board_occ: dict[str, dict[str, Any]] = {}
        purchases: dict[str, dict[str, int]] = {}
        squad = {name: 6 for name in prio_names[:2]}
        maxed = False
        shop_level = 1
        hp = 10
        final_round = 1
        cleared = False

        for r in range(1, 10):
            final_round = r
            gold = 4 + r * 2
            upgrade_cost = -1 if maxed else max(3, 6 - shop_level)

            for step in range(4):
                cards = []
                for s_idx in range(5):
                    name = rng.choice(medics if (s_idx == 4 and r % 2 == 0) else (prio_names if rng.random() < 0.35 else pool_names))
                    tier = min(6, max(1, shop_level + rng.randint(0, 2)))
                    cost = min(6, max(1, tier))
                    cards.append(
                        {
                            "slot_idx": s_idx,
                            "x": 260 + s_idx * 160,
                            "name": name,
                            "cost": cost,
                            "tier": tier,
                            "is_oper": True,
                            "empty": False,
                        }
                    )
                slots_left = max(0, len(all_tiles) - len(board_occ))
                state_payload = {
                    "worker_id": worker_id,
                    "episode_id": ep_id,
                    "strategy": f"mock_strategy_{ep_idx % 3}",
                    "round": r,
                    "gold": gold,
                    "maxed": maxed,
                    "upgrade_cost": upgrade_cost,
                    "slots_left": slots_left,
                    "is_opening": r == 1 and len(board_occ) < 2,
                    "is_reward_shop": False,
                    "shop_cards": cards,
                    "board_occ": board_occ,
                    "bench": [],
                    "purchases": purchases,
                    "squad": squad,
                }

                if mode == "record":
                    chosen = "upgrade" if (not maxed and gold >= upgrade_cost) else ("buy:0" if gold >= cards[0]["cost"] else "done")
                    _post(
                        base_url,
                        "/record/transition",
                        {"kind": "prep", "state": state_payload, "action": chosen, "policy_name": "maa_native"},
                    )
                    act_type = "buy" if chosen.startswith("buy:") else chosen
                    slot_idx = int(chosen.split(":")[1]) if chosen.startswith("buy:") else -1
                else:
                    act_resp = _post(base_url, "/act/prep", state_payload)
                    act_type = act_resp["action"]
                    slot_idx = int(act_resp.get("slot_idx", -1))

                if act_type == "upgrade" and not maxed and gold >= upgrade_cost:
                    gold -= upgrade_cost
                    shop_level += 1
                    if shop_level >= 5:
                        maxed = True
                        upgrade_cost = -1
                elif act_type == "refresh" and gold >= 2:
                    gold -= 2
                elif act_type == "buy" and 0 <= slot_idx < len(cards) and gold >= cards[slot_idx]["cost"]:
                    c = cards[slot_idx]
                    gold -= c["cost"]
                    p = purchases.setdefault(c["name"], {"total": 0, "unmerged": 0, "promotions": 0})
                    p["total"] += 1
                    p["unmerged"] += 1
                    elite = False
                    if p["unmerged"] >= 3:
                        p["unmerged"] -= 3
                        p["promotions"] += 1
                        elite = True

                    candidates = []
                    for t_key, group, tx, ty in all_tiles:
                        occ = board_occ.get(t_key)
                        candidates.append(
                            {
                                "tile_key": t_key,
                                "group": group,
                                "x": tx,
                                "y": ty,
                                "empty": occ is None,
                                "occupant_name": occ["name"] if occ else "",
                                "occupant_tier": occ["tier"] if occ else 0,
                                "occupant_elite": occ["elite"] if occ else False,
                            }
                        )
                    deploy_payload = {
                        "worker_id": worker_id,
                        "episode_id": ep_id,
                        "round": r,
                        "oper_name": c["name"],
                        "oper_tier": c["tier"],
                        "oper_elite": elite,
                        "slots_left": slots_left,
                        "board_occ": board_occ,
                        "candidates": candidates,
                    }
                    if mode == "record":
                        chosen_tile = next((cand["tile_key"] for cand in candidates if cand["empty"]), candidates[0]["tile_key"])
                        _post(
                            base_url,
                            "/record/transition",
                            {"kind": "deploy", "state": deploy_payload, "tile_key": chosen_tile},
                        )
                    else:
                        dep_resp = _post(base_url, "/act/deploy", deploy_payload)
                        chosen_tile = dep_resp.get("tile_key")
                    if chosen_tile:
                        board_occ[chosen_tile] = {
                            "name": c["name"],
                            "tier": c["tier"],
                            "elite": elite,
                            "promotion_pending": False,
                        }
                else:
                    break

            # Simulate battle outcome based on board strength
            power = sum(o["tier"] * (1.6 if o["elite"] else 1.0) for o in board_occ.values())
            round_won = power >= r * 2.2 or rng.random() < 0.65
            hp_delta = 0 if round_won else -rng.randint(1, 3)
            hp += hp_delta
            _post(
                base_url,
                "/feedback/round",
                {
                    "worker_id": worker_id,
                    "episode_id": ep_id,
                    "round": r,
                    "next_round": r + 1,
                    "round_won": round_won,
                    "hp": max(0, hp),
                    "hp_delta": hp_delta,
                    "gold": gold,
                    "slots_left": max(0, len(all_tiles) - len(board_occ)),
                    "board_size": len(board_occ),
                    "elite_count": sum(1 for o in board_occ.values() if o["elite"]),
                },
            )
            if hp <= 0:
                cleared = False
                break
        else:
            cleared = True

        match_resp = _post(
            base_url,
            "/feedback/match",
            {
                "worker_id": worker_id,
                "episode_id": ep_id,
                "cleared": cleared,
                "final_round": final_round,
                "strategy": f"mock_strategy_{ep_idx % 3}",
                "board_size": len(board_occ),
                "elite_count": sum(1 for o in board_occ.values() if o["elite"]),
            },
        )
        results.append(match_resp)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mock MAA StrongholdProtocol episodes against policy server")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8765")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--mode", choices=["rpc", "record"], default="rpc")
    parser.add_argument("--worker-id", type=str, default="mock-0")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    cfg = AppConfig.load(args.config)
    catalog = BattleDataCatalog.from_maa_root(cfg.maa_root)
    results = run_mock_episodes(
        base_url=args.url,
        catalog=catalog,
        num_episodes=args.episodes,
        mode=args.mode,
        worker_id=args.worker_id,
        seed=args.seed,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
