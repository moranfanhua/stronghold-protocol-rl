import unittest
from pathlib import Path

from weishu_train.config import RewardConfig
from weishu_train.data.battle_data import BattleDataCatalog
from weishu_train.features.encoder import ACTION_FEAT_DIM, GLOBAL_FEAT_DIM, TILE_FEAT_DIM, FeatureEncoder
from weishu_train.protocol import DeployState, PrepState
from weishu_train.storage.reward import compute_episode_returns

MAA_ROOT = Path("D:/Documents/MaaAssistantArknights")


class TestEncoderAndReward(unittest.TestCase):
    def setUp(self) -> None:
        if (MAA_ROOT / "resource" / "battle_data.json").exists():
            self.catalog = BattleDataCatalog.from_maa_root(MAA_ROOT)
        else:
            self.catalog = BattleDataCatalog.empty()
        self.encoder = FeatureEncoder(self.catalog)

    def test_prep_and_deploy_feature_dimensions(self) -> None:
        prep = PrepState.from_dict(
            {
                "round": 4,
                "gold": 10,
                "maxed": False,
                "upgrade_cost": 6,
                "slots_left": 3,
                "shop_cards": [
                    {"slot_idx": 0, "x": 300, "name": "维什戴尔", "cost": 6, "tier": 6, "is_oper": True, "empty": False},
                    {"slot_idx": 1, "x": 460, "name": "凯尔希", "cost": 5, "tier": 5, "is_oper": True, "empty": False},
                ],
                "board_occ": {
                    "path0": {"name": "煌", "tier": 4, "elite": False},
                },
                "purchases": {
                    "维什戴尔": {"total": 2, "unmerged": 2, "promotions": 0},
                },
                "squad": {"维什戴尔": 6},
            }
        )
        g_vec = self.encoder.encode_global(prep)
        self.assertEqual(len(g_vec), GLOBAL_FEAT_DIM)

        for aid in prep.legal_actions:
            a_vec = self.encoder.encode_prep_action(prep, aid)
            self.assertEqual(len(a_vec), ACTION_FEAT_DIM)
            pair_vec = self.encoder.encode_prep_pair(prep, aid)
            self.assertEqual(len(pair_vec), GLOBAL_FEAT_DIM + ACTION_FEAT_DIM)

        # buy:0 has unmerged == 2 so would_promote feature should be 1.0 (7 action-type + 12th scalar)
        buy0 = self.encoder.encode_prep_action(prep, "buy:0")
        self.assertEqual(buy0[7 + 12], 1.0)

        dep = DeployState.from_dict(
            {
                "round": 4,
                "oper_name": "凯尔希",
                "oper_tier": 5,
                "oper_elite": False,
                "slots_left": 2,
                "board_occ": {"path0": {"name": "煌", "tier": 4, "elite": False}},
                "candidates": [
                    {"tile_key": "safe0", "group": "safe", "empty": True},
                    {"tile_key": "path0", "group": "path", "empty": False, "occupant_name": "煌", "occupant_tier": 4},
                ],
            }
        )
        for cand in dep.candidates:
            t_vec = self.encoder.encode_deploy_candidate(dep, cand)
            self.assertEqual(len(t_vec), TILE_FEAT_DIM)

    def test_episode_reward_and_rtg(self) -> None:
        ep = {
            "episode_id": "ep_test",
            "cleared": True,
            "final_round": 3,
            "prep_transitions": [
                {"round": 1, "state": {"round": 1}, "action_id": "buy:0"},
                {"round": 1, "state": {"round": 1}, "action_id": "done"},
                {"round": 2, "state": {"round": 2}, "action_id": "upgrade"},
                {"round": 3, "state": {"round": 3}, "action_id": "done"},
            ],
            "deploy_transitions": [
                {"round": 1, "state": {"round": 1}, "tile_key": "path0"},
                {"round": 3, "state": {"round": 3}, "tile_key": "safe0"},
            ],
            "round_feedbacks": [
                {"round": 1, "round_won": True, "hp_delta": 0, "elite_count": 0},
                {"round": 2, "round_won": False, "hp_delta": -2, "elite_count": 1},
            ],
        }
        enriched = compute_episode_returns(ep, RewardConfig())
        prep = enriched["prep_transitions"]
        self.assertTrue(prep[-1]["done"])
        self.assertGreater(prep[-1]["reward"], 1.0)
        self.assertGreater(prep[0]["rtg"], 0.0)
        self.assertEqual(enriched["deploy_transitions"][0]["outcome_label"], 1.0)
        self.assertEqual(enriched["deploy_transitions"][1]["outcome_label"], 1.0)


if __name__ == "__main__":
    unittest.main()
