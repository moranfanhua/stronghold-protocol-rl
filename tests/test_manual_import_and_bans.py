import json
import tempfile
import unittest
from pathlib import Path

from weishu_train.data.battle_data import BattleDataCatalog
from weishu_train.features.encoder import ACTION_FEAT_DIM, GLOBAL_FEAT_DIM, STRATEGY_FEAT_DIM, FeatureEncoder
from weishu_train.protocol import PrepState, StrategyPickState
from weishu_train.scripts.import_manual import compile_manual_episode
from weishu_train.storage.dataset import EpisodeDataset
from weishu_train.train.sample_builder import build_deploy_samples, build_prep_samples, build_strategy_samples
from weishu_train.train.train_bc import train_bc_linear

MAA_ROOT = Path("D:/Documents/MaaAssistantArknights")
TEMPLATE_PATH = Path("D:/Documents/weishu-train/templates/manual_episode.example.json")


class TestManualImportAndBans(unittest.TestCase):
    def test_manual_example_preserves_opening_bans_with_positions(self) -> None:
        raw = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
        catalog = BattleDataCatalog.from_maa_root(MAA_ROOT) if (MAA_ROOT / "resource/battle_data.json").exists() else BattleDataCatalog.empty()
        encoder = FeatureEncoder(catalog)

        ep = compile_manual_episode(raw, catalog, strict_names=bool(catalog.by_name))
        bans = ep["opening_bans"]
        self.assertEqual(len(bans["banned_opers"]), 1)
        self.assertEqual(bans["banned_opers"][0]["name"], "逻各斯")
        self.assertEqual(bans["banned_opers"][0]["slot"], 1)
        self.assertEqual(bans["banned_opers"][0]["pos"], [540, 507])

        self.assertEqual(len(bans["banned_pacts"]), 1)
        self.assertEqual(bans["banned_pacts"][0]["name"], "谢拉格")
        self.assertEqual(bans["banned_pacts"][0]["pos"], [539, 204, 72, 72])

        self.assertEqual(len(bans["regulation_bans"]), 1)
        self.assertEqual(bans["regulation_bans"][0]["kind"], "role")
        self.assertEqual(bans["regulation_bans"][0]["target"], "MEDIC")
        self.assertEqual(bans["regulation_bans"][0]["pos"], [420, 320, 180, 48])

        # Verify feature encoding captures ban & pact match signals
        first_state = PrepState.from_dict(ep["prep_transitions"][0]["state"])
        g_vec = encoder.encode_global(first_state)
        self.assertEqual(len(g_vec), GLOBAL_FEAT_DIM)
        # medic_banned flag should be 1.0 due to regulation_bans kind=role target=MEDIC
        self.assertEqual(g_vec[21], 1.0)

        # Card index 2 (阿米娅) matches secondary pact "精准" (active_pacts: 乌萨斯=2, 精准=1)
        buy2 = encoder.encode_prep_action(first_state, "buy:2")
        self.assertEqual(len(buy2), ACTION_FEAT_DIM)
        self.assertEqual(buy2[7 + 15], 1.0)  # matches_sub_pact

        # Card index 1 (凯尔希) is MEDIC -> oper_or_role_banned should be 1.0 (7 action-type + 17th scalar)
        buy1 = encoder.encode_prep_action(first_state, "buy:1")
        self.assertEqual(buy1[7 + 17], 1.0)  # oper_or_role_banned

        # Verify active strategy skill (怒潮凛冬): buying 折桠(乌萨斯) auto-discounted cost 3 -> 2,
        # then strategy_skill spent 2 gold, gained 凛冬, and reset cost -> 5
        self.assertEqual(len(ep["strategy_skill_transitions"]), 1)
        sk_t = ep["strategy_skill_transitions"][0]
        self.assertEqual(sk_t["cost"], 2)
        self.assertEqual(sk_t["gained_oper"], "凛冬")
        self.assertEqual(sk_t["pos"], [1192, 190, 79, 88])
        # Check the state right at the strategy_skill step has strategy_skill in legal_actions & cost=2
        sk_step = next(s for s in ep["prep_transitions"] if s["action_id"] == "strategy_skill")
        sk_state = PrepState.from_dict(sk_step["state"])
        self.assertTrue(sk_state.strategy_ready)
        self.assertEqual(sk_state.strategy_cost, 2)
        self.assertIn("strategy_skill", sk_state.legal_actions)
        sk_vec = encoder.encode_prep_action(sk_state, "strategy_skill")
        self.assertEqual(sk_vec[4], 1.0)  # strategy_skill action-type channel

        # End-to-end save to dataset + build samples + train linear BC
        with tempfile.TemporaryDirectory() as tmp:
            ds = EpisodeDataset(Path(tmp) / "data")
            saved = ds.save_episode(ep)
            self.assertTrue(saved["cleared"])
            self.assertEqual(saved["opening_bans"]["banned_pacts"][0]["pos"], [539, 204, 72, 72])
            prep_samples = build_prep_samples(ds, encoder)
            dep_samples = build_deploy_samples(ds, encoder)
            self.assertEqual(len(prep_samples), 7)
            self.assertEqual(len(dep_samples), 2)
            metrics = train_bc_linear(prep_samples, Path(tmp) / "prep.json", epochs=15)
            self.assertEqual(metrics["num_samples"], 7)

    def test_p1_real_video_json_board_and_equips(self) -> None:
        p1_path = Path("D:/Documents/weishu-train/data/manual/p001_mlynar_kazimierz.json")
        if not p1_path.exists():
            self.skipTest("P1 manual JSON not present")
        raw = json.loads(p1_path.read_text(encoding="utf-8"))
        catalog = BattleDataCatalog.from_maa_root(MAA_ROOT) if (MAA_ROOT / "resource/battle_data.json").exists() else BattleDataCatalog.empty()
        ep = compile_manual_episode(raw, catalog, strict_names=bool(catalog.by_name))
        self.assertGreaterEqual(len(ep["board_snapshots"]), 5)
        self.assertGreaterEqual(len(ep["equip_transitions"]), 6)
        r14_snap = next(s for s in ep["board_snapshots"] if s["round"] == 14)
        self.assertEqual(len(r14_snap["final_board"]), 8)
        mlynar = next(u for u in r14_snap["final_board"] if u["oper"] == "玛恩纳")
        self.assertEqual(mlynar["equips"], ["突袭手雷", "变形同构体"])
        self.assertEqual(len(r14_snap["bench"]), 7)

    def test_p2_real_video_json_active_strategy_and_boards(self) -> None:
        p2_path = Path("D:/Documents/weishu-train/data/manual/p002_zima_ursus.json")
        if not p2_path.exists():
            self.skipTest("P2 manual JSON not present")
        raw = json.loads(p2_path.read_text(encoding="utf-8"))
        catalog = BattleDataCatalog.from_maa_root(MAA_ROOT) if (MAA_ROOT / "resource/battle_data.json").exists() else BattleDataCatalog.empty()
        ep = compile_manual_episode(raw, catalog, strict_names=bool(catalog.by_name))
        self.assertTrue(ep["cleared"])
        self.assertEqual(ep["map_id"], "map_12")
        self.assertEqual(ep["strategy"], "怒潮凛冬")
        self.assertEqual(len(ep["opening_bans"]["banned_pacts"]), 10)
        self.assertEqual(len(ep["strategy_skill_transitions"]), 6)
        self.assertGreaterEqual(len(ep["board_snapshots"]), 5)
        sk_steps = [t for t in ep["prep_transitions"] if t["action_id"] == "strategy_skill"]
        self.assertEqual(len(sk_steps), 6)
        for t in sk_steps:
            self.assertTrue(t["state"]["strategy_is_active"])
            self.assertTrue(t["state"]["strategy_ready"])
            self.assertIn("strategy_skill", t["state"]["legal_actions"])
        r14_snap = next(s for s in ep["board_snapshots"] if s["round"] == 14)
        self.assertEqual(len(r14_snap["final_board"]), 8)
        dusk = next(u for u in r14_snap["final_board"] if u["oper"] == "夕")
        self.assertEqual(dusk["equips"], ["变形同构体", "乌萨斯呼吸器"])

        # Verify ban-aware strategy selection coupling for P1 vs P2
        encoder = FeatureEncoder(catalog)
        p2_pick = ep["strategy_pick_transition"]
        self.assertEqual(p2_pick["chosen_strategy"], "怒潮凛冬")
        self.assertFalse(p2_pick["chosen_disabled_by_ban"])
        p2_state = StrategyPickState.from_dict(p2_pick["state"])
        zima_cand = next(c for c in p2_state.candidates if c.name == "怒潮凛冬")
        mlynar_cand = next(c for c in p2_state.candidates if c.name == "玛恩纳")
        zima_vec = encoder.encode_strategy_candidate(p2_state, zima_cand)
        mlynar_vec = encoder.encode_strategy_candidate(p2_state, mlynar_cand)
        self.assertEqual(len(zima_vec), STRATEGY_FEAT_DIM)
        self.assertEqual(zima_vec[11], 0.0)   # disabled_by_ban = 0 (乌萨斯 unbanned in P2)
        self.assertEqual(zima_vec[12], 1.0)   # req_pact_unbanned = 1
        self.assertEqual(mlynar_vec[11], 1.0) # disabled_by_ban = 1 (卡西米尔 banned in P2)
        self.assertEqual(mlynar_vec[19], 0.0) # cleanly_playable = 0

        with tempfile.TemporaryDirectory() as tmp:
            ds = EpisodeDataset(Path(tmp) / "data")
            ds.save_episode(ep)
            strat_samples = build_strategy_samples(ds, encoder)
            self.assertEqual(len(strat_samples), 1)
            self.assertEqual(len(strat_samples[0].candidate_feats[0]), STRATEGY_FEAT_DIM)

    def test_map_catalog_and_server_propagation(self) -> None:
        from weishu_train.config import AppConfig
        from weishu_train.data.map_catalog import ASSETS_MAPS_DIR, MAP_BY_ID, identify_map_from_image
        from weishu_train.server.app import PolicyServerState

        self.assertEqual(len(MAP_BY_ID), 10)
        ref_04 = ASSETS_MAPS_DIR / "map_04.png"
        self.assertTrue(ref_04.exists())
        mid, score = identify_map_from_image(ref_04, mode="crop")
        self.assertEqual(mid, "map_04")
        self.assertGreater(score, 0.9)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig()
            cfg.data_dir = Path(tmp) / "data"
            srv = PolicyServerState(cfg)
            start_res = srv.handle_episode_start(
                {
                    "worker_id": "maa-test",
                    "strategy": "怒潮凛冬",
                    "theme": "Regulation",
                    "map_image": str(ref_04),
                }
            )
            self.assertEqual(start_res["map_id"], "map_04")
            ep_id = start_res["episode_id"]
            srv.handle_act_prep(
                {
                    "worker_id": "maa-test",
                    "episode_id": ep_id,
                    "round": 1,
                    "gold": 4,
                    "shop_cards": [],
                }
            )
            fin = srv.handle_feedback_match(
                {
                    "worker_id": "maa-test",
                    "episode_id": ep_id,
                    "cleared": False,
                    "final_round": 1,
                }
            )
            self.assertTrue(fin["ok"])
            saved = list(srv.dataset.iter_episodes())
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved[0]["map_id"], "map_04")
            self.assertEqual(saved[0]["prep_transitions"][0]["state"]["map_id"], "map_04")


if __name__ == "__main__":
    unittest.main()
