import unittest
from pathlib import Path

from weishu_train.data.battle_data import BattleDataCatalog

MAA_ROOT = Path("D:/Documents/MaaAssistantArknights")


class TestBattleDataCatalog(unittest.TestCase):
    @unittest.skipUnless((MAA_ROOT / "resource" / "battle_data.json").exists(), "MAA repo not present")
    def test_loads_real_maa_resources(self) -> None:
        cat = BattleDataCatalog.from_maa_root(MAA_ROOT)
        self.assertGreater(len(cat.by_name), 300)

        # Regulation tiles.json has 4 safe + 3 path + 1 rear = 8 tiles
        all_tiles = cat.get_all_tiles()
        self.assertEqual(len(all_tiles), 8)
        tile_keys = {t[0] for t in all_tiles}
        self.assertIn("path0", tile_keys)
        self.assertIn("safe0", tile_keys)
        self.assertIn("rear0", tile_keys)

        # Verify priority list from regulation/purchase.json
        wisdel = cat.lookup("char_1035_wisdel")
        self.assertIsNotNone(wisdel)
        assert wisdel is not None
        self.assertGreater(wisdel.maa_priority, 0)
        self.assertTrue(wisdel.is_squad_priority)

        # Verify Amiya form resolves to char_1037_amiya3 (MEDIC) per purchase.json forms
        amiya = cat.lookup("阿米娅")
        self.assertIsNotNone(amiya)
        assert amiya is not None
        self.assertEqual(amiya.char_id, "char_1037_amiya3")
        self.assertTrue(amiya.is_medic)

        # Verify medic vs melee role helpers
        kalts = cat.lookup("凯尔希")
        self.assertIsNotNone(kalts)
        assert kalts is not None
        self.assertTrue(kalts.is_medic)
        self.assertFalse(kalts.is_melee)

        blaze = cat.lookup("煌")
        self.assertIsNotNone(blaze)
        assert blaze is not None
        self.assertTrue(blaze.is_melee)
        self.assertFalse(blaze.is_medic)


if __name__ == "__main__":
    unittest.main()
