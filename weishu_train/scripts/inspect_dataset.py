"""Inspect collected real-game episodes, win rate, and per-policy stats."""

from __future__ import annotations

import argparse
import json

from weishu_train.config import AppConfig
from weishu_train.storage.dataset import EpisodeDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Stronghold Protocol training dataset")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = AppConfig.load(args.config)
    ds = EpisodeDataset(cfg.data_dir, reward_cfg=cfg.reward)
    print(json.dumps(ds.summary(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
