"""Battle / Deploy Tile Scorer trainer using dense per-round real-game survival labels."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from weishu_train.config import AppConfig
from weishu_train.data.battle_data import BattleDataCatalog
from weishu_train.features.encoder import TILE_FEAT_DIM, FeatureEncoder
from weishu_train.models.linear_scorer import LinearBinaryScorer
from weishu_train.models.networks import DeployScorerNet, require_torch
from weishu_train.storage.dataset import EpisodeDataset
from weishu_train.train.sample_builder import DeploySample, build_deploy_samples


def train_deploy_linear(
    samples: list[DeploySample],
    out_path: str | Path,
    epochs: int = 50,
    lr: float = 0.08,
    l2: float = 1e-4,
) -> dict[str, Any]:
    model = LinearBinaryScorer(TILE_FEAT_DIM)
    pairs = [(s.tile_feat, 0.7 * s.outcome_label + 0.3 * s.match_cleared) for s in samples]
    metrics = model.fit(pairs, epochs=epochs, lr=lr, l2=l2)
    model.save(out_path, meta={"trainer": "deploy_linear", "metrics": metrics})
    return metrics


def train_deploy_torch(
    samples: list[DeploySample],
    out_path: str | Path,
    epochs: int = 30,
    lr: float = 5e-4,
    hidden_dim: int = 96,
    batch_size: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    torch = require_torch()
    import torch.nn.functional as F

    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = DeployScorerNet(TILE_FEAT_DIM, hidden_dim=hidden_dim).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)

    if not samples:
        return {"bce_loss": 0.0, "num_samples": 0, "device": str(device)}

    xs = [s.tile_feat for s in samples]
    ys = [0.7 * s.outcome_label + 0.3 * s.match_cleared for s in samples]
    indices = list(range(len(samples)))
    last_loss = 0.0

    for _ in range(epochs):
        random.shuffle(indices)
        loss_sum = 0.0
        for start in range(0, len(indices), batch_size):
            b = indices[start : start + batch_size]
            x_t = torch.tensor([xs[i] for i in b], dtype=torch.float32, device=device)
            y_t = torch.tensor([ys[i] for i in b], dtype=torch.float32, device=device)
            logits = net(x_t)
            loss = F.binary_cross_entropy_with_logits(logits, y_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * len(b)
        last_loss = loss_sum / len(samples)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics = {"bce_loss": round(last_loss, 6), "num_samples": len(samples), "device": str(device)}
    torch.save(
        {
            "format": "deploy_scorer_torch_v1",
            "tile_dim": TILE_FEAT_DIM,
            "hidden_dim": hidden_dim,
            "state_dict": net.cpu().state_dict(),
            "metrics": metrics,
        },
        out,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Battle/Deploy Tile Scorer")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--backend", choices=["linear", "torch"], default="linear")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--hidden-dim", type=int, default=96)
    args = parser.parse_args()

    cfg = AppConfig.load(args.config)
    catalog = BattleDataCatalog.from_maa_root(cfg.maa_root)
    encoder = FeatureEncoder(catalog)
    dataset = EpisodeDataset(cfg.data_dir, reward_cfg=cfg.reward)
    samples = build_deploy_samples(dataset, encoder)

    if args.backend == "linear":
        metrics = train_deploy_linear(samples, args.out, epochs=args.epochs, lr=args.lr)
    else:
        metrics = train_deploy_torch(samples, args.out, epochs=args.epochs, lr=args.lr, hidden_dim=args.hidden_dim)
    print(json.dumps({"backend": args.backend, "out": args.out, "metrics": metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
