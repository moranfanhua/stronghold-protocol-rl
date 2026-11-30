"""Stage 1 Trainer: Behavior Cloning (BC) & Return-Weighted BC (RWR) for Prep Policy.

Supports both:
  --backend linear : zero external deps, instant training on CPU, saves JSON checkpoint
  --backend torch  : trains PrepScorerNet on CUDA/CPU, saves .pt checkpoint (also usable as IQL/KL anchor)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from weishu_train.config import AppConfig
from weishu_train.data.battle_data import BattleDataCatalog
from weishu_train.features.encoder import ACTION_FEAT_DIM, GLOBAL_FEAT_DIM, FeatureEncoder
from weishu_train.models.linear_scorer import LinearActionScorer
from weishu_train.models.networks import PrepScorerNet, require_torch
from weishu_train.storage.dataset import EpisodeDataset
from weishu_train.train.sample_builder import PrepSample, build_prep_samples


def train_bc_linear(
    samples: list[PrepSample],
    out_path: str | Path,
    epochs: int = 40,
    lr: float = 0.08,
    l2: float = 1e-4,
) -> dict[str, Any]:
    model = LinearActionScorer(GLOBAL_FEAT_DIM + ACTION_FEAT_DIM)
    raw_pairs = [(s.candidate_feats, s.chosen_idx, s.weight) for s in samples]
    metrics = model.fit(raw_pairs, epochs=epochs, lr=lr, l2=l2)
    model.save(out_path, meta={"trainer": "bc_linear", "metrics": metrics})
    return metrics


def train_bc_torch(
    samples: list[PrepSample],
    out_path: str | Path,
    epochs: int = 25,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    hidden_dim: int = 128,
    batch_size: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    torch = require_torch()
    import torch.nn.functional as F

    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    net = PrepScorerNet(GLOBAL_FEAT_DIM, ACTION_FEAT_DIM, hidden_dim=hidden_dim).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    if not samples:
        return {"loss": 0.0, "accuracy": 0.0, "num_samples": 0, "device": str(device)}

    indices = list(range(len(samples)))
    last_loss = 0.0
    last_acc = 0.0

    for _ in range(epochs):
        random.shuffle(indices)
        epoch_loss = 0.0
        correct = 0
        total = 0

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            opt.zero_grad()
            batch_losses = []
            v_losses = []

            for i in batch_idx:
                s = samples[i]
                pair_t = torch.tensor(s.candidate_feats, dtype=torch.float32, device=device)
                logits = net.score_actions(pair_t).unsqueeze(0)
                target = torch.tensor([s.chosen_idx], dtype=torch.long, device=device)
                ce = F.cross_entropy(logits, target) * float(s.weight)
                batch_losses.append(ce)

                g_t = torch.tensor([s.global_feat], dtype=torch.float32, device=device)
                v_pred = net.value(g_t)
                v_target = torch.tensor([s.rtg], dtype=torch.float32, device=device)
                v_losses.append(F.mse_loss(v_pred, v_target))

                if int(logits.argmax(dim=-1).item()) == s.chosen_idx:
                    correct += 1
                total += 1

            loss = torch.stack(batch_losses).mean() + 0.25 * torch.stack(v_losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            epoch_loss += float(loss.item()) * len(batch_idx)

        last_loss = epoch_loss / max(1, total)
        last_acc = correct / max(1, total)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "loss": round(last_loss, 6),
        "accuracy": round(last_acc, 4),
        "num_samples": len(samples),
        "device": str(device),
    }
    torch.save(
        {
            "format": "prep_scorer_torch_v1",
            "global_dim": GLOBAL_FEAT_DIM,
            "action_dim": ACTION_FEAT_DIM,
            "hidden_dim": hidden_dim,
            "state_dict": net.cpu().state_dict(),
            "metrics": metrics,
        },
        out,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Prep Policy via BC / Return-Weighted BC")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--backend", choices=["linear", "torch"], default="linear")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--cleared-only", action="store_true")
    parser.add_argument("--return-weighted", action="store_true")
    parser.add_argument("--rwr-beta", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--hidden-dim", type=int, default=128)
    args = parser.parse_args()

    cfg = AppConfig.load(args.config)
    catalog = BattleDataCatalog.from_maa_root(cfg.maa_root)
    encoder = FeatureEncoder(catalog)
    dataset = EpisodeDataset(cfg.data_dir, reward_cfg=cfg.reward)

    samples = build_prep_samples(
        dataset,
        encoder,
        cleared_only=args.cleared_only,
        return_weighted=args.return_weighted,
        rwr_beta=args.rwr_beta,
    )
    if args.backend == "linear":
        metrics = train_bc_linear(samples, args.out, epochs=args.epochs, lr=args.lr)
    else:
        metrics = train_bc_torch(
            samples,
            args.out,
            epochs=args.epochs,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
        )
    print(json.dumps({"backend": args.backend, "out": args.out, "metrics": metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
