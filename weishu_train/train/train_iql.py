"""Stage 2 Trainer: Offline RL via Implicit Q-Learning (IQL) + AWR with BC KL Anchor.

Why IQL + AWR for real-game MAA data:
  - Never queries OOD actions during Q-learning (uses expectile regression on V(s) instead of max_a Q(s,a))
  - Advantage-Weighted Regression updates the actor only on actions actually seen in real matches
  - Optional KL anchor to the BC checkpoint prevents policy drift on 500-5000 real matches
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

from weishu_train.config import AppConfig
from weishu_train.data.battle_data import BattleDataCatalog
from weishu_train.features.encoder import ACTION_FEAT_DIM, GLOBAL_FEAT_DIM, FeatureEncoder
from weishu_train.models.networks import PrepScorerNet, require_torch
from weishu_train.storage.dataset import EpisodeDataset
from weishu_train.train.sample_builder import PrepSample, build_prep_samples


def train_iql_torch(
    samples: list[PrepSample],
    out_path: str | Path,
    init_checkpoint: str | Path | None = None,
    epochs: int = 30,
    lr: float = 3e-4,
    gamma: float = 0.98,
    expectile: float = 0.7,
    awr_beta: float = 3.0,
    kl_coef: float = 0.05,
    tau: float = 0.005,
    batch_size: int = 64,
    hidden_dim: int = 128,
    seed: int = 42,
) -> dict[str, Any]:
    torch = require_torch()
    import torch.nn.functional as F

    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    net = PrepScorerNet(GLOBAL_FEAT_DIM, ACTION_FEAT_DIM, hidden_dim=hidden_dim).to(device)
    anchor: PrepScorerNet | None = None

    if init_checkpoint and Path(init_checkpoint).exists():
        blob = torch.load(init_checkpoint, map_location=device, weights_only=True)
        hidden_dim = int(blob.get("hidden_dim", hidden_dim))
        net = PrepScorerNet(GLOBAL_FEAT_DIM, ACTION_FEAT_DIM, hidden_dim=hidden_dim).to(device)
        net.load_state_dict(blob["state_dict"])
        if kl_coef > 0:
            anchor = copy.deepcopy(net).eval()
            for p in anchor.parameters():
                p.requires_grad_(False)

    target_net = copy.deepcopy(net).eval()
    for p in target_net.parameters():
        p.requires_grad_(False)

    opt_v = torch.optim.AdamW(net.v_net.parameters(), lr=lr, weight_decay=1e-4)
    opt_q = torch.optim.AdamW(list(net.q1_net.parameters()) + list(net.q2_net.parameters()), lr=lr, weight_decay=1e-4)
    opt_pi = torch.optim.AdamW(net.actor.parameters(), lr=lr, weight_decay=1e-4)

    if not samples:
        return {"v_loss": 0.0, "q_loss": 0.0, "pi_loss": 0.0, "num_samples": 0, "device": str(device)}

    indices = list(range(len(samples)))
    last_v, last_q, last_pi = 0.0, 0.0, 0.0

    for _ in range(epochs):
        random.shuffle(indices)
        sum_v, sum_q, sum_pi, steps = 0.0, 0.0, 0.0, 0

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            g_batch = torch.tensor([samples[i].global_feat for i in batch_idx], dtype=torch.float32, device=device)
            ng_batch = torch.tensor(
                [samples[i].next_global_feat for i in batch_idx], dtype=torch.float32, device=device
            )
            chosen_pairs = torch.tensor(
                [samples[i].candidate_feats[samples[i].chosen_idx] for i in batch_idx],
                dtype=torch.float32,
                device=device,
            )
            r_batch = torch.tensor([samples[i].reward for i in batch_idx], dtype=torch.float32, device=device)
            d_batch = torch.tensor(
                [1.0 if samples[i].done else 0.0 for i in batch_idx], dtype=torch.float32, device=device
            )

            # 1. Expectile regression for V(s)
            with torch.no_grad():
                tq1, tq2 = target_net.q_values(chosen_pairs)
                q_min = torch.minimum(tq1, tq2)
            v_pred = net.value(g_batch)
            diff = q_min - v_pred
            weight = torch.where(diff > 0, expectile, 1.0 - expectile)
            v_loss = (weight * (diff**2)).mean()
            opt_v.zero_grad()
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(net.v_net.parameters(), 1.0)
            opt_v.step()

            # 2. TD regression for Q1, Q2 using V(s')
            with torch.no_grad():
                next_v = net.value(ng_batch)
                q_target = r_batch + gamma * (1.0 - d_batch) * next_v
            q1, q2 = net.q_values(chosen_pairs)
            q_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)
            opt_q.zero_grad()
            q_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(net.q1_net.parameters()) + list(net.q2_net.parameters()), 1.0)
            opt_q.step()

            # 3. AWR Actor update with optional KL anchor to BC
            with torch.no_grad():
                adv = q_min - net.value(g_batch)
                adv_weights = torch.exp(torch.clamp(awr_beta * adv, max=5.0))

            pi_losses = []
            for local_pos, i in enumerate(batch_idx):
                s = samples[i]
                cand_t = torch.tensor(s.candidate_feats, dtype=torch.float32, device=device)
                logits = net.score_actions(cand_t).unsqueeze(0)
                target = torch.tensor([s.chosen_idx], dtype=torch.long, device=device)
                ce = F.cross_entropy(logits, target) * adv_weights[local_pos]
                if anchor is not None and kl_coef > 0:
                    with torch.no_grad():
                        ref_logits = anchor.score_actions(cand_t).unsqueeze(0)
                        ref_probs = F.softmax(ref_logits, dim=-1)
                    log_probs = F.log_softmax(logits, dim=-1)
                    kl = F.kl_div(log_probs, ref_probs, reduction="batchmean")
                    ce = ce + kl_coef * kl
                pi_losses.append(ce)

            pi_loss = torch.stack(pi_losses).mean()
            opt_pi.zero_grad()
            pi_loss.backward()
            torch.nn.utils.clip_grad_norm_(net.actor.parameters(), 1.0)
            opt_pi.step()

            # Soft update target Q networks
            with torch.no_grad():
                for tp, p in zip(target_net.parameters(), net.parameters()):
                    tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

            sum_v += float(v_loss.item())
            sum_q += float(q_loss.item())
            sum_pi += float(pi_loss.item())
            steps += 1

        last_v = sum_v / max(1, steps)
        last_q = sum_q / max(1, steps)
        last_pi = sum_pi / max(1, steps)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "v_loss": round(last_v, 6),
        "q_loss": round(last_q, 6),
        "pi_loss": round(last_pi, 6),
        "num_samples": len(samples),
        "device": str(device),
    }
    torch.save(
        {
            "format": "prep_scorer_torch_v1",
            "trainer": "iql_awr",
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
    parser = argparse.ArgumentParser(description="Train Prep Policy via Offline IQL + AWR")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--init", type=str, default=None, help="Optional BC checkpoint used for init & KL anchor")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--expectile", type=float, default=0.7)
    parser.add_argument("--awr-beta", type=float, default=3.0)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--hidden-dim", type=int, default=128)
    args = parser.parse_args()

    cfg = AppConfig.load(args.config)
    catalog = BattleDataCatalog.from_maa_root(cfg.maa_root)
    encoder = FeatureEncoder(catalog)
    dataset = EpisodeDataset(cfg.data_dir, reward_cfg=cfg.reward)
    samples = build_prep_samples(dataset, encoder)

    metrics = train_iql_torch(
        samples=samples,
        out_path=args.out,
        init_checkpoint=args.init,
        epochs=args.epochs,
        lr=args.lr,
        gamma=cfg.reward.gamma,
        expectile=args.expectile,
        awr_beta=args.awr_beta,
        kl_coef=args.kl_coef,
        hidden_dim=args.hidden_dim,
    )
    print(json.dumps({"trainer": "iql_awr", "out": args.out, "metrics": metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
