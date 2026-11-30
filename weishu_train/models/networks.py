"""PyTorch neural architectures for real-game Stronghold Protocol training.

Designed for 500-5000 real matches:
  - Compact entity/action scorer (~100k params) to avoid overfitting on small real-game datasets
  - Shared state encoder + per-action actor head + twin Q heads + V head (directly supports BC, RWR, and IQL/AWR)
  - Separate DeployScorerNet predicting round survival probability over candidate tiles
"""

from __future__ import annotations

from typing import Any

from weishu_train.features.encoder import ACTION_FEAT_DIM, GLOBAL_FEAT_DIM, TILE_FEAT_DIM

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - optional until user installs PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


def require_torch() -> Any:
    if torch is None:
        raise RuntimeError(
            "PyTorch is not installed. Install it for GPU training, e.g.:\n"
            "  pip install --pre torch --index-url https://download.pytorch.org/whl/cu128"
        )
    return torch


if nn is not None:

    class PrepScorerNet(nn.Module):
        """Actor + Value + Twin-Q network over variable-size legal prep action sets."""

        def __init__(
            self,
            global_dim: int = GLOBAL_FEAT_DIM,
            action_dim: int = ACTION_FEAT_DIM,
            hidden_dim: int = 128,
        ) -> None:
            super().__init__()
            self.global_dim = global_dim
            self.action_dim = action_dim
            self.hidden_dim = hidden_dim
            pair_dim = global_dim + action_dim

            self.actor = nn.Sequential(
                nn.Linear(pair_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
            self.v_net = nn.Sequential(
                nn.Linear(global_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            self.q1_net = nn.Sequential(
                nn.Linear(pair_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            self.q2_net = nn.Sequential(
                nn.Linear(pair_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )

        def score_actions(self, pair_feats: "torch.Tensor") -> "torch.Tensor":
            """pair_feats: [..., K, global_dim + action_dim] -> logits [..., K]."""
            return self.actor(pair_feats).squeeze(-1)

        def value(self, global_feats: "torch.Tensor") -> "torch.Tensor":
            """global_feats: [B, global_dim] -> V(s) [B]."""
            return self.v_net(global_feats).squeeze(-1)

        def q_values(self, pair_feats: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
            """pair_feats: [..., global_dim + action_dim] -> (Q1, Q2)."""
            return self.q1_net(pair_feats).squeeze(-1), self.q2_net(pair_feats).squeeze(-1)


    class DeployScorerNet(nn.Module):
        """Scores candidate deployment tiles by predicted round survival probability."""

        def __init__(self, tile_dim: int = TILE_FEAT_DIM, hidden_dim: int = 96) -> None:
            super().__init__()
            self.tile_dim = tile_dim
            self.hidden_dim = hidden_dim
            self.net = nn.Sequential(
                nn.Linear(tile_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )

        def forward(self, tile_feats: "torch.Tensor") -> "torch.Tensor":
            return self.net(tile_feats).squeeze(-1)

else:

    class PrepScorerNet:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()

    class DeployScorerNet:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()
