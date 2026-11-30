"""PyTorch neural policy for GPU-trained PrepScorerNet & DeployScorerNet checkpoints."""

from __future__ import annotations

import math
import random
from pathlib import Path

from weishu_train.features.encoder import ACTION_FEAT_DIM, GLOBAL_FEAT_DIM, TILE_FEAT_DIM, FeatureEncoder
from weishu_train.models.networks import DeployScorerNet, PrepScorerNet, require_torch
from weishu_train.policies.base import BasePolicy, parse_prep_action_id
from weishu_train.policies.rule_baseline import RuleBaselinePolicy
from weishu_train.protocol import (
    DeployActionResponse,
    DeployState,
    PrepActionResponse,
    PrepState,
)


class NeuralPolicy(BasePolicy):
    def __init__(
        self,
        encoder: FeatureEncoder,
        prep_net: PrepScorerNet | None = None,
        deploy_net: DeployScorerNet | None = None,
        temperature: float = 0.3,
        epsilon: float = 0.05,
        name: str = "torch_neural",
        seed: int | None = None,
    ) -> None:
        self.torch = require_torch()
        self.encoder = encoder
        self.prep_net = prep_net
        self.deploy_net = deploy_net
        self.temperature = temperature
        self.epsilon = epsilon
        self.name = name
        self._rng = random.Random(seed)
        self._fallback = RuleBaselinePolicy(encoder.catalog)

    @classmethod
    def from_checkpoints(
        cls,
        encoder: FeatureEncoder,
        prep_ckpt: str | Path | None = None,
        deploy_ckpt: str | Path | None = None,
        temperature: float = 0.3,
        epsilon: float = 0.05,
    ) -> "NeuralPolicy":
        torch = require_torch()
        prep_net: PrepScorerNet | None = None
        deploy_net: DeployScorerNet | None = None

        if prep_ckpt and Path(prep_ckpt).exists():
            blob = torch.load(prep_ckpt, map_location="cpu", weights_only=True)
            hidden = int(blob.get("hidden_dim", 128))
            prep_net = PrepScorerNet(
                global_dim=int(blob.get("global_dim", GLOBAL_FEAT_DIM)),
                action_dim=int(blob.get("action_dim", ACTION_FEAT_DIM)),
                hidden_dim=hidden,
            )
            prep_net.load_state_dict(blob["state_dict"])
            prep_net.eval()

        if deploy_ckpt and Path(deploy_ckpt).exists():
            blob = torch.load(deploy_ckpt, map_location="cpu", weights_only=True)
            hidden = int(blob.get("hidden_dim", 96))
            deploy_net = DeployScorerNet(
                tile_dim=int(blob.get("tile_dim", TILE_FEAT_DIM)),
                hidden_dim=hidden,
            )
            deploy_net.load_state_dict(blob["state_dict"])
            deploy_net.eval()

        tag = Path(prep_ckpt).stem if prep_ckpt and prep_net else "torch_untrained"
        return cls(
            encoder=encoder,
            prep_net=prep_net,
            deploy_net=deploy_net,
            temperature=temperature,
            epsilon=epsilon,
            name=f"torch:{tag}",
        )

    def select_prep(self, state: PrepState) -> PrepActionResponse:
        if self.prep_net is None:
            return self._fallback.select_prep(state)

        torch = self.torch
        legal = state.legal_actions or ["done"]
        g_feat = self.encoder.encode_global(state)
        pairs = [g_feat + self.encoder.encode_prep_action(state, aid) for aid in legal]

        with torch.no_grad():
            pair_t = torch.tensor(pairs, dtype=torch.float32)
            g_t = torch.tensor([g_feat], dtype=torch.float32)
            logits = self.prep_net.score_actions(pair_t)
            val = float(self.prep_net.value(g_t).item())
            t = max(1e-3, self.temperature)
            probs_t = torch.softmax(logits / t, dim=-1)
            probs = [float(x) for x in probs_t.tolist()]

        if self.epsilon > 0 and self._rng.random() < self.epsilon:
            chosen_idx = self._rng.randrange(len(legal))
        elif self.temperature <= 1e-3:
            chosen_idx = probs.index(max(probs))
        else:
            chosen_idx = self._rng.choices(range(len(legal)), weights=probs, k=1)[0]

        aid = legal[chosen_idx]
        action, slot_idx, card_x = parse_prep_action_id(state, aid)
        p_chosen = max(1e-9, probs[chosen_idx])
        return PrepActionResponse(
            action_id=aid,
            action=action,
            slot_idx=slot_idx,
            card_x=card_x,
            log_prob=round(math.log(p_chosen), 6),
            value=round(val, 5),
            probs={k: round(v, 4) for k, v in zip(legal, probs)},
            policy_name=self.name,
        )

    def select_deploy(self, state: DeployState) -> DeployActionResponse:
        if self.deploy_net is None or not state.candidates:
            return self._fallback.select_deploy(state)

        torch = self.torch
        feats = [self.encoder.encode_deploy_candidate(state, c) for c in state.candidates]
        with torch.no_grad():
            x_t = torch.tensor(feats, dtype=torch.float32)
            probs = torch.sigmoid(self.deploy_net(x_t)).tolist()

        scores = {c.tile_key: round(float(p), 5) for c, p in zip(state.candidates, probs)}
        if self.epsilon > 0 and self._rng.random() < self.epsilon:
            best_key = self._rng.choice(list(scores.keys()))
        else:
            best_key = max(scores, key=lambda k: scores[k])

        return DeployActionResponse(
            tile_key=best_key,
            score=scores[best_key],
            scores=scores,
            policy_name=self.name,
        )
