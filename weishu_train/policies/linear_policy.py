"""Policy backed by pure-Python LinearActionScorer / LinearBinaryScorer checkpoints."""

from __future__ import annotations

import math
import random
from pathlib import Path

from weishu_train.features.encoder import FeatureEncoder
from weishu_train.models.linear_scorer import LinearActionScorer, LinearBinaryScorer
from weishu_train.policies.base import BasePolicy, parse_prep_action_id
from weishu_train.policies.rule_baseline import RuleBaselinePolicy
from weishu_train.protocol import (
    DeployActionResponse,
    DeployState,
    PrepActionResponse,
    PrepState,
)


class LinearPolicy(BasePolicy):
    def __init__(
        self,
        encoder: FeatureEncoder,
        prep_model: LinearActionScorer | None = None,
        deploy_model: LinearBinaryScorer | None = None,
        temperature: float = 0.3,
        epsilon: float = 0.05,
        name: str = "linear_scorer",
        seed: int | None = None,
    ) -> None:
        self.encoder = encoder
        self.prep_model = prep_model
        self.deploy_model = deploy_model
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
    ) -> "LinearPolicy":
        prep_m = LinearActionScorer.load(prep_ckpt) if prep_ckpt and Path(prep_ckpt).exists() else None
        dep_m = LinearBinaryScorer.load(deploy_ckpt) if deploy_ckpt and Path(deploy_ckpt).exists() else None
        tag = Path(prep_ckpt).stem if prep_ckpt and prep_m else "linear_untrained"
        return cls(
            encoder=encoder,
            prep_model=prep_m,
            deploy_model=dep_m,
            temperature=temperature,
            epsilon=epsilon,
            name=f"linear:{tag}",
        )

    def select_prep(self, state: PrepState) -> PrepActionResponse:
        if self.prep_model is None:
            return self._fallback.select_prep(state)

        legal = state.legal_actions or ["done"]
        feats = [self.encoder.encode_prep_pair(state, aid) for aid in legal]
        probs = self.prep_model.action_probs(feats, temperature=max(1e-3, self.temperature))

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
            value=0.0,
            probs={k: round(v, 4) for k, v in zip(legal, probs)},
            policy_name=self.name,
        )

    def select_deploy(self, state: DeployState) -> DeployActionResponse:
        if self.deploy_model is None or not state.candidates:
            return self._fallback.select_deploy(state)

        scores: dict[str, float] = {}
        for cand in state.candidates:
            feat = self.encoder.encode_deploy_candidate(state, cand)
            scores[cand.tile_key] = round(self.deploy_model.predict(feat), 5)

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
