"""Converts saved real-game JSONL episodes into feature tensors for BC, IQL, and Deploy training."""

from __future__ import annotations

import math
from dataclasses import dataclass

from weishu_train.features.encoder import FeatureEncoder
from weishu_train.protocol import DeployState, PrepState, StrategyPickState
from weishu_train.storage.dataset import EpisodeDataset


@dataclass
class PrepSample:
    global_feat: list[float]
    candidate_feats: list[list[float]]  # [K, global_dim + action_dim]
    chosen_idx: int
    reward: float
    done: bool
    rtg: float
    next_global_feat: list[float]
    weight: float
    cleared: bool


@dataclass
class DeploySample:
    tile_feat: list[float]
    outcome_label: float  # 0..1 round survival / win label
    match_cleared: float


@dataclass
class StrategySample:
    candidate_feats: list[list[float]]  # [M, STRATEGY_FEAT_DIM]
    chosen_idx: int
    total_return: float
    cleared: bool


def build_prep_samples(
    dataset: EpisodeDataset,
    encoder: FeatureEncoder,
    cleared_only: bool = False,
    min_return: float | None = None,
    return_weighted: bool = False,
    rwr_beta: float = 1.0,
) -> list[PrepSample]:
    samples: list[PrepSample] = []

    for ep in dataset.iter_episodes(cleared_only=cleared_only, min_return=min_return):
        cleared = bool(ep.get("cleared", False))
        transitions = ep.get("prep_transitions", [])
        encoded_states: list[tuple[PrepState, list[float], list[list[float]], int]] = []

        for step in transitions:
            state = PrepState.from_dict(step["state"])
            action_id = str(step.get("action_id", "done"))
            legal = state.legal_actions or [action_id]
            if action_id not in legal:
                legal = list(legal) + [action_id]
            g_feat = encoder.encode_global(state)
            cand_feats = [g_feat + encoder.encode_prep_action(state, aid) for aid in legal]
            chosen_idx = legal.index(action_id)
            encoded_states.append((state, g_feat, cand_feats, chosen_idx))

        for idx, (step, enc) in enumerate(zip(transitions, encoded_states)):
            _, g_feat, cand_feats, chosen_idx = enc
            if idx + 1 < len(encoded_states):
                next_g = encoded_states[idx + 1][1]
            else:
                next_g = g_feat
            rtg = float(step.get("rtg", 0.0))
            if return_weighted:
                weight = min(10.0, math.exp(max(-4.0, min(4.0, rwr_beta * rtg))))
            else:
                weight = 1.0
            samples.append(
                PrepSample(
                    global_feat=g_feat,
                    candidate_feats=cand_feats,
                    chosen_idx=chosen_idx,
                    reward=float(step.get("reward", 0.0)),
                    done=bool(step.get("done", idx == len(transitions) - 1)),
                    rtg=rtg,
                    next_global_feat=next_g,
                    weight=weight,
                    cleared=cleared,
                )
            )

    return samples


def build_deploy_samples(
    dataset: EpisodeDataset,
    encoder: FeatureEncoder,
) -> list[DeploySample]:
    samples: list[DeploySample] = []
    for ep in dataset.iter_episodes():
        for step in ep.get("deploy_transitions", []):
            tile_key = step.get("tile_key")
            if not tile_key:
                continue
            state = DeployState.from_dict(step["state"])
            cand = next((c for c in state.candidates if c.tile_key == tile_key), None)
            if cand is None:
                continue
            feat = encoder.encode_deploy_candidate(state, cand)
            samples.append(
                DeploySample(
                    tile_feat=feat,
                    outcome_label=float(step.get("outcome_label", 0.5)),
                    match_cleared=float(step.get("match_cleared", 0.0)),
                )
            )
    return samples


def build_strategy_samples(
    dataset: EpisodeDataset,
    encoder: FeatureEncoder,
    cleared_only: bool = False,
) -> list[StrategySample]:
    """Build ban-aware strategy selection samples from `2/3 选择策略` transitions."""
    samples: list[StrategySample] = []
    for ep in dataset.iter_episodes(cleared_only=cleared_only):
        pick = ep.get("strategy_pick_transition")
        if not isinstance(pick, dict) or not pick.get("state"):
            continue
        state = StrategyPickState.from_dict(pick["state"])
        chosen = str(pick.get("chosen_strategy", ep.get("strategy", "")))
        if not state.candidates or not chosen:
            continue
        names = [c.name for c in state.candidates]
        if chosen not in names:
            continue
        feats = [encoder.encode_strategy_candidate(state, c) for c in state.candidates]
        samples.append(
            StrategySample(
                candidate_feats=feats,
                chosen_idx=names.index(chosen),
                total_return=float(ep.get("total_return", 0.0)),
                cleared=bool(ep.get("cleared", False)),
            )
        )
    return samples
