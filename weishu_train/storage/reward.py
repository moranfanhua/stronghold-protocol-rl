"""Dense per-round reward shaping and discounted return-to-go computation."""

from __future__ import annotations

from typing import Any

from weishu_train.config import RewardConfig


def compute_round_reward(
    round_feedback: dict[str, Any],
    prev_elite_count: int,
    cfg: RewardConfig,
) -> float:
    """Compute shaped dense reward when transitioning out of a battle round."""
    reward = cfg.round_survive

    round_won = round_feedback.get("round_won")
    if round_won is True:
        reward += cfg.round_win_bonus
    elif round_won is False:
        reward -= cfg.round_win_bonus

    hp_delta = round_feedback.get("hp_delta")
    if isinstance(hp_delta, (int, float)) and hp_delta < 0:
        reward += cfg.hp_loss_coef * abs(float(hp_delta))

    elite_count = int(round_feedback.get("elite_count", prev_elite_count))
    if elite_count > prev_elite_count:
        reward += cfg.promotion_bonus * (elite_count - prev_elite_count)

    return round(float(reward), 6)


def compute_terminal_reward(cleared: bool, final_round: int, cfg: RewardConfig) -> float:
    progress = min(1.0, max(0.0, final_round / max(1, cfg.max_rounds)))
    if cleared:
        return round(cfg.terminal_clear + 0.25 * progress, 6)
    # Failing at round 10 should still score noticeably higher than failing at round 2
    return round(cfg.terminal_fail + 0.5 * progress, 6)


def compute_episode_returns(
    episode: dict[str, Any],
    cfg: RewardConfig,
) -> dict[str, Any]:
    """Attach per-step rewards and discounted Return-to-Go (rtg) to prep & deploy transitions."""
    rounds_fb: dict[int, dict[str, Any]] = {}
    for fb in episode.get("round_feedbacks", []):
        r = int(fb.get("round", 0))
        rounds_fb[r] = fb

    cleared = bool(episode.get("cleared", False))
    final_round = int(episode.get("final_round", 1))
    terminal_r = compute_terminal_reward(cleared, final_round, cfg)

    # Pre-compute round-level shaped rewards keyed by round number
    round_rewards: dict[int, float] = {}
    prev_elites = 0
    for r in sorted(rounds_fb.keys()):
        fb = rounds_fb[r]
        round_rewards[r] = compute_round_reward(fb, prev_elites, cfg)
        prev_elites = max(prev_elites, int(fb.get("elite_count", prev_elites)))

    prep_steps: list[dict[str, Any]] = episode.get("prep_transitions", [])
    if prep_steps:
        # Assign round reward to the LAST prep step of each round; terminal reward to the very last step
        last_idx_for_round: dict[int, int] = {}
        for idx, step in enumerate(prep_steps):
            r = int(step.get("round", step.get("state", {}).get("round", 1)))
            last_idx_for_round[r] = idx

        for idx, step in enumerate(prep_steps):
            step["reward"] = 0.0
            step["done"] = False

        for r, idx in last_idx_for_round.items():
            if r in round_rewards:
                prep_steps[idx]["reward"] += round_rewards[r]

        prep_steps[-1]["reward"] += terminal_r
        prep_steps[-1]["done"] = True

        # Backward discounted return-to-go
        running = 0.0
        for step in reversed(prep_steps):
            running = float(step["reward"]) + cfg.gamma * running
            step["rtg"] = round(running, 6)

    # Attach round outcome label to deploy transitions for supervised Battle/Deploy Scorer
    deploy_steps: list[dict[str, Any]] = episode.get("deploy_transitions", [])
    for step in deploy_steps:
        r = int(step.get("round", step.get("state", {}).get("round", 1)))
        fb = rounds_fb.get(r)
        if fb is not None:
            # Survived this round (next round reached)
            won = fb.get("round_won")
            hp_delta = fb.get("hp_delta")
            if won is not None:
                label = 1.0 if won else 0.0
            elif isinstance(hp_delta, (int, float)):
                label = 1.0 if hp_delta >= 0 else max(0.0, 1.0 + 0.1 * float(hp_delta))
            else:
                label = 1.0
        else:
            # Final round of the match
            label = 1.0 if cleared else 0.0
        step["outcome_label"] = round(float(label), 6)
        step["match_cleared"] = 1.0 if cleared else 0.0

    episode["terminal_reward"] = terminal_r
    episode["total_return"] = round(
        sum(float(s.get("reward", 0.0)) for s in prep_steps) if prep_steps else terminal_r,
        6,
    )
    return episode
