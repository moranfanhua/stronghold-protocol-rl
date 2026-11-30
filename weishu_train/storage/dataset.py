"""Append-only JSONL episode store + SQLite index for fast filtering & analytics."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from weishu_train.config import RewardConfig
from weishu_train.storage.reward import compute_episode_returns


@dataclass
class EpisodeBuffer:
    episode_id: str
    worker_id: str
    strategy: str = ""
    theme: str = "Regulation"
    map_id: str = ""
    target: int = 3
    policy_name: str = "rule"
    opening_bans: dict[str, Any] = field(default_factory=dict)
    last_hp: int = -1
    started_at: float = field(default_factory=time.time)
    prep_transitions: list[dict[str, Any]] = field(default_factory=list)
    deploy_transitions: list[dict[str, Any]] = field(default_factory=list)
    round_feedbacks: list[dict[str, Any]] = field(default_factory=list)

    def to_episode_dict(
        self,
        cleared: bool,
        final_round: int,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "episode_id": self.episode_id,
            "worker_id": self.worker_id,
            "strategy": self.strategy,
            "theme": self.theme,
            "map_id": self.map_id,
            "target": self.target,
            "policy_name": self.policy_name,
            "opening_bans": self.opening_bans,
            "started_at": self.started_at,
            "ended_at": time.time(),
            "cleared": bool(cleared),
            "final_round": int(final_round),
            "prep_transitions": self.prep_transitions,
            "deploy_transitions": self.deploy_transitions,
            "round_feedbacks": self.round_feedbacks,
        }
        if extra:
            payload["meta"] = extra
        return payload


class EpisodeDataset:
    """Thread-safe persistent store for real-game MAA episodes."""

    def __init__(self, data_dir: str | Path, reward_cfg: RewardConfig | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.episodes_dir = self.data_dir / "episodes"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "index.sqlite"
        self.reward_cfg = reward_cfg or RewardConfig()
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    worker_id TEXT NOT NULL,
                    strategy TEXT,
                    theme TEXT,
                    policy_name TEXT,
                    cleared INTEGER NOT NULL,
                    final_round INTEGER NOT NULL,
                    prep_steps INTEGER NOT NULL,
                    deploy_steps INTEGER NOT NULL,
                    total_return REAL NOT NULL,
                    ended_at REAL NOT NULL,
                    file_name TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def new_episode_id(worker_id: str) -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        short = uuid.uuid4().hex[:8]
        return f"{ts}_{worker_id}_{short}"

    def save_episode(self, episode: dict[str, Any]) -> dict[str, Any]:
        enriched = compute_episode_returns(episode, self.reward_cfg)
        day_tag = datetime.now(timezone.utc).strftime("%Y%m%d")
        file_name = f"episodes_{day_tag}.jsonl"
        file_path = self.episodes_dir / file_name

        line = json.dumps(enriched, ensure_ascii=False)
        with self._lock:
            with file_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            with closing(sqlite3.connect(self.db_path)) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO episodes (
                        episode_id, worker_id, strategy, theme, policy_name,
                        cleared, final_round, prep_steps, deploy_steps,
                        total_return, ended_at, file_name
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        enriched["episode_id"],
                        enriched.get("worker_id", "maa-0"),
                        enriched.get("strategy", ""),
                        enriched.get("theme", "Regulation"),
                        enriched.get("policy_name", "unknown"),
                        1 if enriched.get("cleared") else 0,
                        int(enriched.get("final_round", 1)),
                        len(enriched.get("prep_transitions", [])),
                        len(enriched.get("deploy_transitions", [])),
                        float(enriched.get("total_return", 0.0)),
                        float(enriched.get("ended_at", time.time())),
                        file_name,
                    ),
                )
                conn.commit()
        return enriched

    def iter_episodes(
        self,
        cleared_only: bool = False,
        min_return: float | None = None,
        policy_names: set[str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        for path in sorted(self.episodes_dir.glob("episodes_*.jsonl")):
            with path.open("r", encoding="utf-8") as f:
                for raw_line in f:
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    ep = json.loads(raw_line)
                    if cleared_only and not ep.get("cleared"):
                        continue
                    if min_return is not None and float(ep.get("total_return", 0.0)) < min_return:
                        continue
                    if policy_names and ep.get("policy_name") not in policy_names:
                        continue
                    yield ep

    def summary(self) -> dict[str, Any]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(SUM(cleared), 0),
                    COALESCE(AVG(final_round), 0.0),
                    COALESCE(SUM(prep_steps), 0),
                    COALESCE(SUM(deploy_steps), 0),
                    COALESCE(AVG(total_return), 0.0)
                FROM episodes
                """
            ).fetchone()
            by_policy_rows = conn.execute(
                """
                SELECT policy_name, COUNT(*), SUM(cleared), AVG(final_round), AVG(total_return)
                FROM episodes
                GROUP BY policy_name
                ORDER BY COUNT(*) DESC
                """
            ).fetchall()

        total = int(row[0]) if row else 0
        cleared = int(row[1]) if row else 0
        by_policy = [
            {
                "policy_name": r[0],
                "episodes": int(r[1]),
                "cleared": int(r[2]),
                "win_rate": round(int(r[2]) / max(1, int(r[1])), 4),
                "avg_round": round(float(r[3]), 2),
                "avg_return": round(float(r[4]), 4),
            }
            for r in by_policy_rows
        ]
        return {
            "total_episodes": total,
            "cleared_episodes": cleared,
            "win_rate": round(cleared / max(1, total), 4),
            "avg_final_round": round(float(row[2]), 2) if row else 0.0,
            "total_prep_steps": int(row[3]) if row else 0,
            "total_deploy_steps": int(row[4]) if row else 0,
            "avg_return": round(float(row[5]), 4) if row else 0.0,
            "by_policy": by_policy,
        }
