from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    mode: str = "rpc"  # "rpc" | "record"
    policy_backend: str = "rule"  # "rule" | "linear" | "torch"
    prep_checkpoint: str = ""
    deploy_checkpoint: str = ""
    temperature: float = 0.3
    epsilon: float = 0.05
    record_only: bool = False


@dataclass
class RewardConfig:
    gamma: float = 0.98
    terminal_clear: float = 1.0
    terminal_fail: float = -1.0
    round_survive: float = 0.08
    round_win_bonus: float = 0.05
    hp_loss_coef: float = -0.04
    promotion_bonus: float = 0.06
    medic_bonus: float = 0.04
    max_rounds: int = 12


@dataclass
class AppConfig:
    maa_root: Path = Path("D:/Documents/MaaAssistantArknights")
    data_dir: Path = Path("D:/Documents/weishu-train/data")
    checkpoint_dir: Path = Path("D:/Documents/weishu-train/checkpoints")
    server: ServerConfig = field(default_factory=ServerConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "AppConfig":
        if path is None:
            default_path = Path(__file__).resolve().parent.parent / "config.default.json"
            if default_path.exists():
                path = default_path
            else:
                return cls()
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AppConfig":
        srv_raw = raw.get("server", {})
        rew_raw = raw.get("reward", {})
        return cls(
            maa_root=Path(raw.get("maa_root", "D:/Documents/MaaAssistantArknights")),
            data_dir=Path(raw.get("data_dir", "D:/Documents/weishu-train/data")),
            checkpoint_dir=Path(raw.get("checkpoint_dir", "D:/Documents/weishu-train/checkpoints")),
            server=ServerConfig(**{k: v for k, v in srv_raw.items() if k in ServerConfig.__dataclass_fields__}),
            reward=RewardConfig(**{k: v for k, v in rew_raw.items() if k in RewardConfig.__dataclass_fields__}),
        )
