"""Multi-worker localhost HTTP Policy Server for MAA StrongholdProtocolTaskPlugin."""

from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from weishu_train.config import AppConfig
from weishu_train.data.battle_data import BattleDataCatalog
from weishu_train.data.map_catalog import identify_map_from_image
from weishu_train.data.operator_pacts import enrich_prep_state, load_operator_pacts
from weishu_train.features.encoder import FeatureEncoder
from weishu_train.policies.base import BasePolicy
from weishu_train.policies.linear_policy import LinearPolicy
from weishu_train.policies.neural_policy import NeuralPolicy
from weishu_train.policies.rule_baseline import RuleBaselinePolicy
from weishu_train.protocol import DeployState, OpeningBans, PrepState, RoundStrategyPickState
from weishu_train.storage.dataset import EpisodeBuffer, EpisodeDataset


def build_policy(cfg: AppConfig, encoder: FeatureEncoder) -> BasePolicy:
    backend = cfg.server.policy_backend.lower()
    if backend == "linear":
        return LinearPolicy.from_checkpoints(
            encoder=encoder,
            prep_ckpt=cfg.server.prep_checkpoint or None,
            deploy_ckpt=cfg.server.deploy_checkpoint or None,
            temperature=cfg.server.temperature,
            epsilon=cfg.server.epsilon,
        )
    if backend == "torch":
        return NeuralPolicy.from_checkpoints(
            encoder=encoder,
            prep_ckpt=cfg.server.prep_checkpoint or None,
            deploy_ckpt=cfg.server.deploy_checkpoint or None,
            temperature=cfg.server.temperature,
            epsilon=cfg.server.epsilon,
        )
    return RuleBaselinePolicy(encoder.catalog)


class PolicyServerState:
    """Thread-safe coordinator managing active episodes across N MAA workers + hot-reloadable policy."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.catalog = BattleDataCatalog.from_maa_root(cfg.maa_root)
        self.operator_pacts = load_operator_pacts()
        self.encoder = FeatureEncoder(self.catalog)
        self.dataset = EpisodeDataset(cfg.data_dir, reward_cfg=cfg.reward)
        self.policy: BasePolicy = build_policy(cfg, self.encoder)
        self._lock = threading.Lock()
        self._active: dict[str, EpisodeBuffer] = {}  # episode_id -> EpisodeBuffer
        self._worker_ep: dict[str, str] = {}  # worker_id -> latest episode_id

    def _get_or_create_episode(self, worker_id: str, episode_id: str = "", strategy: str = "") -> EpisodeBuffer:
        if episode_id and episode_id in self._active:
            return self._active[episode_id]
        if not episode_id and worker_id in self._worker_ep:
            eid = self._worker_ep[worker_id]
            if eid in self._active:
                return self._active[eid]
        new_id = episode_id or self.dataset.new_episode_id(worker_id)
        buf = EpisodeBuffer(
            episode_id=new_id,
            worker_id=worker_id,
            strategy=strategy,
            policy_name=self.policy.name,
        )
        self._active[new_id] = buf
        self._worker_ep[worker_id] = new_id
        return buf

    def handle_episode_start(self, payload: dict[str, Any]) -> dict[str, Any]:
        worker_id = str(payload.get("worker_id", "maa-0"))
        strategy = str(payload.get("strategy", ""))
        theme = str(payload.get("theme", "Regulation"))
        target = int(payload.get("target", 3))
        map_id = str(payload.get("map_id", ""))
        map_score = -1.0
        map_image = str(payload.get("map_image", ""))
        if not map_id and map_image:
            try:
                map_id, map_score = identify_map_from_image(map_image, mode="auto")
            except Exception:
                map_id = ""
        opening_bans = OpeningBans.from_dict(payload.get("opening_bans")).to_dict()
        with self._lock:
            ep_id = self.dataset.new_episode_id(worker_id)
            buf = EpisodeBuffer(
                episode_id=ep_id,
                worker_id=worker_id,
                strategy=strategy,
                theme=theme,
                map_id=map_id,
                target=target,
                policy_name=str(payload.get("policy_name", self.policy.name)),
                opening_bans=opening_bans,
            )
            self._active[ep_id] = buf
            self._worker_ep[worker_id] = ep_id
        return {
            "ok": True,
            "episode_id": ep_id,
            "policy_name": buf.policy_name,
            "map_id": map_id,
            "map_score": map_score,
        }

    def handle_act_prep(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = enrich_prep_state(PrepState.from_dict(payload), self.operator_pacts)
        with self._lock:
            policy = self.policy
            buf = self._get_or_create_episode(state.worker_id, state.episode_id, state.strategy)
            state.episode_id = buf.episode_id
            if not state.map_id and buf.map_id:
                state.map_id = buf.map_id
            elif state.map_id and not buf.map_id:
                buf.map_id = state.map_id
            if state.hp >= 0:
                buf.last_hp = state.hp
            if state.opening_bans.is_empty() and buf.opening_bans:
                state.opening_bans = OpeningBans.from_dict(buf.opening_bans)
            elif not state.opening_bans.is_empty() and not buf.opening_bans:
                buf.opening_bans = state.opening_bans.to_dict()
        resp = policy.select_prep(state)
        with self._lock:
            buf.prep_transitions.append(
                {
                    "ts": time.time(),
                    "round": state.round,
                    "state": state.to_dict(),
                    "action_id": resp.action_id,
                    "log_prob": resp.log_prob,
                    "value": resp.value,
                    "policy_name": resp.policy_name,
                    "source": "rpc",
                }
            )
        out = resp.to_dict()
        out["episode_id"] = state.episode_id
        return out

    def handle_act_deploy(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = DeployState.from_dict(payload)
        with self._lock:
            policy = self.policy
            buf = self._get_or_create_episode(state.worker_id, state.episode_id)
            state.episode_id = buf.episode_id
            if not state.map_id and buf.map_id:
                state.map_id = buf.map_id
            elif state.map_id and not buf.map_id:
                buf.map_id = state.map_id
        resp = policy.select_deploy(state)
        with self._lock:
            buf.deploy_transitions.append(
                {
                    "ts": time.time(),
                    "round": state.round,
                    "state": state.to_dict(),
                    "tile_key": resp.tile_key,
                    "score": resp.score,
                    "policy_name": resp.policy_name,
                    "source": "rpc",
                }
            )
        out = resp.to_dict()
        out["episode_id"] = state.episode_id
        return out

    def handle_act_round_strategy(self, state: RoundStrategyPickState) -> dict[str, Any]:
        with self._lock:
            policy = self.policy
        slot = policy.select_round_strategy(state)
        if slot is not None and state.selectable_candidate(slot) is None:
            raise ValueError("Policy selected an unavailable round strategy slot")
        return {"ok": True, "episode_id": state.episode_id, "round": state.round, "slot": slot}

    def handle_record_transition(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Shadow record mode: MAA runs its native rule and sends (state, chosen_action) for BC logging."""
        kind = str(payload.get("kind", "prep"))
        state_raw = payload.get("state", {})
        if kind == "prep":
            state = enrich_prep_state(PrepState.from_dict(state_raw), self.operator_pacts)
            action_id = str(payload.get("action", "done"))
            with self._lock:
                buf = self._get_or_create_episode(state.worker_id, state.episode_id, state.strategy)
                if not state.map_id and buf.map_id:
                    state.map_id = buf.map_id
                if state.hp >= 0:
                    buf.last_hp = state.hp
                if state.opening_bans.is_empty() and buf.opening_bans:
                    state.opening_bans = OpeningBans.from_dict(buf.opening_bans)
                elif not state.opening_bans.is_empty() and not buf.opening_bans:
                    buf.opening_bans = state.opening_bans.to_dict()
                buf.policy_name = str(payload.get("policy_name", "maa_native"))
                buf.prep_transitions.append(
                    {
                        "ts": time.time(),
                        "round": state.round,
                        "state": state.to_dict(),
                        "action_id": action_id,
                        "log_prob": 0.0,
                        "value": 0.0,
                        "policy_name": buf.policy_name,
                        "source": "record",
                    }
                )
            return {"ok": True, "episode_id": buf.episode_id, "recorded": "prep"}

        if kind == "deploy":
            state = DeployState.from_dict(state_raw)
            tile_key = payload.get("tile_key")
            with self._lock:
                buf = self._get_or_create_episode(state.worker_id, state.episode_id)
                if not state.map_id and buf.map_id:
                    state.map_id = buf.map_id
                buf.deploy_transitions.append(
                    {
                        "ts": time.time(),
                        "round": state.round,
                        "state": state.to_dict(),
                        "tile_key": tile_key,
                        "score": 0.0,
                        "policy_name": str(payload.get("policy_name", "maa_native")),
                        "source": "record",
                    }
                )
            return {"ok": True, "episode_id": buf.episode_id, "recorded": "deploy"}

        return {"ok": False, "error": f"unknown record kind: {kind}"}

    def handle_feedback_round(self, payload: dict[str, Any]) -> dict[str, Any]:
        worker_id = str(payload.get("worker_id", "maa-0"))
        episode_id = str(payload.get("episode_id", ""))
        fb = dict(payload)
        with self._lock:
            buf = self._get_or_create_episode(worker_id, episode_id)
            cur_hp = int(fb.get("hp", -1)) if fb.get("hp") is not None else -1
            if cur_hp >= 0:
                if "hp_delta" not in fb and buf.last_hp >= 0:
                    fb["hp_delta"] = cur_hp - buf.last_hp
                if "round_won" not in fb and "hp_delta" in fb:
                    fb["round_won"] = int(fb["hp_delta"]) >= 0
                buf.last_hp = cur_hp
            buf.round_feedbacks.append(fb)
            eid = buf.episode_id
        return {"ok": True, "episode_id": eid, "rounds_logged": len(buf.round_feedbacks)}

    def handle_feedback_match(self, payload: dict[str, Any]) -> dict[str, Any]:
        worker_id = str(payload.get("worker_id", "maa-0"))
        episode_id = str(payload.get("episode_id", ""))
        cleared = bool(payload.get("cleared", False))
        final_round = int(payload.get("final_round", 1))

        with self._lock:
            buf = self._get_or_create_episode(worker_id, episode_id)
            if payload.get("strategy"):
                buf.strategy = str(payload["strategy"])
            self._active.pop(buf.episode_id, None)
            if self._worker_ep.get(worker_id) == buf.episode_id:
                self._worker_ep.pop(worker_id, None)

        ep_dict = buf.to_episode_dict(
            cleared=cleared,
            final_round=final_round,
            extra={k: v for k, v in payload.items() if k not in ("worker_id", "episode_id", "cleared", "final_round")},
        )
        saved = self.dataset.save_episode(ep_dict)
        return {
            "ok": True,
            "episode_id": saved["episode_id"],
            "cleared": saved["cleared"],
            "total_return": saved["total_return"],
            "prep_steps": len(saved["prep_transitions"]),
            "deploy_steps": len(saved["deploy_transitions"]),
        }

    def handle_reload(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "policy_backend" in payload:
                self.cfg.server.policy_backend = str(payload["policy_backend"])
            if "prep_checkpoint" in payload:
                self.cfg.server.prep_checkpoint = str(payload["prep_checkpoint"])
            if "deploy_checkpoint" in payload:
                self.cfg.server.deploy_checkpoint = str(payload["deploy_checkpoint"])
            if "temperature" in payload:
                self.cfg.server.temperature = float(payload["temperature"])
            if "epsilon" in payload:
                self.cfg.server.epsilon = float(payload["epsilon"])
            self.policy = build_policy(self.cfg, self.encoder)
            name = self.policy.name
        return {"ok": True, "policy_name": name, "backend": self.cfg.server.policy_backend}

    def health(self) -> dict[str, Any]:
        with self._lock:
            active_count = len(self._active)
            policy_name = self.policy.name
        stats = self.dataset.summary()
        return {
            "ok": True,
            "policy_name": policy_name,
            "backend": self.cfg.server.policy_backend,
            "operators_loaded": len(self.catalog.by_name),
            "tiles_loaded": len(self.catalog.get_all_tiles()),
            "active_episodes": active_count,
            "dataset": stats,
        }


def create_policy_server(cfg: AppConfig) -> tuple[ThreadingHTTPServer, PolicyServerState]:
    state = PolicyServerState(cfg)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep stdout clean during high-frequency local calls
            pass

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/health":
                self._send_json(HTTPStatus.OK, state.health())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                payload = self._read_json()
                path = self.path.rstrip("/")
                if path == "/episode/start":
                    resp = state.handle_episode_start(payload)
                elif path == "/act/prep":
                    resp = state.handle_act_prep(payload)
                elif path == "/act/deploy":
                    resp = state.handle_act_deploy(payload)
                elif path == "/act/round_strategy":
                    try:
                        pick = RoundStrategyPickState.from_dict(payload)
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                        return
                    resp = state.handle_act_round_strategy(pick)
                elif path == "/record/transition":
                    resp = state.handle_record_transition(payload)
                elif path == "/feedback/round":
                    resp = state.handle_feedback_round(payload)
                elif path == "/feedback/match":
                    resp = state.handle_feedback_match(payload)
                elif path == "/admin/reload":
                    resp = state.handle_reload(payload)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown endpoint {path}"})
                    return
                self._send_json(HTTPStatus.OK, resp)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

    server = ThreadingHTTPServer((cfg.server.host, cfg.server.port), Handler)
    return server, state
