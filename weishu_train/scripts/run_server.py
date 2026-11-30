"""Launch the localhost HTTP Policy Server that MAA StrongholdProtocolTaskPlugin connects to."""

from __future__ import annotations

import argparse
import json

from weishu_train.config import AppConfig
from weishu_train.server.app import create_policy_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stronghold Protocol Policy Server for MAA")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--backend", choices=["rule", "linear", "torch"], default=None)
    parser.add_argument("--prep-ckpt", type=str, default=None)
    parser.add_argument("--deploy-ckpt", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--epsilon", type=float, default=None)
    args = parser.parse_args()

    cfg = AppConfig.load(args.config)
    if args.host is not None:
        cfg.server.host = args.host
    if args.port is not None:
        cfg.server.port = args.port
    if args.backend is not None:
        cfg.server.policy_backend = args.backend
    if args.prep_ckpt is not None:
        cfg.server.prep_checkpoint = args.prep_ckpt
    if args.deploy_ckpt is not None:
        cfg.server.deploy_checkpoint = args.deploy_ckpt
    if args.temperature is not None:
        cfg.server.temperature = args.temperature
    if args.epsilon is not None:
        cfg.server.epsilon = args.epsilon

    server, state = create_policy_server(cfg)
    info = state.health()
    print(
        f"[weishu-server] listening on http://{cfg.server.host}:{cfg.server.port} "
        f"| policy={info['policy_name']} | operators={info['operators_loaded']} | tiles={info['tiles_loaded']}"
    )
    print(json.dumps(info["dataset"], ensure_ascii=False, indent=2))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[weishu-server] shutting down...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
