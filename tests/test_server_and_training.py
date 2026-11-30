import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from weishu_train.config import AppConfig, ServerConfig
from weishu_train.scripts.mock_maa_worker import run_mock_episodes
from weishu_train.server.app import create_policy_server
from weishu_train.train.sample_builder import build_deploy_samples, build_prep_samples
from weishu_train.train.train_bc import train_bc_linear
from weishu_train.train.train_deploy import train_deploy_linear


class TestEndToEndServerAndTraining(unittest.TestCase):
    def test_record_train_reload_and_rpc_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = AppConfig(
                maa_root=Path("D:/Documents/MaaAssistantArknights"),
                data_dir=tmp_path / "data",
                checkpoint_dir=tmp_path / "checkpoints",
                server=ServerConfig(host="127.0.0.1", port=0, policy_backend="rule"),
            )
            server, state = create_policy_server(cfg)
            port = server.server_address[1]
            base_url = f"http://127.0.0.1:{port}"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            try:
                # 1. Health check
                with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(health["ok"])
                self.assertEqual(health["policy_name"], "rule_baseline")

                # 2. Shadow record mode (simulating MAA native heuristic logging)
                rec_res = run_mock_episodes(base_url, state.catalog, num_episodes=4, mode="record", seed=1)
                self.assertEqual(len(rec_res), 4)
                self.assertTrue(all(r["ok"] for r in rec_res))

                # 3. Active RPC mode with RuleBaselinePolicy
                rpc_res = run_mock_episodes(base_url, state.catalog, num_episodes=4, mode="rpc", seed=2)
                self.assertEqual(len(rpc_res), 4)

                summary = state.dataset.summary()
                self.assertEqual(summary["total_episodes"], 8)
                self.assertGreater(summary["total_prep_steps"], 40)
                self.assertGreater(summary["total_deploy_steps"], 10)

                # 4. Build samples and train linear BC + Deploy Scorer checkpoints
                prep_samples = build_prep_samples(state.dataset, state.encoder, return_weighted=True)
                deploy_samples = build_deploy_samples(state.dataset, state.encoder)
                self.assertGreater(len(prep_samples), 40)
                self.assertGreater(len(deploy_samples), 10)

                prep_ckpt = cfg.checkpoint_dir / "prep_bc.json"
                deploy_ckpt = cfg.checkpoint_dir / "deploy.json"
                bc_metrics = train_bc_linear(prep_samples, prep_ckpt, epochs=25, lr=0.08)
                dep_metrics = train_deploy_linear(deploy_samples, deploy_ckpt, epochs=25, lr=0.08)
                self.assertTrue(prep_ckpt.exists())
                self.assertTrue(deploy_ckpt.exists())
                self.assertGreater(bc_metrics["accuracy"], 0.4)
                self.assertGreaterEqual(dep_metrics["num_samples"], 10)

                # 5. Hot-reload server to use trained linear policy checkpoints
                reload_req = urllib.request.Request(
                    url=f"{base_url}/admin/reload",
                    data=json.dumps(
                        {
                            "policy_backend": "linear",
                            "prep_checkpoint": str(prep_ckpt),
                            "deploy_checkpoint": str(deploy_ckpt),
                            "temperature": 0.2,
                            "epsilon": 0.0,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(reload_req, timeout=5) as resp:
                    reloaded = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(reloaded["ok"])
                self.assertTrue(reloaded["policy_name"].startswith("linear:"))

                # 6. Run live RPC episodes powered by the trained linear checkpoints
                trained_res = run_mock_episodes(base_url, state.catalog, num_episodes=3, mode="rpc", seed=3)
                self.assertEqual(len(trained_res), 3)
                self.assertEqual(state.dataset.summary()["total_episodes"], 11)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
