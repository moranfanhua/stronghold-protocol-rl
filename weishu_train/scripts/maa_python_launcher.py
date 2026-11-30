"""Optional Python launcher that drives compiled MaaCore.dll directly via MAA's Python binding.

Requires a compiled MaaCore.dll (e.g. from D:/Documents/MaaAssistantArknights/build/bin/Release)
and the environment variables MAA_STRONGHOLD_POLICY_URL / MAA_STRONGHOLD_POLICY_MODE set.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch MAA StrongholdProtocol task via MaaCore Python binding")
    parser.add_argument("--maa-root", type=str, default="D:/Documents/MaaAssistantArknights")
    parser.add_argument("--dll-dir", type=str, required=True, help="Directory containing MaaCore.dll and resource/")
    parser.add_argument("--adb", type=str, required=True, help="Path to adb.exe")
    parser.add_argument("--address", type=str, required=True, help="Emulator ADB address, e.g. 127.0.0.1:16384")
    parser.add_argument("--policy-url", type=str, default="http://127.0.0.1:8765")
    parser.add_argument("--policy-mode", choices=["record", "rpc", "native"], default="record")
    parser.add_argument("--worker-id", type=str, default="maa-0")
    parser.add_argument("--runs", type=int, default=60)
    parser.add_argument("--attempts", type=int, default=0)
    parser.add_argument("--target", type=int, choices=[3, 6], default=3)
    args = parser.parse_args()

    os.environ["MAA_STRONGHOLD_POLICY_URL"] = args.policy_url
    os.environ["MAA_STRONGHOLD_POLICY_MODE"] = args.policy_mode
    os.environ["MAA_STRONGHOLD_WORKER_ID"] = args.worker_id

    py_dir = Path(args.maa_root) / "src" / "Python"
    sys.path.insert(0, str(py_dir))
    from asst.asst import Asst  # type: ignore[import-not-found]

    @Asst.CallBackType
    def callback(msg: int, details: bytes, _arg: int) -> None:
        text = details.decode("utf-8", errors="replace")
        if "Stronghold" in text:
            print(f"[MAA:{args.worker_id}] msg={msg} {text}")

    if not Asst.load(path=args.dll_dir):
        raise RuntimeError(f"Failed to load MaaCore from {args.dll_dir}")

    asst = Asst(callback=callback)
    if not asst.connect(args.adb, args.address):
        raise RuntimeError(f"Failed to connect emulator at {args.address}")

    task_params = {
        "mode": "badge",
        "theme": "Regulation",
        "target": args.target,
        "runs": args.runs,
        "attempts": args.attempts,
    }
    print(f"[launcher] starting StrongholdProtocol ({args.policy_mode} -> {args.policy_url}): {json.dumps(task_params)}")
    asst.append_task("StrongholdProtocol", task_params)
    asst.start()
    try:
        while asst.running():
            time.sleep(1.0)
    except KeyboardInterrupt:
        asst.stop()


if __name__ == "__main__":
    main()
