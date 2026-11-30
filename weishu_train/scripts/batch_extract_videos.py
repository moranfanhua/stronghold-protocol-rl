"""Batch folder extractor for a growing Stronghold Protocol video download directory.

Safely skips:
  - Videos already extracted (manifest.json exists)
  - Explicitly skipped index prefixes (e.g. 001,002 already annotated)
  - Files currently still being downloaded/written (mtime < min_age_sec or non-mp4 temp files)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
from pathlib import Path

from weishu_train.scripts.auto_extract_video import auto_extract_video


def safe_folder_id(video_name: str) -> str:
    m = re.match(r"^(\d+)", video_name)
    prefix = f"p{int(m.group(1)):03d}" if m else "vid"
    stem = Path(video_name).stem
    clean = re.sub(r'[\\/:*?"<>|\s]+', "_", stem)[:48]
    return f"{prefix}_{clean}"


def _extract_one(vid: Path, target_dir: Path, fps: float) -> dict:
    print(f"[extracting] {vid.name} -> {target_dir.name}", flush=True)
    manifest = auto_extract_video(vid, target_dir, prep_fps=fps)
    return {
        "video": vid.name,
        "out_dir": str(target_dir),
        "num_rounds": manifest["num_rounds"],
        "opening_info": bool(manifest.get("opening_info")),
        "strategy_select": bool(manifest.get("strategy_select")),
        "squad_select": bool(manifest.get("squad_select")),
        "ending_settlement": bool(manifest.get("ending_settlement")),
    }


def batch_extract(
    video_dir: Path,
    out_root: Path,
    limit: int = 0,
    min_age_sec: float = 20.0,
    fps: float = 2.0,
    workers: int = 4,
    skip_prefixes: set[str] | None = None,
) -> list[dict]:
    out_root.mkdir(parents=True, exist_ok=True)
    now = time.time()
    mp4s = sorted(video_dir.glob("*.mp4"))
    skip_set = {s.strip() for s in (skip_prefixes or set()) if s.strip()}
    jobs: list[tuple[Path, Path]] = []

    for vid in mp4s:
        if limit > 0 and len(jobs) >= limit:
            break
        m = re.match(r"^(\d+)", vid.name)
        if m and (m.group(1) in skip_set or str(int(m.group(1))) in skip_set):
            continue
        age = now - vid.stat().st_mtime
        if age < min_age_sec:
            print(f"[skip-downloading] {vid.name} (modified {age:.0f}s ago)", flush=True)
            continue
        target_dir = out_root / safe_folder_id(vid.name)
        if (target_dir / "manifest.json").exists():
            continue
        jobs.append((vid, target_dir))

    done: list[dict] = []
    if not jobs:
        return done
    max_workers = max(1, min(workers, len(jobs)))
    if max_workers == 1:
        for vid, target_dir in jobs:
            done.append(_extract_one(vid, target_dir, fps))
        return done

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_extract_one, vid, target_dir, fps) for vid, target_dir in jobs]
        for fut in concurrent.futures.as_completed(futs):
            done.append(fut.result())
    done.sort(key=lambda d: d["video"])
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch auto-extract keyframes from downloaded video folder")
    parser.add_argument(
        "--video-dir",
        default=r"E:\wst-video\【明日方舟】卫戍协议规程终极模拟野排联机通关合集",
    )
    parser.add_argument("--out-root", default=r"D:\Documents\weishu-train\work\batch")
    parser.add_argument("--limit", type=int, default=0, help="Max new videos to extract in this run (0 = all)")
    parser.add_argument("--min-age", type=float, default=20.0, help="Skip files modified within N seconds")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-prefixes", default="001,002", help="Comma-separated numeric prefixes to skip")
    args = parser.parse_args()

    skip_set = {s.strip() for s in args.skip_prefixes.split(",") if s.strip()}
    results = batch_extract(
        video_dir=Path(args.video_dir),
        out_root=Path(args.out_root),
        limit=args.limit,
        min_age_sec=args.min_age,
        fps=args.fps,
        workers=args.workers,
        skip_prefixes=skip_set,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
