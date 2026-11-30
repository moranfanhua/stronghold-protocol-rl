"""Fully automatic two-pass keyframe extractor for Stronghold Protocol gameplay videos.

Pass 1 (0.2 fps coarse scan):
  - Automatically finds '1/3 确认本局信息' (saves opening_info.jpg + detects greyed-out/banned pact slot positions)
  - Automatically detects every '休息一下' RoundPrepare window [start_sec, end_sec] (skips all combat)

Pass 2 (2.0 fps per detected prep window):
  - Extracts settled shop states (buys, refreshes, upgrades, freezes, promotion rewards)
  - Extracts board/equip drag highlights (equip targets & operator facing)
  - Extracts the clean unobstructed pre-battle board snapshot (final_board + bench)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops

from weishu_train.scripts.extract_video_keyframes import extract_settled_window, get_ffmpeg

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
REST_BANNER_BOX = (580, 8, 705, 50)
CONFIRM_INFO_BOX = (395, 10, 610, 65)
STRATEGY_BANNER_BOX = (515, 10, 745, 65)
SQUAD_BANNER_BOX = (515, 10, 745, 65)

# Fixed 1280x720 pact icon grid on '1/3 确认本局信息'
CORE_PACT_SLOTS = [(i, 47 + i * 82, 204, 72, 72) for i in range(10)]
SUB_PACT_SLOTS = (
    [(i, 47 + i * 82, 419, 72, 72) for i in range(10)]
    + [(10 + i, 47 + i * 82, 559, 72, 72) for i in range(6)]
)


def _gray_diff(a: Image.Image, b: Image.Image) -> float:
    d = ImageChops.difference(a, b)
    px = list(d.get_flattened_data())
    return sum(px) / max(1, len(px))


def detect_banned_pact_slots(opening_img: Image.Image) -> dict[str, list[dict[str, Any]]]:
    """Detect which pact icon slots on '1/3 确认本局信息' are greyed out (banned/incomplete) vs glowing green."""
    rgb = opening_img.convert("RGB")

    def inspect_slots(slots: list[tuple[int, int, int, int, int]]) -> list[dict[str, Any]]:
        banned: list[dict[str, Any]] = []
        for slot, x, y, w, h in slots:
            # Sample inner glow ring of the circular pact badge
            crop = rgb.crop((x + 8, y + 8, x + w - 8, y + h - 8))
            px = list(crop.get_flattened_data())
            green_glow = sum(1 for r, g, b in px if g > 140 and (g - r) > 55)
            ratio = green_glow / max(1, len(px))
            if ratio < 0.08:
                banned.append({"slot": slot, "pos": [x, y, w, h], "green_ratio": round(ratio, 4)})
        return banned

    return {
        "core_banned_slots": inspect_slots(CORE_PACT_SLOTS),
        "sub_banned_slots": inspect_slots(SUB_PACT_SLOTS),
    }


def detect_video_windows(
    video_path: Path,
    out_dir: Path,
    scan_fps: float = 0.2,
    rest_thresh: float = 28.0,
    confirm_thresh: float = 28.0,
) -> dict[str, Any]:
    """Pass 1: scan full video at 0.2 fps to auto-locate opening_info and all RoundPrepare windows."""
    rest_tmpl_path = ASSETS_DIR / "rest_banner_720p.png"
    confirm_tmpl_path = ASSETS_DIR / "confirm_info_720p.png"
    strat_tmpl_path = ASSETS_DIR / "strategy_select_720p.png"
    squad_tmpl_path = ASSETS_DIR / "squad_select_720p.png"
    if not rest_tmpl_path.exists():
        raise FileNotFoundError(f"Missing reference template: {rest_tmpl_path}")

    rest_tmpl = Image.open(rest_tmpl_path).convert("L")
    confirm_tmpl = Image.open(confirm_tmpl_path).convert("L") if confirm_tmpl_path.exists() else None
    strat_tmpl = Image.open(strat_tmpl_path).convert("L") if strat_tmpl_path.exists() else None
    squad_tmpl = Image.open(squad_tmpl_path).convert("L") if squad_tmpl_path.exists() else None

    scan_dir = out_dir / "_scan"
    scan_dir.mkdir(parents=True, exist_ok=True)
    for old in scan_dir.glob("*.jpg"):
        old.unlink()

    ff = get_ffmpeg()
    subprocess.run(
        [
            ff,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"fps={scan_fps},scale=1280:720",
            "-q:v",
            "4",
            str(scan_dir / "s_%04d.jpg"),
        ],
        check=True,
    )

    frames = sorted(scan_dir.glob("*.jpg"))
    step_sec = 1.0 / scan_fps
    prep_hits: list[float] = []
    best_confirm: tuple[float, Path] | None = None
    strat_hits: list[Path] = []
    squad_hits: list[Path] = []

    for idx, fp in enumerate(frames):
        ts = idx * step_sec
        im = Image.open(fp)
        gray = im.convert("L")

        # Check opening 1/3, 2/3, 3/3 screens in the first 4 minutes
        if ts <= 240.0:
            if confirm_tmpl is not None:
                cdiff = _gray_diff(gray.crop(CONFIRM_INFO_BOX), confirm_tmpl)
                if cdiff < confirm_thresh and (best_confirm is None or cdiff < best_confirm[0]):
                    best_confirm = (cdiff, fp)
            if strat_tmpl is not None:
                sdiff = _gray_diff(gray.crop(STRATEGY_BANNER_BOX), strat_tmpl)
                if sdiff < 36.0:
                    strat_hits.append(fp)
            if squad_tmpl is not None:
                qdiff = _gray_diff(gray.crop(SQUAD_BANNER_BOX), squad_tmpl)
                if qdiff < 36.0:
                    squad_hits.append(fp)

        # Check '休息一下' RoundPrepare banner
        rdiff = _gray_diff(gray.crop(REST_BANNER_BOX), rest_tmpl)
        if rdiff < rest_thresh:
            prep_hits.append(ts)

    opening_info_file = ""
    ban_slots: dict[str, Any] = {}
    if best_confirm is not None:
        dst = out_dir / "opening_info.jpg"
        shutil.copy2(best_confirm[1], dst)
        opening_info_file = str(dst)
        ban_slots = detect_banned_pact_slots(Image.open(dst))

    def _save_sheet(hit_paths: list[Path], out_name: str, max_tiles: int = 4) -> str:
        if not hit_paths:
            return ""
        if len(hit_paths) == 1:
            dst = out_dir / out_name
            shutil.copy2(hit_paths[0], dst)
            return str(dst)
        if len(hit_paths) <= max_tiles:
            picked = hit_paths
        else:
            step = (len(hit_paths) - 1) / (max_tiles - 1)
            idxs = sorted({int(round(i * step)) for i in range(max_tiles)})
            picked = [hit_paths[i] for i in idxs]
        cols = 2
        rows = (len(picked) + 1) // 2
        sheet = Image.new("RGB", (cols * 640, rows * 360))
        for i, p in enumerate(picked):
            im = Image.open(p).convert("RGB").resize((640, 360))
            sheet.paste(im, ((i % cols) * 640, (i // cols) * 360))
        dst = out_dir / out_name
        sheet.save(dst, quality=88)
        return str(dst)

    strategy_select_file = _save_sheet(strat_hits, "strategy_select.jpg", max_tiles=4)
    squad_select_file = _save_sheet(squad_hits, "squad_select.jpg", max_tiles=2)

    ending_file = ""
    if frames:
        # Build a 3x2 contact sheet of the last ~45s (last 9 scan frames sampled) so settlement screen isn't missed by loading screen
        tail = frames[-10:] if len(frames) >= 10 else frames
        step_pick = max(1, len(tail) // 6)
        picked_end = tail[::step_pick][:6]
        cols, rows = 3, (len(picked_end) + 2) // 3
        esheet = Image.new("RGB", (cols * 640, rows * 360))
        for i, fp in enumerate(picked_end):
            im = Image.open(fp).convert("RGB").resize((640, 360))
            esheet.paste(im, ((i % cols) * 640, (i // cols) * 360))
        dst = out_dir / "ending_settlement.jpg"
        esheet.save(dst, quality=85)
        ending_file = str(dst)

    # Merge nearby prep hits (gap <= 20s) into continuous [start_sec, end_sec] windows
    windows: list[list[Any]] = []
    if prep_hits:
        cur_start = prep_hits[0]
        cur_end = prep_hits[0]
        for ts in prep_hits[1:]:
            if ts - cur_end <= 20.0:
                cur_end = ts
            else:
                if cur_end - cur_start >= step_sec:
                    windows.append([f"r{len(windows)+1:02d}", max(0.0, cur_start - 6.0), cur_end + 8.0])
                cur_start = ts
                cur_end = ts
        if cur_end - cur_start >= step_sec:
            windows.append([f"r{len(windows)+1:02d}", max(0.0, cur_start - 6.0), cur_end + 8.0])

    shutil.rmtree(scan_dir, ignore_errors=True)
    map_id = ""
    map_score = -1.0
    if opening_info_file:
        try:
            from weishu_train.data.map_catalog import identify_map_from_image

            map_id, map_score = identify_map_from_image(out_dir / opening_info_file, mode="minimap")
        except Exception:
            map_id = ""
    return {
        "video": str(video_path),
        "opening_info": opening_info_file,
        "map_id": map_id,
        "map_score": map_score,
        "strategy_select": strategy_select_file,
        "squad_select": squad_select_file,
        "ending_settlement": ending_file,
        "ban_slots_detected": ban_slots,
        "windows": windows,
    }


def auto_extract_video(
    video_path: Path,
    out_dir: Path,
    prep_fps: float = 2.0,
    capture_drags: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pass1 = detect_video_windows(video_path, out_dir)
    rounds_summary: dict[str, Any] = {}
    for label, start_s, end_s in pass1["windows"]:
        rounds_summary[label] = extract_settled_window(
            video_path=video_path,
            out_dir=out_dir,
            label=str(label),
            start_sec=float(start_s),
            end_sec=float(end_s),
            fps=prep_fps,
            capture_board_drags=capture_drags,
        )
    manifest = {
        "video": str(video_path),
        "video_name": video_path.name,
        "opening_info": pass1["opening_info"],
        "map_id": pass1.get("map_id", ""),
        "map_score": pass1.get("map_score", -1.0),
        "strategy_select": pass1["strategy_select"],
        "squad_select": pass1["squad_select"],
        "ending_settlement": pass1["ending_settlement"],
        "ban_slots_detected": pass1["ban_slots_detected"],
        "num_rounds": len(pass1["windows"]),
        "windows": pass1["windows"],
        "rounds": rounds_summary,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Automatically detect prep rounds and extract keyframes from a video")
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--no-drags", action="store_true")
    args = parser.parse_args()

    manifest = auto_extract_video(
        Path(args.video),
        Path(args.out),
        prep_fps=args.fps,
        capture_drags=not args.no_drags,
    )
    print(
        json.dumps(
            {
                "video_name": manifest["video_name"],
                "opening_info": manifest["opening_info"],
                "core_banned_count": len(manifest["ban_slots_detected"].get("core_banned_slots", [])),
                "sub_banned_count": len(manifest["ban_slots_detected"].get("sub_banned_slots", [])),
                "num_rounds": manifest["num_rounds"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
