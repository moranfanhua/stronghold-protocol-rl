"""Multi-region keyframe extractor for Stronghold Protocol gameplay videos.

Captures three complementary views per prep round:
  1. Shop-settled frames   : every buy, upgrade, refresh, freeze, and promotion reward shelf
  2. Board/equip frames    : green drag-highlight tiles and left detail panels (captures who got equipped & facing)
  3. Pre-battle snapshot   : clean unobstructed full board right before combat starts (final_board + bench)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None  # type: ignore[assignment]


SHOP_BOX = (60, 505, 1260, 715)
BOARD_BOX = (220, 145, 1080, 505)
DETAIL_BOX = (10, 155, 360, 440)
STRATEGY_SKILL_BOX = (1192, 190, 1271, 278)
BOTTOM_RIGHT_READY_BOX = (1110, 80, 1260, 145)


def get_ffmpeg() -> str:
    if imageio_ffmpeg is not None:
        return imageio_ffmpeg.get_ffmpeg_exe()
    return "ffmpeg"


def _mean_diff(a: Image.Image, b: Image.Image) -> float:
    d = ImageChops.difference(a, b)
    px = list(d.get_flattened_data())
    return sum(r + g + b for r, g, b in px) / (len(px) * 3.0)


def _green_highlight_ratio(board_crop: Image.Image) -> float:
    """Detect deploy/equip drag frames by the vivid green tile highlight on the board."""
    px = list(board_crop.get_flattened_data())
    green = sum(1 for r, g, b in px if g > 140 and g - r > 45 and g - b > 35)
    return green / max(1, len(px))


def _strategy_skill_ready(skill_crop: Image.Image) -> bool:
    """Detect active strategy skill ready glow inside [1192, 190, 79, 88] (1139 green px vs 0)."""
    px = list(skill_crop.get_flattened_data())
    green = sum(1 for r, g, b in px if g > 140 and (g - r) > 50)
    return green >= 150


def _shop_is_open(shop_crop: Image.Image) -> bool:
    """Heuristic: expanded shop has dark card headers & bright gold/upgrade UI vs wooden bench."""
    px = list(shop_crop.get_flattened_data())
    # Expanded shop bottom strip contains high-contrast dark/bright regions (cards + buttons)
    dark = sum(1 for r, g, b in px if r < 60 and g < 60 and b < 60)
    return (dark / max(1, len(px))) > 0.16


def _save_grids(items: list[dict], grid_dir: Path, prefix: str, per_sheet: int = 10) -> list[str]:
    paths: list[str] = []
    if not items:
        return paths
    cols = 2
    tile_w, tile_h = 640, 360
    for s_idx in range(0, len(items), per_sheet):
        chunk = items[s_idx : s_idx + per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        for local_i, item in enumerate(chunk):
            im = Image.open(item["file"]).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            r, c = divmod(local_i, cols)
            canvas.paste(im, (c * tile_w, r * tile_h))
            tag = f"#{item['index']} [{item.get('kind','shop')}] {int(item['ts']//60):02d}:{int(item['ts']%60):02d}"
            draw.rectangle([c * tile_w + 4, r * tile_h + 4, c * tile_w + 220, r * tile_h + 24], fill=(0, 0, 0))
            draw.text((c * tile_w + 8, r * tile_h + 7), tag, fill=(255, 255, 0))
        sheet_no = s_idx // per_sheet + 1
        out_p = grid_dir / f"{prefix}_grid_{sheet_no:02d}.jpg"
        canvas.save(out_p, quality=88)
        paths.append(str(out_p))
    return paths


def extract_settled_window(
    video_path: Path,
    out_dir: Path,
    label: str,
    start_sec: float,
    end_sec: float,
    fps: float = 2.0,
    settle_thresh: float = 3.2,
    change_thresh: float = 7.5,
    capture_board_drags: bool = True,
) -> dict:
    """Extract shop-settled frames, board/equip drag frames, and the pre-battle clean board frame."""
    ff = get_ffmpeg()
    raw_dir = out_dir / "_raw" / label
    kept_dir = out_dir / "frames" / label
    drag_dir = out_dir / "drags" / label
    prebattle_dir = out_dir / "prebattle"
    grid_dir = out_dir / "grids"
    for d in (raw_dir, kept_dir, drag_dir, prebattle_dir, grid_dir):
        d.mkdir(parents=True, exist_ok=True)
    for d in (raw_dir, kept_dir, drag_dir):
        for old in d.glob("*.jpg"):
            old.unlink()

    duration = max(1.0, end_sec - start_sec)
    cmd = [
        ff,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        str(start_sec),
        "-t",
        str(duration),
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps},scale=1280:720",
        "-q:v",
        "2",
        str(raw_dir / "f_%04d.jpg"),
    ]
    subprocess.run(cmd, check=True)

    raw_frames = sorted(raw_dir.glob("*.jpg"))
    if not raw_frames:
        return {"shop_frames": 0, "drag_frames": 0, "prebattle": ""}

    shop_crops = []
    board_crops = []
    detail_crops = []
    skill_crops = []
    for fp in raw_frames:
        im = Image.open(fp).convert("RGB")
        shop_crops.append(im.crop(SHOP_BOX).resize((280, 50)))
        board_crops.append(im.crop(BOARD_BOX).resize((215, 90)))
        detail_crops.append(im.crop(DETAIL_BOX).resize((90, 72)))
        skill_crops.append(im.crop(STRATEGY_SKILL_BOX))

    kept_shop: list[dict] = []
    kept_drags: list[dict] = []
    last_shop_crop: Image.Image | None = None
    last_drag_crop: Image.Image | None = None
    last_detail_crop: Image.Image | None = None
    last_skill_ready: bool | None = None
    last_closed_board_idx: int | None = None
    skill_events = 0

    for i in range(len(raw_frames)):
        ts = start_sec + i / fps
        shop_open = _shop_is_open(shop_crops[i])
        skill_ready = _strategy_skill_ready(skill_crops[i])
        skill_flipped = last_skill_ready is not None and skill_ready != last_skill_ready
        last_skill_ready = skill_ready

        # Track the latest clean unobstructed board frame (shop closed & stable) before combat
        if not shop_open and i + 1 < len(raw_frames):
            if _mean_diff(board_crops[i], board_crops[i + 1]) < 2.2 and _green_highlight_ratio(board_crops[i]) < 0.015:
                last_closed_board_idx = i

        # 1. Shop-settled frames OR active strategy skill ready/used state flip
        shop_settled = i + 1 >= len(raw_frames) or _mean_diff(shop_crops[i], shop_crops[i + 1]) <= settle_thresh
        if skill_flipped or (
            shop_settled and (last_shop_crop is None or _mean_diff(shop_crops[i], last_shop_crop) >= change_thresh)
        ):
            kind = "skill" if skill_flipped else "shop"
            if skill_flipped:
                skill_events += 1
            dst = kept_dir / f"{label}_{len(kept_shop)+1:02d}_t{int(ts)}.jpg"
            shutil.copy2(raw_frames[i], dst)
            kept_shop.append(
                {
                    "index": len(kept_shop) + 1,
                    "ts": round(ts, 1),
                    "file": str(dst),
                    "kind": kind,
                    "skill_ready": skill_ready,
                }
            )
            last_shop_crop = shop_crops[i]

        # 2. Board/equip drag frames (green tile highlight) OR operator/equip detail popup
        if capture_board_drags:
            green_ratio = _green_highlight_ratio(board_crops[i])
            if green_ratio >= 0.025:
                if last_drag_crop is None or _mean_diff(board_crops[i], last_drag_crop) >= 8.0 or (
                    last_detail_crop is not None and _mean_diff(detail_crops[i], last_detail_crop) >= 12.0
                ):
                    dst = drag_dir / f"{label}_drag_{len(kept_drags)+1:02d}_t{int(ts)}.jpg"
                    shutil.copy2(raw_frames[i], dst)
                    kept_drags.append(
                        {
                            "index": len(kept_drags) + 1,
                            "ts": round(ts, 1),
                            "file": str(dst),
                            "kind": "drag",
                            "green": round(green_ratio, 3),
                        }
                    )
                    last_drag_crop = board_crops[i]
                    last_detail_crop = detail_crops[i]

    prebattle_file = ""
    if last_closed_board_idx is not None:
        pb_ts = start_sec + last_closed_board_idx / fps
        pb_dst = prebattle_dir / f"{label}_board_t{int(pb_ts)}.jpg"
        shutil.copy2(raw_frames[last_closed_board_idx], pb_dst)
        prebattle_file = str(pb_dst)

    _save_grids(kept_shop, grid_dir, label)
    if kept_drags:
        _save_grids(kept_drags, grid_dir, f"{label}_drags")

    shutil.rmtree(raw_dir, ignore_errors=True)
    return {
        "shop_frames": len(kept_shop),
        "drag_frames": len(kept_drags),
        "skill_flips": skill_events,
        "prebattle": prebattle_file,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract shop, board/equip drag, and pre-battle frames from video")
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--windows",
        required=True,
        help="JSON list of [label, start_sec, end_sec] windows (or path to a JSON file)",
    )
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--no-drags", action="store_true")
    args = parser.parse_args()

    vid = Path(args.video)
    out = Path(args.out)
    w_path = Path(args.windows)
    windows = json.loads(w_path.read_text(encoding="utf-8")) if w_path.exists() else json.loads(args.windows)
    summary = {}
    for label, start_s, end_s in windows:
        summary[label] = extract_settled_window(
            vid,
            out,
            str(label),
            float(start_s),
            float(end_s),
            fps=args.fps,
            capture_board_drags=not args.no_drags,
        )
    (out / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
