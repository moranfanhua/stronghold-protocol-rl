"""Canonical battlefield map catalog and visual map recognizer for Stronghold Protocol Regulation.

References:
  - PRTS Wiki: 卫戍协议·规程/战场一览 (#01..#06, #09..#12)
  - Reference thumbnails: `weishu_train/assets/maps/map_XX.png` (160x90 RGB)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ASSETS_MAPS_DIR = Path(__file__).resolve().parent.parent / "assets" / "maps"

# 1280x720 bezel-free minimap preview box on `1/3 确认本局信息`
OPENING_MINIMAP_BOX = (922, 130, 1246, 314)
# 1280x720 enlarged map popup box after clicking the magnifying glass on `1/3`
ZOOMED_MAP_BOX = (145, 75, 1135, 635)
_MATCH_W, _MATCH_H = 80, 45


@dataclass(frozen=True)
class MapMeta:
    map_id: str      # e.g. "map_01"
    prts_id: str     # e.g. "#01"
    name: str        # short descriptive Chinese name
    biome: str       # "desert" | "city" | "snow" | "hall"
    has_device: bool = False


MAP_LIST: tuple[MapMeta, ...] = (
    MapMeta("map_01", "#01", "沙海·标准", "desert", has_device=False),
    MapMeta("map_02", "#02", "沙海·双高台", "desert", has_device=False),
    MapMeta("map_03", "#03", "沙海·五箱", "desert", has_device=False),
    MapMeta("map_04", "#04", "沙海·中线", "desert", has_device=False),
    MapMeta("map_05", "#05", "城市·加速带", "city", has_device=True),
    MapMeta("map_06", "#06", "沙海·环境调控", "desert", has_device=True),
    MapMeta("map_09", "#09", "雪地·中线", "snow", has_device=False),
    MapMeta("map_10", "#10", "大厅·留声机", "hall", has_device=True),
    MapMeta("map_11", "#11", "雪地·冰面", "snow", has_device=False),
    MapMeta("map_12", "#12", "大厅·音律通道", "hall", has_device=False),
)

MAP_BY_ID: dict[str, MapMeta] = {m.map_id: m for m in MAP_LIST}
MAP_ID_TO_IDX: dict[str, int] = {m.map_id: i for i, m in enumerate(MAP_LIST)}


def _score_pair(pa: list[tuple[int, int, int]], pb: list[tuple[int, int, int]]) -> float:
    """Combined RGB zero-mean NCC minus normalized MAD on 80x45 images.

    Ignores outer 2px border and bottom-right zoom-icon corner so both 1/3 minimaps
    and enlarged map screenshots match PRTS full-bleed references cleanly.
    Higher is better (true matches typically 0.10..0.95; non-map frames < 0.0).
    """
    ax: list[int] = []
    bx: list[int] = []
    diff = 0.0
    cnt = 0
    for idx, (ca, cb) in enumerate(zip(pa, pb)):
        y, x = divmod(idx, _MATCH_W)
        if x < 2 or x >= _MATCH_W - 2 or y < 2 or y >= _MATCH_H - 2:
            continue
        if x >= int(_MATCH_W * 0.78) and y >= int(_MATCH_H * 0.70):
            continue
        ax.extend(ca)
        bx.extend(cb)
        diff += abs(ca[0] - cb[0]) + abs(ca[1] - cb[1]) + abs(ca[2] - cb[2])
        cnt += 3
    if not ax:
        return -1.0
    n = len(ax)
    ma = sum(ax) / n
    mb = sum(bx) / n
    num = sum((a - ma) * (b - mb) for a, b in zip(ax, bx))
    da = math.sqrt(sum((a - ma) ** 2 for a in ax))
    db = math.sqrt(sum((b - mb) ** 2 for b in bx))
    ncc = num / (da * db + 1e-6)
    mad = diff / max(1, cnt)
    return ncc - mad / 120.0


def identify_map_from_image(
    image: str | Path | Any,
    mode: str = "auto",
    maps_dir: Path | None = None,
    min_score: float = 0.0,
) -> tuple[str, float]:
    """Identify canonical Regulation `map_id` from a 1/3 screenshot, zoomed map screenshot, or cropped minimap.

    Args:
        image: File path or PIL Image.
        mode: "minimap" (full 1/3 opening_info), "zoomed" (enlarged map popup), "crop" (already cropped), or "auto".
        maps_dir: Directory containing `map_XX.png` reference thumbnails.
        min_score: Minimum combined score required to accept a match (default 0.0).

    Returns:
        (best_map_id, score) where higher score = closer match (typically 0.10..0.95).
        Returns ("", -1.0) if PIL is unavailable, no reference maps exist, or score < min_score.
    """
    try:
        from PIL import Image
    except ImportError:
        return "", -1.0

    ref_dir = maps_dir or ASSETS_MAPS_DIR
    refs: list[tuple[str, list[tuple[int, int, int]]]] = []
    for meta in MAP_LIST:
        rp = ref_dir / f"{meta.map_id}.png"
        if rp.exists():
            rim = Image.open(rp).convert("RGB").resize((_MATCH_W, _MATCH_H))
            refs.append((meta.map_id, list(rim.get_flattened_data())))
    if not refs:
        return "", -1.0

    im = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) else image.convert("RGB")
    candidates: list[list[tuple[int, int, int]]] = []
    if mode == "crop":
        candidates.append(list(im.resize((_MATCH_W, _MATCH_H)).get_flattened_data()))
    elif mode == "minimap":
        candidates.append(
            list(im.resize((1280, 720)).crop(OPENING_MINIMAP_BOX).resize((_MATCH_W, _MATCH_H)).get_flattened_data())
        )
    elif mode == "zoomed":
        candidates.append(
            list(im.resize((1280, 720)).crop(ZOOMED_MAP_BOX).resize((_MATCH_W, _MATCH_H)).get_flattened_data())
        )
    else:
        im720 = im.resize((1280, 720))
        candidates.append(list(im720.crop(OPENING_MINIMAP_BOX).resize((_MATCH_W, _MATCH_H)).get_flattened_data()))
        candidates.append(list(im720.crop(ZOOMED_MAP_BOX).resize((_MATCH_W, _MATCH_H)).get_flattened_data()))
        if im.size[0] <= 500:
            candidates.append(list(im.resize((_MATCH_W, _MATCH_H)).get_flattened_data()))

    best_id = ""
    best_score = -999.0
    for cand in candidates:
        for map_id, ref_px in refs:
            sc = _score_pair(cand, ref_px)
            if sc > best_score:
                best_score = sc
                best_id = map_id
    if best_score < min_score:
        return "", round(best_score, 4)
    return best_id, round(best_score, 4)
