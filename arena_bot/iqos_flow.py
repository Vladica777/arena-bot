"""Screenshot recognizer for the IQOS "Flow" Snake board (read-only CV).

Input is an RGB screenshot crop that contains the Flow playfield (the gray board
inside its thin rounded yellow/cyan border).  Nothing else is used: no DOM, no
network, no game internals, no input is ever sent.

What the real board looks like (measured from recorded frames, see
):

* flat gray background ``(114, 113, 112)``;
* the snake head is a *solid* cyan rounded triangle whose vertex points in the
  travel direction;
* body segments and food are the *same* outlined cyan triangle ring; body rings
  are rotated exactly like the head (the whole snake turns at once), food is
  always upright;
* other coloured sprites (e.g. an orange asterisk seen in one round) are
  unknown and always become obstacles;
* the game is grid based (21 x 14 cells, pitch ~21.5 logical px) but rendered
  with smooth tweening, so sprites are often between cells and touch each other.

Recognition is shape based rather than per-cell colour voting:

1. locate the inner playfield rectangle from the background colour (a cut-off
   border side is inferred from the calibrated aspect ratio);
2. rings are found from their *holes* (background regions enclosed by cyan),
   which stay separate even when sprites touch;
3. the head is the only cyan blob that survives an erosion wider than the ring
   band (solid core);
4. sprite orientation comes from the 3-fold third-order moment (a rounded
   triangle is only defined modulo 120 deg, which still separates the four
   cardinal directions: right 0, down 30, left 60, up 90);
5. rings rotated like the head are body candidates; the body is chained from
   the head by nearest distance in continuous coordinates (consecutive segments
   are <= 1 cell apart, others >= 1) and snapped cell by cell to a 4-connected
   path; near-ties fall back to a unique Hamiltonian path over snapped cells.
   Leftover rings must be upright and cell-centred: they are food.

Fail-closed policy: missing/duplicate head, ambiguous or broken chain, orphan
body-like rings, off-grid food, cyan pixels no sprite explains (e.g. a new
segment hidden under the head), large unknown overlays (countdown, menus) or a
board that cannot be located all return ``Observation(state=None, reason=...)``.
Unknown sprites are never reported as free cells.

CLI (offline): ``python -m arena_bot.iqos_flow recognize|calibrate FILES...``.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .model import Cell, Direction, GameState
from .vision import (
    LABEL_BACKGROUND, LABEL_BODY, LABEL_FOOD, LABEL_HEAD, LABEL_WALL, Observation,
    _hamiltonian_paths, _neighbors,
)

# --------------------------------------------------------------------------- calibrated defaults
# Measured (912x608 crops of the logical
# board ROI (124, 359, 456, 304) captured at 2x) and live-flow-16..31.png.
# Lengths below are expressed relative to the grid pitch so they are scale free.
CALIBRATED_COLS = 21
CALIBRATED_ROWS = 14
CALIBRATED_BACKGROUND = (114, 113, 112)
CALIBRATED_INNER_ASPECT = 904.0 / 600.0      # inner playfield width / height
# Cell centre = inner_x0 + inner_w * (origin + (col + 0.5) * pitch); same for y.
CALIBRATED_ORIGIN_FRAC = (0.0, 0.0)
CALIBRATED_PITCH_FRAC = (1.0 / CALIBRATED_COLS, 1.0 / CALIBRATED_ROWS)
LOGICAL_BOARD_ROI = (124, 359, 456, 304)      # x, y, w, h in logical screen px (live-current.png)

_CARDINAL_MOD120 = {Direction.RIGHT: 0.0, Direction.DOWN: 30.0, Direction.LEFT: 60.0, Direction.UP: 90.0}
_DIR_BY_DELTA = {d.delta: d for d in Direction}


@dataclass
class IQOSFlowConfig:
    """Recognizer settings; defaults are the calibrated values.

    ``cols``/``rows`` default to the grid inferred from recorded frames.
    ``roi`` optionally pins the *inner* playfield rectangle ``(x0, y0, x1, y1)``
    (exclusive end, input-image pixels); by default it is detected per frame.
    Length knobs ending in ``_frac`` are fractions of the cell pitch, area knobs
    ending in ``_area`` are fractions of ``pitch**2``.
    """

    cols: int | None = None
    rows: int | None = None
    roi: tuple[int, int, int, int] | None = None
    background: tuple[int, int, int] = CALIBRATED_BACKGROUND
    bg_tolerance: int = 12
    inner_aspect: float = CALIBRATED_INNER_ASPECT
    origin_frac: tuple[float, float] = CALIBRATED_ORIGIN_FRAC
    pitch_frac: tuple[float, float] | None = None
    wrap: bool = False                      # a wall death was observed: no wrap-around
    corner_radius_frac: float = 0.42        # rounded border corner, ignored
    head_core_frac: float = 0.25            # erosion radius: > ring band (~0.12), < head inradius (~0.33)
    min_head_core_area: float = 0.03
    max_head_core_area: float = 0.2         # measured 0.096-0.117; bigger = unknown cyan blob
    hole_area: tuple[float, float] = (0.10, 0.45)    # ring hole ~0.24 * pitch^2
    ring_link: tuple[float, float] = (0.45, 1.25)    # centre distance of consecutive segments
    link_margin: float = 0.15               # nearest link must beat the runner-up by this (cells)
    body_angle_tol: float = 15.0            # body rings are rotated like the head (deg, mod 120)
    direction_angle_tol: float = 15.0
    cell_fallback_offset: float = 0.3       # coiled fallback needs sprites this close to centres
    search_budget: int = 20_000
    food_angle_tol: float = 12.0            # leftover ring must be upright within this
    static_head_offset: float = 0.3         # head this far mid-tween => cell-centred rings are static
    static_ring_offset: float = 0.05
    min_ring_strength: float = 0.05         # rings measure ~0.07-0.12, heads ~0.15-0.19
    min_head_strength: float = 0.12
    head_sprite_area: float = 0.73          # visible cyan area of a lone head / ring, pitch^2
    ring_sprite_area: float = 0.47
    max_cyan_excess: float = 0.2
    food_off_grid: float = 0.3              # food must sit within this of a cell centre
    snap_tolerance: float = 0.8             # max distance segment -> snapped cell
    max_food: int = 1
    classify_items: bool = True             # v3: recognise items; stray rings/cyan become obstacles
    unknown_min_area: float = 0.06          # coloured non-cyan blob size that counts
    overlay_area: float = 2.5               # unknown blob bigger than this = overlay -> fail
    # v8: level 2+ boards carry barriers: dark grey bars of 3-4 cells (2.8-3.7 cell areas, over overlay_area).
    # Live v6: 17 of 18 rounds that finished level 1 then lost level 2 because every frame was an "overlay".
    barrier_walls: bool = True              # a grey cell-aligned blob is a wall run, not an overlay
    barrier_max_cells: int = 24             # bigger grey blobs stay overlays (dark dialog, fade)
    barrier_cell_fill: float = 0.4          # a barrier cell is at least this full
    barrier_outside: float = 0.2            # blob share allowed outside its barrier cells (v7 night: 12.4 % once)
    max_work_pitch: float | None = None     # e.g. 32: block-average bigger captures (faster, coarser angles)
    max_head_step: int | None = 3           # cells per frame before a jump needs confirmation
    # v5 body continuity: when the body chain breaks (length_drop, snake_snap, snake_ambiguous, cyan excess),
    # rebuild the body from the previous frame and the head's motion, if the rings cover the rebuilt body.
    continuity: bool = True
    continuity_cover: float = 0.8           # share of rebuilt body cells (tail tip excluded) with a ring on them
    continuity_ring_tol: float = 0.62       # ring centre within this of a cell centre (cells, per axis)
    continuity_max_excess: float = 1.2      # cyan excess (pitch^2) still worth a continuity attempt
    continuity_union: bool = True           # v6: cells of the previous body the rebuilt one left stay occupied
    continuity_wrap: bool = True            # v7: the head may cross an edge (helmet); live v5 lost 2 bodies there
    coil_food: bool = True                  # v9: a rebuilt frame never takes a coiled body ring for new food
    stale_after: float | None = 2.0

    def __post_init__(self) -> None:
        for name in ("cols", "rows"):
            v = getattr(self, name)
            if v is not None and int(v) < 2:
                raise ValueError(f"{name} must be >= 2")
        if self.cols is None:
            self.cols = CALIBRATED_COLS
        if self.rows is None:
            self.rows = CALIBRATED_ROWS
        self.cols, self.rows = int(self.cols), int(self.rows)
        if self.pitch_frac is None:
            self.pitch_frac = (1.0 / self.cols, 1.0 / self.rows)
        if self.roi is not None:
            x0, y0, x1, y1 = (int(v) for v in self.roi)
            if x1 - x0 < self.cols * 4 or y1 - y0 < self.rows * 4:
                raise ValueError("roi too small for the grid")
            self.roi = (x0, y0, x1, y1)
        if not 0 <= self.bg_tolerance < 128:
            raise ValueError("bg_tolerance must be in [0, 128)")
        if self.max_food < 0:
            raise ValueError("max_food must be >= 0")
        if self.max_head_step is not None and self.max_head_step < 1:
            raise ValueError("max_head_step must be >= 1 or None")
        if self.stale_after is not None and self.stale_after <= 0:
            raise ValueError("stale_after must be > 0 or None")

    @classmethod
    def from_calibration(cls, path: str | Path | Mapping[str, Any], **overrides: Any) -> IQOSFlowConfig:
        """Build a config from ``iqos-flow-calibration.json`` (or its dict)."""
        data = dict(path) if isinstance(path, Mapping) else json.loads(Path(path).read_text())
        grid = data.get("grid", data)
        kw: dict[str, Any] = {
            "cols": grid.get("cols"), "rows": grid.get("rows"),
        }
        if "origin_frac" in grid:
            kw["origin_frac"] = tuple(grid["origin_frac"])
        if "pitch_frac" in grid:
            kw["pitch_frac"] = tuple(grid["pitch_frac"])
        if "inner_aspect" in grid:
            kw["inner_aspect"] = float(grid["inner_aspect"])
        if "wrap" in grid:
            kw["wrap"] = bool(grid["wrap"])
        if "background" in data:
            kw["background"] = tuple(data["background"])
        kw.update(overrides)
        return cls(**kw)


# --------------------------------------------------------------------------- detection records

@dataclass(frozen=True)
class Sprite:
    """One recognised sprite. ``x, y`` are image pixels, ``u, v`` grid units
    (cell centres are at integers), ``angle`` the triangle vertex angle in
    degrees modulo 120 (math convention, y up) or ``None``."""

    kind: str          # "head" | "ring" | "unknown"
    x: float
    y: float
    u: float
    v: float
    area: int
    angle: float | None = None
    strength: float = 0.0


@dataclass(frozen=True)
class FlowDetection:
    """Everything the recognizer saw in one frame (useful for debugging/UI)."""

    roi: tuple[int, int, int, int]
    pitch: tuple[float, float]
    head: Sprite | None
    rings: tuple[Sprite, ...]
    unknown: tuple[Sprite, ...]
    snake_sprites: tuple[Sprite, ...] = ()
    food_sprites: tuple[Sprite, ...] = ()
    snake: tuple[Cell, ...] = ()
    food: tuple[Cell, ...] = ()
    obstacles: tuple[Cell, ...] = ()
    direction: Direction | None = None
    head_direction: Direction | None = None
    progress: float = 0.0      # head offset from its cell centre along the direction, in cells
    unknown_boxes: tuple[tuple[int, int, int, int], ...] = ()   # image px, exclusive ends
    barriers: tuple[Cell, ...] = ()        # v8: cells of recognised barrier bars (level 2+)
    cyan_excess: float = 0.0   # cyan area not explained by head + rings, in pitch^2
    items: tuple = ()          # ((cell, kind), ...) recognised bonus items / barriers (see flow_items)


class FlowError(Exception):
    def __init__(self, reason: str, detection: FlowDetection | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.detection = detection


# --------------------------------------------------------------------------- image helpers

def _as_rgb_u8(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"expected HxWx3 RGB array, got shape {arr.shape}")
    arr = arr[..., :3]
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("image contains non-finite values")
        if arr.size and float(arr.max()) <= 1.0:
            arr = arr * 255.0
        return np.clip(np.rint(arr), 0, 255).astype(np.int16)
    if np.issubdtype(arr.dtype, np.integer):
        return np.clip(arr, 0, 255).astype(np.int16)
    raise ValueError(f"unsupported image dtype {arr.dtype}")


def _shift_and(m: np.ndarray, diag: bool) -> np.ndarray:
    p = np.pad(m, 1)
    out = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    if diag:
        out &= p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:]
    return out


def _shift_or(m: np.ndarray, diag: bool) -> np.ndarray:
    p = np.pad(m, 1)
    out = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    if diag:
        out |= p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
    return out


def erode(mask: np.ndarray, radius: int) -> np.ndarray:
    """Approximate disk erosion (alternating cross / square = octagon)."""
    m = mask.astype(bool)
    for i in range(int(radius)):
        m = _shift_and(m, diag=bool(i % 2))
        if not m.any():
            break
    return m


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    m = mask.astype(bool)
    for i in range(int(radius)):
        m = _shift_or(m, diag=bool(i % 2))
    return m


def label_components(mask: np.ndarray, connectivity: int = 8, *, boxes: bool = False):
    """Connected-component labelling (run-length union-find, NumPy + Python).

    Returns ``(labels int32, n)``; background is 0, components are 1..n.  With
    ``boxes=True`` returns ``(labels, n, boxes)`` where ``boxes[i-1]`` is
    ``(x0, y0, x1, y1, area)`` of component ``i`` (exclusive ends).
    """
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    labels = np.zeros((h, w), dtype=np.int32)
    if not m.any():
        return (labels, 0, []) if boxes else (labels, 0)
    d = np.diff(np.pad(m.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    sr, sc = np.nonzero(d == 1)
    _, ec = np.nonzero(d == -1)
    n_runs = len(sr)
    parent = list(range(n_runs))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    row_ptr = np.searchsorted(sr, np.arange(h + 1)).tolist()
    scl, ecl = sc.tolist(), ec.tolist()
    slack = 1 if connectivity == 8 else 0
    for y in range(1, h):
        a, a_end = row_ptr[y - 1], row_ptr[y]
        b, b_end = row_ptr[y], row_ptr[y + 1]
        while a < a_end and b < b_end:
            if scl[b] < ecl[a] + slack and scl[a] < ecl[b] + slack:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            if ecl[a] < ecl[b]:
                a += 1
            else:
                b += 1
    remap: dict[int, int] = {}
    run_lab = [remap.setdefault(find(i), len(remap) + 1) for i in range(n_runs)]
    srl = sr.tolist()
    for i in range(n_runs):
        labels[srl[i], scl[i]:ecl[i]] = run_lab[i]
    n = len(remap)
    if not boxes:
        return labels, n
    ids = np.asarray(run_lab)
    x0 = np.full(n + 1, w)
    y0 = np.full(n + 1, h)
    x1 = np.zeros(n + 1, dtype=np.int64)
    y1 = np.zeros(n + 1, dtype=np.int64)
    np.minimum.at(x0, ids, sc)
    np.minimum.at(y0, ids, sr)
    np.maximum.at(x1, ids, ec)
    np.maximum.at(y1, ids, sr + 1)
    area = np.bincount(ids, weights=ec - sc, minlength=n + 1).astype(np.int64)
    return labels, n, [(int(x0[i]), int(y0[i]), int(x1[i]), int(y1[i]), int(area[i])) for i in range(1, n + 1)]


def _orientation(xs: np.ndarray, ys: np.ndarray, cx: float, cy: float) -> tuple[float | None, float]:
    """3-fold orientation (degrees mod 120, y up) and normalised strength."""
    if len(xs) < 8:
        return None, 0.0
    z = (xs - cx) - 1j * (ys - cy)
    m3 = (z ** 3).sum()
    norm = float((np.abs(z) ** 3).sum())
    if norm <= 0:
        return None, 0.0
    return float((math.degrees(math.atan2(m3.imag, m3.real)) / 3.0) % 120.0), float(abs(m3) / norm)


def _mod120_dist(a: float, b: float) -> float:
    d = abs(a - b) % 120.0
    return min(d, 120.0 - d)


def cardinal_from_angle(angle: float | None) -> tuple[Direction | None, float]:
    """Nearest cardinal direction for a mod-120 triangle angle and its error (deg)."""
    if angle is None:
        return None, 180.0
    best = min(_CARDINAL_MOD120, key=lambda d: _mod120_dist(angle, _CARDINAL_MOD120[d]))
    return best, _mod120_dist(angle, _CARDINAL_MOD120[best])


# --------------------------------------------------------------------------- board location

def _span(frac: np.ndarray, thresh: float) -> tuple[int, int] | None:
    idx = np.nonzero(frac > thresh)[0]
    if len(idx) == 0:
        return None
    return int(idx[0]), int(idx[-1]) + 1


def locate_board(rgb: np.ndarray, cfg: IQOSFlowConfig) -> tuple[int, int, int, int]:
    """Inner playfield rectangle ``(x0, y0, x1, y1)`` (exclusive ends).

    The board must be visible on at least one side of each axis; a cut side is
    inferred from the calibrated aspect ratio.  Raises ``FlowError``.
    """
    h, w = rgb.shape[:2]
    if cfg.roi is not None:
        x0, y0, x1, y1 = cfg.roi
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            raise FlowError("roi_outside_image")
        return cfg.roi
    bg = np.abs(rgb - np.asarray(cfg.background, dtype=np.int16)).max(-1) <= cfg.bg_tolerance
    if bg.mean() < 0.15:
        raise FlowError("board_not_found")
    ys = _span(bg.mean(1), 0.25)
    if ys is None:
        raise FlowError("board_not_found")
    xs = _span(bg[ys[0]:ys[1]].mean(0), 0.25)
    if xs is None:
        raise FlowError("board_not_found")
    (x0, x1), (y0, y1) = xs, ys
    top_cut, bottom_cut = y0 == 0, y1 == h
    left_cut, right_cut = x0 == 0, x1 == w
    if top_cut and bottom_cut and left_cut and right_cut:
        # image cropped exactly to the inner playfield (no border visible)
        if abs((w / h) / cfg.inner_aspect - 1.0) <= 0.03:
            return 0, 0, w, h
        raise FlowError("board_cut_off")
    if (top_cut and bottom_cut) or (left_cut and right_cut):
        raise FlowError("board_cut_off")
    if (top_cut or bottom_cut) and (left_cut or right_cut):
        raise FlowError("board_cut_off")
    if top_cut or bottom_cut:
        full_h = int(round((x1 - x0) / cfg.inner_aspect))
        if top_cut:
            y0 = y1 - full_h
        else:
            y1 = y0 + full_h
    elif left_cut or right_cut:
        full_w = int(round((y1 - y0) * cfg.inner_aspect))
        if left_cut:
            x0 = x1 - full_w
        else:
            x1 = x0 + full_w
    bw, bh = x1 - x0, y1 - y0
    if bw < cfg.cols * 4 or bh < cfg.rows * 4:
        raise FlowError("board_too_small")
    aspect = bw / bh
    if abs(aspect / cfg.inner_aspect - 1.0) > 0.06:
        raise FlowError(f"board_aspect:{aspect:.3f}")
    return x0, y0, x1, y1


# --------------------------------------------------------------------------- recognizer

class _Grid:
    def __init__(self, roi: tuple[int, int, int, int], cfg: IQOSFlowConfig) -> None:
        x0, y0, x1, y1 = roi
        self.w, self.h = x1 - x0, y1 - y0
        assert cfg.pitch_frac is not None
        self.px = self.w * cfg.pitch_frac[0]
        self.py = self.h * cfg.pitch_frac[1]
        self.gx = x0 + self.w * cfg.origin_frac[0]
        self.gy = y0 + self.h * cfg.origin_frac[1]
        self.pitch = (self.px + self.py) / 2.0

    def to_grid(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.gx) / self.px - 0.5, (y - self.gy) / self.py - 0.5

    def to_px(self, u: float, v: float) -> tuple[float, float]:
        return self.gx + (u + 0.5) * self.px, self.gy + (v + 0.5) * self.py


def _edge_band(inside: np.ndarray) -> np.ndarray:
    """Pixels of ``inside`` that touch its outline (or the array border)."""
    return inside & ~_shift_and(inside, diag=False)


@lru_cache(maxsize=8)
def _corner_mask_cached(shape: tuple[int, int], roi: tuple[int, int, int, int], radius: float) -> np.ndarray:
    m = _corner_mask_uncached(shape, roi, radius)
    m.setflags(write=False)
    return m


def _corner_mask(shape: tuple[int, int], roi: tuple[int, int, int, int], radius: float) -> np.ndarray:
    return _corner_mask_cached(tuple(shape), tuple(int(v) for v in roi), round(float(radius), 2))


def _corner_mask_uncached(shape: tuple[int, int], roi: tuple[int, int, int, int], radius: float) -> np.ndarray:
    """True inside the rounded inner rectangle (in image coordinates)."""
    h, w = shape
    x0, y0, x1, y1 = roi
    yy, xx = np.mgrid[0:h, 0:w]
    inside = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
    r = max(0.0, radius)
    if r > 0:
        cx = np.clip(xx + 0.5, x0 + r, x1 - r)
        cy = np.clip(yy + 0.5, y0 + r, y1 - r)
        inside &= (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= r * r
    return inside


def _downsample(rgb: np.ndarray, f: int) -> np.ndarray:
    h, w = (rgb.shape[0] // f) * f, (rgb.shape[1] // f) * f
    blocks = rgb[:h, :w].reshape(h // f, f, w // f, f, 3).astype(np.float32)
    return np.rint(blocks.mean(axis=(1, 3))).astype(np.int16)


def detect(rgb_in: Any, cfg: IQOSFlowConfig | None = None) -> FlowDetection:
    """Find board, head, rings and unknown sprites (no snake ordering yet).

    Raises ``FlowError``; its ``detection`` carries whatever was found.
    """
    cfg = cfg or IQOSFlowConfig()
    try:
        rgb = _as_rgb_u8(rgb_in)
    except ValueError as exc:
        raise FlowError(f"invalid_image: {exc}") from None
    roi = locate_board(rgb, cfg)
    grid = _Grid(roi, cfg)
    if grid.pitch < 8:
        raise FlowError("board_too_small")

    # Large captures (2x Retina) are block-averaged so the pitch is ~20-32 px:
    # same result on the recorded frames, ~4x faster.
    f = 1
    if cfg.max_work_pitch is not None and grid.pitch > cfg.max_work_pitch:
        f = int(math.ceil(grid.pitch / cfg.max_work_pitch))
    if f > 1:
        work = _downsample(rgb, f)
        # only blocks lying fully inside the playfield (no border colour mixed in)
        wroi = (-(-roi[0] // f), -(-roi[1] // f), roi[2] // f, roi[3] // f)
    else:
        work, wroi = rgb, roi
    wgrid = _Grid(wroi, cfg)  # type: ignore[arg-type]
    pitch = wgrid.pitch

    h, w = work.shape[:2]
    x0, y0, x1, y1 = wroi
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    sub = work[cy0:cy1, cx0:cx1]
    inside = _corner_mask(sub.shape[:2], (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0),
                          cfg.corner_radius_frac * pitch)
    r, g, b = sub[..., 0], sub[..., 1], sub[..., 2]
    fg = (np.abs(sub - np.asarray(cfg.background, dtype=np.int16)).max(-1) > cfg.bg_tolerance) & inside
    cyan = fg & (b - r > 25) & (g - r > 25)
    other = fg & ~cyan
    other &= ~dilate(cyan, max(1, int(round(0.07 * pitch))))   # anti-aliased fringes of cyan sprites

    def sprite(kind: str, sx: float, sy: float, area: int, ang: float | None = None, strength: float = 0.0
               ) -> Sprite:
        """``sx, sy``: continuous coordinates inside ``sub`` -> full-resolution sprite."""
        x, y = (sx + cx0) * f, (sy + cy0) * f
        u, v = grid.to_grid(x, y)
        return Sprite(kind, x, y, u, v, int(area * f * f), ang, strength)

    # ---- unknown coloured blobs (non cyan) -------------------------------------------
    unknown: list[Sprite] = []
    unknown_boxes: list[tuple[int, int, int, int]] = []
    overlay = False
    barriers: list[Cell] = []
    if cfg.barrier_walls and other.any():
        # v8: barrier runs first, so an item next to a bar stays its own sprite and the bar no "overlay"
        barriers, bar_mask = _barrier_pass(other, sub, wgrid, (cx0, cy0), cfg, pitch)
        if barriers:
            other &= ~bar_mask
            for cu, cv in barriers:
                px0, py0 = wgrid.to_px(cu - 0.5, cv - 0.5)
                px1, py1 = wgrid.to_px(cu + 0.5, cv + 0.5)
                unknown.append(sprite("barrier", (px0 + px1) / 2 - cx0, (py0 + py1) / 2 - cy0,
                                      int(pitch * pitch)))
                # one box per cell: assemble() blocks exactly the bar cells
                unknown_boxes.append((int(round(px0 * f)), int(round(py0 * f)),
                                      int(round(px1 * f)), int(round(py1 * f))))
    if other.any():
        lab, n, boxes = label_components(dilate(other, 1) & fg, 8, boxes=True)
        for i, (bx0, by0, bx1, by1, area) in enumerate(boxes, start=1):
            if area < cfg.unknown_min_area * pitch * pitch:
                continue
            ys, xs = np.nonzero(lab[by0:by1, bx0:bx1] == i)
            unknown.append(sprite("unknown", float(xs.mean()) + bx0 + 0.5, float(ys.mean()) + by0 + 0.5, area))
            unknown_boxes.append(((bx0 + cx0) * f, (by0 + cy0) * f, (bx1 + cx0) * f, (by1 + cy0) * f))
            overlay |= area > cfg.overlay_area * pitch * pitch
    if overlay:
        raise FlowError("overlay_or_unknown_large", FlowDetection(
            roi, (grid.px, grid.py), None, (), tuple(unknown), unknown_boxes=tuple(unknown_boxes)))

    # ---- items: classify every unknown blob by its cell; teal items (helmet, scissors) are masked out of
    # the cyan layer so they are never mistaken for the head or body rings.
    items: list = []
    if cfg.classify_items and unknown:
        from .flow_items import classify_patch
        for sp in unknown:
            cu, cv = int(round(sp.u)), int(round(sp.v))
            if not (0 <= cu < (cfg.cols or 0) and 0 <= cv < (cfg.rows or 0)):
                continue
            px0, py0 = grid.to_px(cu - 0.5, cv - 0.5)
            px1, py1 = grid.to_px(cu + 0.5, cv + 0.5)
            fx0, fy0 = max(0, int(round(px0))), max(0, int(round(py0)))
            fx1, fy1 = min(rgb.shape[1], int(round(px1))), min(rgb.shape[0], int(round(py1)))
            if fx1 - fx0 < 3 or fy1 - fy0 < 3:
                continue
            kind = "barrier" if sp.kind == "barrier" else classify_patch(rgb[fy0:fy1, fx0:fx1], cfg.background)[0]
            if any(c == (cu, cv) for c, _ in items):
                continue
            items.append(((cu, cv), kind))
            if kind in ("shield", "shrink"):
                sx0, sy0 = max(0, fx0 // f - cx0), max(0, fy0 // f - cy0)
                sx1, sy1 = max(0, -(-fx1 // f) - cx0), max(0, -(-fy1 // f) - cy0)
                cyan[sy0:sy1, sx0:sx1] = False

    # ---- rings via enclosed holes ------------------------------------------------------
    solid = (dilate(cyan, 1) & fg) | cyan
    lab_bg, n_bg, bg_boxes = label_components(~solid & inside, 4, boxes=True)
    rings: list[Sprite] = []
    hole_mask = np.zeros_like(cyan)
    if n_bg:
        edge_touch = set(np.unique(lab_bg[_edge_band(inside)]).tolist())
        lo, hi = cfg.hole_area[0] * pitch * pitch, cfg.hole_area[1] * pitch * pitch
        rad = 0.45 * pitch
        for i, (bx0, by0, bx1, by1, area) in enumerate(bg_boxes, start=1):
            if i in edge_touch or not lo <= area <= hi:
                continue
            bw, bh = bx1 - bx0, by1 - by0
            if max(bw, bh) > 0.85 * pitch or min(bw, bh) < 0.25 * pitch:
                continue
            ys, xs = np.nonzero(lab_bg[by0:by1, bx0:bx1] == i)
            ys, xs = ys + by0, xs + bx0
            hole_mask[ys, xs] = True
            hx, hy = float(xs.mean()), float(ys.mean())
            # orientation from the filled sprite near the hole centre
            yy0, yy1 = int(max(0, hy - rad - 1)), int(min(sub.shape[0], hy + rad + 2))
            xx0, xx1 = int(max(0, hx - rad - 1)), int(min(sub.shape[1], hx + rad + 2))
            win = cyan[yy0:yy1, xx0:xx1] | (lab_bg[yy0:yy1, xx0:xx1] == i)
            wy, wx = np.nonzero(win)
            wy, wx = wy + yy0, wx + xx0
            keep = (wx - hx) ** 2 + (wy - hy) ** 2 <= rad * rad
            ang, strength = _orientation(wx[keep].astype(float), wy[keep].astype(float), hx, hy)
            rings.append(sprite("ring", hx + 0.5, hy + 0.5, area, ang, strength))

    # ---- head via solid core -----------------------------------------------------------
    core_r = max(2, int(round(cfg.head_core_frac * pitch)))
    filled = solid | hole_mask
    core = erode(solid & ~hole_mask, core_r)
    heads: list[Sprite] = []
    big_blob = False
    if core.any():
        lab_c, n_c, core_boxes = label_components(core, 8, boxes=True)
        for i, (bx0, by0, bx1, by1, area) in enumerate(core_boxes, start=1):
            if area < cfg.min_head_core_area * pitch * pitch:
                continue
            if area > cfg.max_head_core_area * pitch * pitch:
                big_blob = True     # e.g. the countdown triangle: not a head sprite
                continue
            ys, xs = np.nonzero(lab_c[by0:by1, bx0:bx1] == i)
            kx, ky = float(xs.mean()) + bx0, float(ys.mean()) + by0
            cand = sprite("head", kx + 0.5, ky + 0.5, area)
            if any(math.hypot(cand.u - rg.u, cand.v - rg.v) < 0.4 for rg in rings):
                continue   # thick overlap of rings, not a solid head
            # orientation: reconstruct the head silhouette around the core (local window)
            m = core_r + 2
            wx0, wy0 = max(0, bx0 - m), max(0, by0 - m)
            wx1, wy1 = min(sub.shape[1], bx1 + m), min(sub.shape[0], by1 + m)
            recon = dilate(lab_c[wy0:wy1, wx0:wx1] == i, core_r + 1) & filled[wy0:wy1, wx0:wx1]
            hy_, hx_ = np.nonzero(recon)
            hy_, hx_ = hy_ + wy0, hx_ + wx0
            keep = (hx_ - kx) ** 2 + (hy_ - ky) ** 2 <= (0.48 * pitch) ** 2
            ang, strength = _orientation(hx_[keep].astype(float), hy_[keep].astype(float), kx, ky)
            heads.append(replace(cand, angle=ang, strength=strength))
    cyan_area = float(cyan.sum()) / (pitch * pitch)
    explained = len(heads) * cfg.head_sprite_area + len(rings) * cfg.ring_sprite_area
    det = FlowDetection(roi, (grid.px, grid.py), heads[0] if len(heads) == 1 else None,
                        tuple(rings), tuple(unknown), unknown_boxes=tuple(unknown_boxes),
                        cyan_excess=cyan_area - explained, items=tuple(items), barriers=tuple(barriers))
    if big_blob:
        raise FlowError("unknown_cyan_blob", det)
    if not heads:
        raise FlowError("missing_head", det)
    if len(heads) > 1:
        raise FlowError(f"ambiguous_head:{len(heads)}", det)
    if cyan_area - explained > cfg.max_cyan_excess:
        # cyan pixels no head/ring accounts for (hidden hole, new segment under the head, ...). A separate
        # cyan blob well away from every snake sprite is an unrecognised item: keep the board, block its cell.
        extra = _far_cyan_cells(cyan, heads + rings, sprite, pitch, cfg) if cfg.classify_items else None
        if not extra:
            raise FlowError(f"unexplained_sprite:{cyan_area - explained:.2f}", det)
        det = replace(det, items=tuple(det.items) + tuple((c, "unknown") for c in extra
                                                          if all(c != ic for ic, _ in det.items)))
    return det


def _barrier_pass(other: np.ndarray, sub: np.ndarray, wgrid: "_Grid", origin: tuple[int, int],
                  cfg: IQOSFlowConfig, pitch: float) -> tuple[list[Cell], np.ndarray]:
    """Barrier cells (level 2+) among the non-cyan pixels, and the pixel mask to drop from ``other``.

    The game draws a barrier as one dark grey tile per cell (rounded caps at the ends of a run), so a barrier
    component is grey, dark, fills whole cells and is one cell thick. Overlays (level banner with its dark
    centre, result dialog, fade) fail one of those tests and still raise ``overlay_or_unknown_large``.
    """
    r, g, b = sub[..., 0], sub[..., 1], sub[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    grey = other & (mx - mn < 25) & (mx < max(cfg.background) - 20)
    drop = np.zeros_like(other)
    cells: list[Cell] = []
    if not grey.any():
        return cells, drop
    lab, n, boxes = label_components(grey, 8, boxes=True)
    need = cfg.barrier_cell_fill * pitch * pitch
    for i, (bx0, by0, bx1, by1, area) in enumerate(boxes, start=1):
        if area < need:
            continue
        ys, xs = np.nonzero(lab[by0:by1, bx0:bx1] == i)
        u = (xs + bx0 + origin[0] + 0.5 - wgrid.gx) / wgrid.px - 0.5
        v = (ys + by0 + origin[1] + 0.5 - wgrid.gy) / wgrid.py - 0.5
        counts: dict[Cell, int] = {}
        for c in zip(np.rint(u).astype(int).tolist(), np.rint(v).astype(int).tolist()):
            counts[c] = counts.get(c, 0) + 1
        run = {c for c, k in counts.items() if k >= need
               and 0 <= c[0] < (cfg.cols or 0) and 0 <= c[1] < (cfg.rows or 0)}
        if not run or len(run) > cfg.barrier_max_cells:
            continue
        if area - sum(counts[c] for c in run) > cfg.barrier_outside * area:
            continue
        if any((x + 1, y) in run and (x, y + 1) in run and (x + 1, y + 1) in run for x, y in run):
            continue                          # a filled 2x2 block: not a one-cell-thick run
        for cu, cv in sorted(run):
            px0, py0 = wgrid.to_px(cu - 0.5, cv - 0.5)
            px1, py1 = wgrid.to_px(cu + 0.5, cv + 0.5)
            sx0, sy0 = max(0, int(px0) - origin[0] - 1), max(0, int(py0) - origin[1] - 1)
            sx1, sy1 = int(math.ceil(px1)) - origin[0] + 1, int(math.ceil(py1)) - origin[1] + 1
            drop[sy0:sy1, sx0:sx1] = True
            cells.append((cu, cv))
    return sorted(set(cells)), drop & other


def _far_cyan_cells(cyan: np.ndarray, sprites: list, sprite, pitch: float, cfg: IQOSFlowConfig):
    """Cells of cyan blobs whose every pixel is > 0.75 cell from all head/ring centres, else None."""
    lab, n, boxes = label_components(cyan, 8, boxes=True)
    cells = []
    unexplained = 0.0
    for i, (bx0, by0, bx1, by1, area) in enumerate(boxes, start=1):
        if area < 0.05 * pitch * pitch:
            continue
        ys, xs = np.nonzero(lab[by0:by1, bx0:bx1] == i)
        sp = sprite("unknown", float(xs.mean()) + bx0 + 0.5, float(ys.mean()) + by0 + 0.5, area)
        near = min((math.hypot(sp.u - o.u, sp.v - o.v) for o in sprites), default=9.0)
        if near < 0.75:
            continue
        if area > 1.5 * pitch * pitch:
            return None
        cu, cv = int(round(sp.u)), int(round(sp.v))
        if 0 <= cu < (cfg.cols or 0) and 0 <= cv < (cfg.rows or 0):
            cells.append((cu, cv))
            unexplained += area / (pitch * pitch)
    return cells or None


# --------------------------------------------------------------------------- snake assembly

def _offset(sp: Sprite) -> float:
    """Distance (Chebyshev, cells) of a sprite from its nearest cell centre."""
    return max(abs(sp.u - round(sp.u)), abs(sp.v - round(sp.v)))


def _cell(sp: Sprite) -> Cell:
    return int(round(sp.u)), int(round(sp.v))


def _is_upright(rg: Sprite, cfg: IQOSFlowConfig) -> bool:
    d, err = cardinal_from_angle(rg.angle)
    return rg.strength >= cfg.min_ring_strength and d is Direction.UP and err <= cfg.food_angle_tol


def _greedy_chain(head: Sprite, pool: list[Sprite], cfg: IQOSFlowConfig, hint: set[Cell]
                  ) -> tuple[list[Sprite], list[Sprite]] | None:
    """Follow nearest segments from the head in continuous coordinates.

    Consecutive segments are <= 1 cell apart (exactly 1 on straights, less on
    curved corners) while non-consecutive neighbours are >= 1 apart, so the
    nearest ring wins.  Returns ``(chain, leftover)`` or ``None`` if a step is
    too close to call.
    """
    chain = [head]
    pool = list(pool)
    while pool:
        ahead = chain[-1]
        cands = sorted(((math.hypot(rg.u - ahead.u, rg.v - ahead.v), k) for k, rg in enumerate(pool)),
                       key=lambda t: t[0])
        cands = [c for c in cands if cfg.ring_link[0] <= c[0] <= cfg.ring_link[1]]
        if not cands:
            break
        if len(cands) > 1 and cands[1][0] - cands[0][0] < cfg.link_margin:
            not_food = [c for c in cands if _cell(pool[c[1]]) not in hint]
            if len(not_food) < len(cands) and not_food and (
                    len(not_food) == 1 or not_food[1][0] - not_food[0][0] >= cfg.link_margin):
                cands = not_food
            else:
                return None
        chain.append(pool.pop(cands[0][1]))
    return chain, pool


def _snap_chain(chain: Sequence[Sprite], cfg: IQOSFlowConfig) -> list[Cell] | None:
    """Snap an ordered chain to a 4-connected, self-avoiding cell path."""
    cols, rows = cfg.cols, cfg.rows
    assert cols is not None and rows is not None
    head = chain[0]
    hc = _cell(head)
    if not (0 <= hc[0] < cols and 0 <= hc[1] < rows):
        return None
    if math.hypot(head.u - hc[0], head.v - hc[1]) > cfg.snap_tolerance:
        return None
    cells, used = [hc], {hc}
    for sp in chain[1:]:
        px, py = cells[-1]
        best_cell, best_d = None, 1e9
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            c = (px + dx, py + dy)
            if cfg.wrap:
                c = (c[0] % cols, c[1] % rows)
            elif not (0 <= c[0] < cols and 0 <= c[1] < rows):
                continue
            if c in used:
                continue
            d = math.hypot(sp.u - c[0], sp.v - c[1])
            if d < best_d:
                best_cell, best_d = c, d
        if best_cell is None or best_d > cfg.snap_tolerance:
            return None
        cells.append(best_cell)
        used.add(best_cell)
    return cells


def _cell_level_chain(head: Sprite, pool: list[Sprite], cfg: IQOSFlowConfig, hint: set[Cell]
                      ) -> tuple[list[Sprite], list[Cell], list[Sprite]] | None:
    """Fallback for coiled snakes: unique Hamiltonian path over snapped cells.

    Only used when sprites sit close to cell centres (otherwise snapping is
    itself ambiguous).  Rings that could be food (upright, centred) may be left
    out; the accepted solution must be unique.
    """
    cols, rows = cfg.cols, cfg.rows
    assert cols is not None and rows is not None
    if any(_offset(sp) > cfg.cell_fallback_offset for sp in [head, *pool]):
        return None
    hc = _cell(head)
    by_cell: dict[Cell, Sprite] = {}
    for rg in pool:
        c = _cell(rg)
        if c in by_cell or c == hc or not (0 <= c[0] < cols and 0 <= c[1] < rows):
            return None
        by_cell[c] = rg
    foodish = sorted((c for c, rg in by_cell.items() if _is_upright(rg, cfg)), key=lambda c: c not in hint)
    options: list[tuple[Cell, ...]] = [()] + [(c,) for c in foodish[:cfg.max_food + 2]]
    solutions: list[tuple[tuple[Cell, ...], tuple[Cell, ...]]] = []
    for excluded in options:
        nodes = frozenset([hc, *(c for c in by_cell if c not in excluded)])
        adj = {c: tuple(v for v in _neighbors(c, cols, rows, cfg.wrap) if v in nodes) for c in nodes}
        paths, exhausted = _hamiltonian_paths(hc, nodes, adj, limit=2, budget=cfg.search_budget)
        if exhausted:
            return None
        if paths:
            if len(paths) > 1 or solutions:
                return None
            solutions.append((paths[0], excluded))
            if not excluded:
                break     # the solution using every ring wins outright
    if len(solutions) != 1:
        return None
    path, excluded = solutions[0]
    chain = [head, *(by_cell[c] for c in path[1:])]
    return chain, list(path), [by_cell[c] for c in excluded]


def assemble(det: FlowDetection, cfg: IQOSFlowConfig,
             food_hint: Iterable[Cell] = ()) -> FlowDetection:
    """Order the snake head-first, snap it to cells, classify food/obstacles.

    Rendering rules measured on recorded frames and relied upon here: every
    body ring is rotated like the head (the whole snake turns at once), food is
    always upright, and all segments tween in phase with the head.
    """
    head = det.head
    if head is None:
        raise FlowError("missing_head", det)
    grid = _Grid(det.roi, cfg)
    cols, rows = cfg.cols, cfg.rows
    assert cols is not None and rows is not None
    hint = set(food_hint)

    head_angle = head.angle if head.angle is not None and head.strength >= cfg.min_head_strength else None
    head_mid = _offset(head) >= cfg.static_head_offset
    body_pool: list[Sprite] = []
    not_body: list[Sprite] = []
    for rg in det.rings:
        static = head_mid and _offset(rg) < cfg.static_ring_offset
        rotated_like_head = (head_angle is None or rg.angle is None or rg.strength < cfg.min_ring_strength
                             or _mod120_dist(rg.angle, head_angle) <= cfg.body_angle_tol)
        (body_pool if rotated_like_head and not static else not_body).append(rg)

    greedy = _greedy_chain(head, body_pool, cfg, hint)
    if greedy is not None:
        chain, leftover = greedy
        snapped = _snap_chain(chain, cfg)
        if snapped is None:
            raise FlowError("snake_snap", det)
        cells = snapped
    else:
        fallback = _cell_level_chain(head, body_pool, cfg, hint)
        if fallback is None:
            raise FlowError("snake_ambiguous", det)
        chain, cells, leftover = fallback
    used = set(cells)

    # leftover rings must be food: upright and centred on a cell
    food_sprites: list[Sprite] = []
    food_cells: list[Cell] = []
    stray: set[Cell] = set()      # v3: rings that are neither snake nor clean food -> obstacles
    degrade = cfg.classify_items
    for rg in leftover + not_body:
        fc = _cell(rg)
        bad = None
        if not _is_upright(rg, cfg):
            bad = "orphan_body_ring"
        elif math.hypot(rg.u - fc[0], rg.v - fc[1]) > cfg.food_off_grid:
            bad = "food_off_grid"
        elif not (0 <= fc[0] < cols and 0 <= fc[1] < rows) or fc in used or fc in food_cells:
            bad = "food_conflict"
        if bad is not None:
            if not degrade:
                raise FlowError(bad, det)
            if 0 <= fc[0] < cols and 0 <= fc[1] < rows and fc not in used:
                stray.add(fc)
            continue
        food_sprites.append(rg)
        food_cells.append(fc)
    if len(food_cells) > cfg.max_food:
        if not degrade:
            raise FlowError(f"too_many_food:{len(food_cells)}", det)
        order = sorted(range(len(food_cells)), key=lambda i: (
            0 if food_cells[i] in hint else 1, _offset(food_sprites[i])))
        keep = set(order[:cfg.max_food])
        stray |= {food_cells[i] for i in range(len(food_cells)) if i not in keep}
        food_sprites = [food_sprites[i] for i in sorted(keep)]
        food_cells = [food_cells[i] for i in sorted(keep)]

    # unknown sprites -> obstacle cells covering their bounding boxes
    obstacles: set[Cell] = set()
    for bx0, by0, bx1, by1 in det.unknown_boxes:
        u0, v0 = grid.to_grid(bx0 + 0.15 * grid.px, by0 + 0.15 * grid.py)
        u1, v1 = grid.to_grid(bx1 - 0.15 * grid.px, by1 - 0.15 * grid.py)
        for cu in range(int(round(min(u0, u1))), int(round(max(u0, u1))) + 1):
            for cv in range(int(round(min(v0, v1))), int(round(max(v0, v1))) + 1):
                if 0 <= cu < cols and 0 <= cv < rows:
                    obstacles.add((cu, cv))
    for c, _kind in det.items:
        if 0 <= c[0] < cols and 0 <= c[1] < rows:
            obstacles.add(c)
    obstacles |= stray
    if obstacles & used:
        if not degrade:
            raise FlowError("unknown_overlaps_snake", det)
        obstacles -= used
    food_cells = [c for c in food_cells if c not in obstacles]

    # direction: head triangle, else the shared ring rotation, else neck -> head
    head_dir, head_err = cardinal_from_angle(head_angle)
    if head_err > cfg.direction_angle_tol:
        head_dir = None
    if head_dir is None:
        ring_dirs = [cardinal_from_angle(rg.angle) for rg in chain[1:]
                     if rg.angle is not None and rg.strength >= cfg.min_ring_strength]
        if ring_dirs and len({d for d, _ in ring_dirs}) == 1 and max(e for _, e in ring_dirs) <= cfg.direction_angle_tol:
            head_dir = ring_dirs[0][0]
    body_dir = _DIR_BY_DELTA.get(_delta(cells[1], cells[0], cols, rows, cfg.wrap)) if len(cells) > 1 else None
    direction = head_dir
    if head_dir is not None and body_dir is not None and head_dir is body_dir.opposite:
        direction = body_dir   # would point into its own neck: impossible, trust the body
    if direction is None:
        direction = body_dir
    progress = 0.0
    if direction is not None:
        progress = (head.u - cells[0][0]) * direction.delta[0] + (head.v - cells[0][1]) * direction.delta[1]
    return replace(det, snake_sprites=tuple(chain), food_sprites=tuple(food_sprites),
                   snake=tuple(cells), food=tuple(food_cells), obstacles=tuple(sorted(obstacles)),
                   direction=direction, head_direction=head_dir, progress=float(progress))


def _delta(a: Cell, b: Cell, cols: int, rows: int, wrap: bool) -> Cell:
    dx, dy = b[0] - a[0], b[1] - a[1]
    if wrap:
        if abs(dx) > 1:
            dx = -int(math.copysign(1, dx))
        if abs(dy) > 1:
            dy = -int(math.copysign(1, dy))
    return dx, dy


def recognize(rgb: Any, cfg: IQOSFlowConfig | None = None, food_hint: Iterable[Cell] = ()) -> FlowDetection:
    """``detect`` + ``assemble``; raises ``FlowError`` (with ``.reason``) on failure."""
    cfg = cfg or IQOSFlowConfig()
    return assemble(detect(rgb, cfg), cfg, food_hint)


def labels_for(det: FlowDetection, cols: int, rows: int) -> np.ndarray:
    lab = np.full((rows, cols), LABEL_BACKGROUND, dtype=np.int8)
    for c in det.obstacles:
        lab[c[1], c[0]] = LABEL_WALL
    for c in det.food:
        lab[c[1], c[0]] = LABEL_FOOD
    for c in det.snake[1:]:
        lab[c[1], c[0]] = LABEL_BODY
    if det.snake:
        lab[det.snake[0][1], det.snake[0][0]] = LABEL_HEAD
    return lab


# --------------------------------------------------------------------------- tracker

class IQOSFlowTracker:
    """Turns successive Flow board screenshots into validated ``GameState``s.

    ``observe`` returns ``Observation(state, reason, labels)`` (``reason`` is
    ``"ok"``, ``"ok:recovered"`` or a failure code).  ``last_detection`` keeps
    the full ``FlowDetection`` (pixel positions, tween ``progress``) of the
    latest frame that got far enough to have one.
    """

    def __init__(self, config: IQOSFlowConfig | None = None) -> None:
        self.config = config or IQOSFlowConfig()
        self.reset()

    def reset(self) -> None:
        self._frame = 0
        self._last: GameState | None = None
        self._last_frame = 0
        self._last_ts = 0.0
        self._pending: GameState | None = None
        self._pending_frame = 0
        self._food_hint: set[Cell] = set()
        self.last_detection: FlowDetection | None = None

    @property
    def last_state(self) -> GameState | None:
        return self._last

    def observe(self, rgb: np.ndarray, timestamp: float | None = None) -> Observation:
        self._frame += 1
        ts = time.monotonic() if timestamp is None else float(timestamp)
        cfg = self.config
        if self._last is not None and cfg.stale_after is not None and (
                ts - self._last_ts > cfg.stale_after or ts < self._last_ts):
            self._last = None
            self._pending = None
        try:
            det = recognize(rgb, cfg, self._food_hint)
        except FlowError as exc:
            self.last_detection = exc.detection
            rebuilt = self._continue(exc.detection, exc.reason, ts)
            if rebuilt is not None:
                return rebuilt
            return Observation(None, exc.reason, None)
        self.last_detection = det
        assert cfg.cols is not None and cfg.rows is not None
        labels = labels_for(det, cfg.cols, cfg.rows)
        conf = 1.0
        if det.head_direction is None:
            conf *= 0.8
        if det.direction is None:
            if self._last is not None:
                direction = self._last.direction
            else:
                direction, conf = Direction.RIGHT, 0.5   # single head, orientation unclear
        else:
            direction = det.direction
        state = GameState(width=cfg.cols, height=cfg.rows, snake=det.snake, food=frozenset(det.food),
                          obstacles=frozenset(det.obstacles), direction=direction, wrap=cfg.wrap,
                          confidence=conf, timestamp=ts)
        reason = "ok"
        if self._last is not None and cfg.max_head_step is not None:
            allowed = cfg.max_head_step * max(1, self._frame - self._last_frame)
            jump = abs(state.snake[0][0] - self._last.snake[0][0]) + abs(state.snake[0][1] - self._last.snake[0][1])
            shrunk = len(state.snake) < len(self._last.snake)
            if jump > allowed or shrunk:
                pend = self._pending
                confirmed = pend is not None and self._frame - self._pending_frame <= 2 and (
                    abs(state.snake[0][0] - pend.snake[0][0]) + abs(state.snake[0][1] - pend.snake[0][1])
                    <= cfg.max_head_step * (self._frame - self._pending_frame)
                    and len(state.snake) >= len(pend.snake))
                W, H = cfg.cols, cfg.rows
                dxw = abs(state.snake[0][0] - self._last.snake[0][0])
                dyw = abs(state.snake[0][1] - self._last.snake[0][1])
                wrap_jump = min(dxw, W - dxw) + min(dyw, H - dyw)
                across = cfg.continuity_wrap and jump > allowed and wrap_jump <= 2
                if not confirmed and ((shrunk and jump <= allowed) or across):
                    rebuilt = self._continue(det, "length_drop", ts)
                    if rebuilt is not None:
                        return rebuilt
                if not confirmed:
                    self._pending, self._pending_frame = state, self._frame
                    return Observation(None, f"temporal_jump:{jump}" if jump > allowed else "length_drop",
                                       labels)
                reason = "ok:recovered"
        self._last, self._last_frame, self._last_ts = state, self._frame, ts
        self._pending = None
        self._food_hint = set(det.food)
        return Observation(state, reason, labels)


    # ------------------------------------------------------------------ v5 body continuity
    CONTINUITY_REASONS = ("length_drop", "snake_snap", "snake_ambiguous", "unexplained_sprite",
                          "orphan_body_ring", "food_conflict", "food_off_grid", "too_many_food")

    def _continue(self, det: FlowDetection | None, reason: str, ts: float) -> Observation | None:
        """Observation rebuilt from the previous state and this frame's head and rings, or None."""
        cfg = self.config
        last = self._last
        if (not cfg.continuity or det is None or det.head is None or last is None or not last.snake
                or not reason.startswith(self.CONTINUITY_REASONS) or self._frame - self._last_frame > 4):
            return None
        if reason.startswith("unexplained_sprite") and det.cyan_excess > cfg.continuity_max_excess:
            return None
        built = rebuild_snake(det, last, cfg)
        if built is None:
            return None
        snake, food, obstacles, direction, progress = built
        if cfg.continuity_union:
            obstacles = sorted(set(obstacles) | (set(last.snake) - set(snake)))
            food = [c for c in food if c not in obstacles]
        state = GameState(width=last.width, height=last.height, snake=snake, food=frozenset(food),
                          obstacles=frozenset(obstacles), direction=direction, wrap=last.wrap,
                          confidence=1.0, timestamp=ts)
        det2 = replace(det, snake=snake, food=tuple(food), obstacles=tuple(obstacles), direction=direction,
                       head_direction=direction, progress=progress)
        self.last_detection = det2
        self._last, self._last_frame, self._last_ts = state, self._frame, ts
        self._pending = None
        self._food_hint = set(food)
        self.continued = getattr(self, "continued", 0) + 1
        return Observation(state, "ok:continuity", labels_for(det2, last.width, last.height))


def rebuild_snake(det: FlowDetection, last: GameState, cfg: IQOSFlowConfig):
    """Body continuity: the body follows the head's path, so the new snake is the head's new cell(s) plus the
    previous body (one segment longer when the head reached the previous food). Accepted only when the rings
    seen in this frame cover the rebuilt body. Returns (snake, food, obstacles, direction, progress) or None."""
    W, H = last.width, last.height
    hu, hv = det.head.u, det.head.v
    h = (int(round(hu)), int(round(hv)))
    if not (0 <= h[0] < W and 0 <= h[1] < H):
        return None
    old = tuple(last.snake)
    h0 = old[0]

    def gap(a, b):
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        if cfg.continuity_wrap:
            dx, dy = min(dx, W - dx), min(dy, H - dy)
        return dx + dy

    dist = gap(h, h0)
    new_cells: list[Cell] = []
    if dist == 0:
        new_cells = []
    elif dist == 1:
        new_cells = [h]
    elif dist == 2:
        dx, dy = last.direction.delta if last.direction is not None else (0, 0)
        wrapc = (lambda c: (c[0] % W, c[1] % H)) if cfg.continuity_wrap else (lambda c: c)
        straight = wrapc((h0[0] + dx, h0[1] + dy))
        mids = [m for m in (wrapc(c) for c in ((h0[0] + 1, h0[1]), (h0[0] - 1, h0[1]), (h0[0], h0[1] + 1),
                                               (h0[0], h0[1] - 1)))
                if 0 <= m[0] < W and 0 <= m[1] < H and gap(m, h) == 1]
        if straight in mids:
            mid = straight
        elif len(mids) == 1:
            mid = mids[0]
        else:
            return None
        new_cells = [h, mid]
    else:
        return None
    grow = sum(1 for c in new_cells if c in last.food)
    keep = len(old) - len(new_cells) + grow
    body = tuple(new_cells) + old[:max(0, keep)] if new_cells else old
    if len(set(body)) != len(body):
        return None
    rings = det.rings

    def ring_at(c, tol=cfg.continuity_ring_tol):
        return any(abs(rg.u - c[0]) <= tol and abs(rg.v - c[1]) <= tol for rg in rings)

    check = body[1:-1] if len(body) > 2 else body[1:]
    if new_cells and abs(h[0] - h0[0]) + abs(h[1] - h0[1]) != dist:
        check = check[1:]       # crossed an edge: the neck is drawn half off the board
    if check:
        covered = sum(1 for c in check if ring_at(c))
        if covered < cfg.continuity_cover * len(check):
            return None
    # rings beyond the rebuilt tail that continue it: growth the previous frame missed
    used = set(body)
    leftovers = [rg for rg in rings if not any(abs(rg.u - c[0]) <= 0.45 and abs(rg.v - c[1]) <= 0.45 for c in used)]
    lo_cells = {}
    for rg in leftovers:
        lo_cells.setdefault(_cell(rg), rg)
    body = list(body)
    while True:
        t = body[-1]
        nxt = [c for c in lo_cells if c not in used and abs(c[0] - t[0]) + abs(c[1] - t[1]) == 1
               and not _is_upright(lo_cells[c], cfg)]
        if len(nxt) != 1:
            break
        body.append(nxt[0])
        used.add(nxt[0])
    food, stray = [], []
    for c, rg in lo_cells.items():
        if c in used or not (0 <= c[0] < W and 0 <= c[1] < H):
            continue
        if _is_upright(rg, cfg) and math.hypot(rg.u - c[0], rg.v - c[1]) <= cfg.food_off_grid:
            food.append(c)
        else:
            stray.append(c)
    if cfg.coil_food and food:
        # v9: in a coil, body rings heading up look like food. A food ring that was not food before and has two or
        # more ringed/body neighbours is a body ring; while the previous food is still there, nothing else is food.
        ringed = set(used) | set(lo_cells)
        still = [c for c in food if c in last.food]
        fresh = []
        for c in food:
            if c in last.food:
                continue
            n_occ = sum(1 for d in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (c[0] + d[0], c[1] + d[1]) in ringed)
            if still or n_occ >= 2:
                stray.append(c)
            else:
                fresh.append(c)
        food = still + fresh
    if len(food) > cfg.max_food:
        keep_f = [c for c in food if c in last.food][:cfg.max_food] or food[:cfg.max_food]
        stray += [c for c in food if c not in keep_f]
        food = keep_f
    items = [tuple(c) for c, _k in (det.items or ())]
    obstacles = sorted((set(stray) | set(items)) - used)
    if len(body) > 1:
        dx, dy = body[0][0] - body[1][0], body[0][1] - body[1][1]
        if cfg.continuity_wrap:                     # across an edge: -20 -> +1 etc.
            dx = dx - W if dx > 1 else (dx + W if dx < -1 else dx)
            dy = dy - H if dy > 1 else (dy + H if dy < -1 else dy)
        direction = next((d for d in Direction if d.delta == (dx, dy)), last.direction)
    else:
        direction = last.direction
    ddx, ddy = direction.delta if direction is not None else (0, 0)
    progress = (hu - h[0]) * ddx + (hv - h[1]) * ddy
    return tuple(body), food, obstacles, direction, float(progress)


# --------------------------------------------------------------------------- calibration

def _grid_hypotheses(values: Sequence[float], extent: float, counts: Iterable[int]) -> list[dict[str, float]]:
    """RMS distance (px) of static sprite coordinates to the cell centres of
    ``extent / n`` lattices anchored at the inner board edge, per ``n``."""
    vals = np.asarray(values, dtype=float)
    out = []
    for n in counts:
        p = extent / n
        k = np.clip(np.round(vals / p - 0.5), 0, n - 1)
        res = vals - (k + 0.5) * p
        out.append({"n": int(n), "pitch_px": round(p, 3), "rms_px": round(float(np.sqrt((res ** 2).mean())), 3),
                    "rms_cells": round(float(np.sqrt((res ** 2).mean()) / p), 4)})
    return out


def calibrate(frames: Sequence[tuple[str, Any]], cfg: IQOSFlowConfig | None = None) -> dict[str, Any]:
    """Collect grid evidence from recorded frames.

    Only *static* coordinates are compared with grid hypotheses: food and
    unknown sprites (both axes) and the lane coordinate of straight snake
    chains (x of a vertical chain, y of a horizontal one).  The moving axis is
    tweened and therefore not grid aligned; instead the spacing of consecutive
    segments on a straight chain gives an independent pitch estimate.
    """
    cfg = cfg or IQOSFlowConfig()
    xs_rel: list[float] = []
    ys_rel: list[float] = []
    spacing_x: list[float] = []
    spacing_y: list[float] = []
    inner: list[tuple[int, int]] = []
    head_core: list[float] = []
    hole: list[float] = []
    ring_strength: list[float] = []
    head_strength: list[float] = []
    excess: list[float] = []
    per_frame: list[dict[str, Any]] = []
    for name, rgb in frames:
        entry: dict[str, Any] = {"frame": name}
        per_frame.append(entry)
        try:
            det = detect(rgb, cfg)
        except FlowError as exc:
            entry["reason"] = exc.reason
            continue
        x0, y0, x1, y1 = det.roi
        p2 = det.pitch[0] * det.pitch[1]
        inner.append((x1 - x0, y1 - y0))
        entry["inner_roi_px"] = list(det.roi)
        excess.append(det.cyan_excess)
        if det.head is not None:
            head_core.append(det.head.area / p2)
            head_strength.append(det.head.strength)
        for r in det.rings:
            hole.append(r.area / p2)
            ring_strength.append(r.strength)
        try:
            full = assemble(det, cfg)
        except FlowError as exc:
            entry["reason"] = exc.reason
            continue
        entry.update({
            "snake": [list(c) for c in full.snake], "food": [list(c) for c in full.food],
            "obstacles": [list(c) for c in full.obstacles],
            "direction": full.direction.value if full.direction else None,
            "head_px": [round(full.snake_sprites[0].x, 1), round(full.snake_sprites[0].y, 1)],
            "head_uv": [round(full.snake_sprites[0].u, 3), round(full.snake_sprites[0].v, 3)],
            "progress": round(full.progress, 3),
        })
        for s in [*full.food_sprites, *det.unknown]:
            xs_rel.append(s.x - x0)
            ys_rel.append(s.y - y0)
        sp = full.snake_sprites
        if len(sp) >= 2:
            if max(s.x for s in sp) - min(s.x for s in sp) < 0.1 * det.pitch[0]:
                xs_rel.extend(s.x - x0 for s in sp)
                spacing_y.extend(abs(a.y - b.y) for a, b in zip(sp, sp[1:]))
            if max(s.y for s in sp) - min(s.y for s in sp) < 0.1 * det.pitch[1]:
                ys_rel.extend(s.y - y0 for s in sp)
                spacing_x.extend(abs(a.x - b.x) for a, b in zip(sp, sp[1:]))

    out: dict[str, Any] = {}
    if inner:
        iw = float(np.median([s[0] for s in inner]))
        ih = float(np.median([s[1] for s in inner]))
        out["inner_size_px"] = [iw, ih]
        out["inner_aspect"] = round(iw / ih, 4)
        if xs_rel and ys_rel:
            out["static_evidence"] = {"n_x": len(xs_rel), "n_y": len(ys_rel),
                                      "x_cells": sorted({round(v / (iw / cfg.cols) - 0.5, 2) for v in xs_rel}),
                                      "y_cells": sorted({round(v / (ih / cfg.rows) - 0.5, 2) for v in ys_rel})}
            out["cols_hypotheses"] = _grid_hypotheses(xs_rel, iw, range(18, 25))
            out["rows_hypotheses"] = _grid_hypotheses(ys_rel, ih, range(12, 17))
        if spacing_x or spacing_y:
            sx = float(np.median(spacing_x)) if spacing_x else None
            sy = float(np.median(spacing_y)) if spacing_y else None
            out["segment_spacing_px"] = {"x": sx, "y": sy, "n_x": len(spacing_x), "n_y": len(spacing_y),
                                         "cols_from_spacing": round(iw / sx, 3) if sx else None,
                                         "rows_from_spacing": round(ih / sy, 3) if sy else None}

    def rng(v: list[float]) -> list[float] | None:
        return [round(min(v), 4), round(max(v), 4)] if v else None

    out["sprite_stats_pitch_units"] = {
        "head_core_area": rng(head_core), "ring_hole_area": rng(hole),
        "head_orientation_strength": rng(head_strength), "ring_orientation_strength": rng(ring_strength),
        "cyan_excess": rng(excess),
    }
    out["frames"] = per_frame
    return out


def _load_rgb(path: str | Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m arena_bot.iqos_flow recognize|calibrate FILES...`` (offline, read-only)."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m arena_bot.iqos_flow")
    ap.add_argument("command", choices=("recognize", "calibrate"))
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", help="write calibration JSON here")
    args = ap.parse_args(argv)
    cfg = IQOSFlowConfig()
    if args.command == "recognize":
        for f in args.files:          # stateless per file (no temporal checks)
            try:
                d = recognize(_load_rgb(f), cfg)
            except FlowError as exc:
                print(f"{f}: {exc.reason}")
                continue
            print(f"{f}: ok snake={list(d.snake)} food={list(d.food)} obstacles={list(d.obstacles)} "
                  f"dir={d.direction.value if d.direction else None} progress={d.progress:+.2f}")
        return 0
    data = calibrate([(Path(f).name, _load_rgb(f)) for f in args.files], cfg)
    text = json.dumps(data, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    else:
        print(text)
    return 0


__all__ = [
    "CALIBRATED_COLS", "CALIBRATED_ROWS", "FlowDetection", "FlowError", "IQOSFlowConfig",
    "IQOSFlowTracker", "LOGICAL_BOARD_ROI", "Sprite", "assemble", "calibrate", "cardinal_from_angle",
    "detect", "label_components", "labels_for", "locate_board", "recognize",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


# --------------------------------------------------------------------------- flow-v1: adaptive board geometry
# flow-v1 (2026-12-09): the IQOS CLUB app renders the Flow board with another aspect than Chrome did on
# 2026-12-02. Measured read-only from the CLUB window (tutorial preview on the Flow intro page, 1x capture):
# inner playfield 347 x 284 logical px, background (101, 101, 98), segment pitch ~16.5 px -> 21 x 17 cells.
# Chrome: 21 x 14, background (114, 113, 112). Both have 21 columns and
# square cells, so the adaptive tracker keeps the calibrated recogniser and only re-derives the background colour,
# the inner aspect and rows = round(cols * h / w) when the calibrated geometry does not find the board.
ADAPTIVE_COLS = (21,)          # column counts tried (square cells required)
ADAPT_SQUARE_TOL = 0.06        # |pitch_x - pitch_y| / pitch must stay below this


def estimate_geometry(rgb: Any, cols_options: Sequence[int] = ADAPTIVE_COLS) -> dict[str, Any] | None:
    """Background colour, inner rectangle and grid of a fully visible flat-gray board, else None."""
    a = _as_rgb_u8(rgb).astype(np.int16)
    lo, hi = a.min(-1), a.max(-1)
    gray = (hi - lo < 8) & (lo >= 70) & (hi <= 165)
    if gray.mean() < 0.10:
        return None
    vals = a[gray]
    bgc = tuple(int(v) for v in np.median(vals, axis=0))
    bg = np.abs(a - np.asarray(bgc, dtype=np.int16)).max(-1) <= 12
    ys = _span(bg.mean(1), 0.25)
    if ys is None:
        return None
    xs = _span(bg[ys[0]:ys[1]].mean(0), 0.25)
    if xs is None:
        return None
    (x0, x1), (y0, y1) = xs, ys
    h, w = a.shape[:2]
    if x0 == 0 or y0 == 0 or x1 == w or y1 == h:
        return None                      # cut board: never guess the grid from a partial rectangle
    bw, bh = x1 - x0, y1 - y0
    best = None
    for cols in cols_options:
        rows = int(round(cols * bh / bw))
        if rows < 4:
            continue
        px, py = bw / cols, bh / rows
        err = abs(px - py) / ((px + py) / 2)
        if err <= ADAPT_SQUARE_TOL and (best is None or err < best[0]):
            best = (err, cols, rows)
    if best is None:
        return None
    pitch = (bw / best[1] + bh / best[2]) / 2
    # rounded border corner: inset of the first background pixel on the top/bottom rows of the rectangle
    insets = []
    for yy in (y0, y1 - 1):
        row = np.nonzero(bg[yy, x0:x1])[0]
        if len(row):
            insets += [int(row[0]), int(bw - 1 - row[-1])]
    radius = max(insets) if insets else 0.42 * pitch
    return {"background": bgc, "rect": (x0, y0, x1, y1), "cols": best[1], "rows": best[2],
            "inner_aspect": bw / bh, "square_err": round(best[0], 4),
            "corner_radius_frac": round(max(0.42, 1.2 * radius / pitch), 3)}


class AdaptiveFlowTracker(IQOSFlowTracker):
    """``IQOSFlowTracker`` that re-derives background/aspect/rows when the calibrated geometry fails.

    Same recogniser, same fail-closed policy. A geometry change (other rows/background) is adopted only from a
    fully visible board and resets the temporal history (a different grid is a different board)."""

    BOARD_FAILS = ("board_not_found", "board_aspect", "board_cut_off", "board_too_small")

    def __init__(self, config: IQOSFlowConfig | None = None) -> None:
        super().__init__(config)
        self.base_config = self.config
        self.geometry: dict[str, Any] | None = None     # last adopted estimate (None = calibrated defaults)
        self.adaptations = 0

    def observe(self, rgb: np.ndarray, timestamp: float | None = None) -> Observation:
        obs = super().observe(rgb, timestamp)
        if obs.state is not None or not str(obs.reason).startswith(self.BOARD_FAILS):
            return obs
        try:
            geo = estimate_geometry(rgb)
        except Exception:
            geo = None
        if geo is None:
            return obs
        cfg = self.config
        if ((geo["cols"], geo["rows"]) == (cfg.cols, cfg.rows) and tuple(geo["background"]) == tuple(cfg.background)
                and abs(geo["corner_radius_frac"] - cfg.corner_radius_frac) < 0.05):
            return obs
        self.config = replace(self.base_config, cols=geo["cols"], rows=geo["rows"],
                              background=tuple(geo["background"]), inner_aspect=float(geo["inner_aspect"]),
                              pitch_frac=(1.0 / geo["cols"], 1.0 / geo["rows"]),
                              corner_radius_frac=float(geo["corner_radius_frac"]))
        self.geometry = geo
        self.adaptations += 1

        super().reset()
        return super().observe(rgb, timestamp)
