"""Configurable computer-vision recognizer for grid-based Snake boards.

Input is an RGB screenshot (``H x W x 3`` ndarray, RGBA accepted) that has
already been cropped to exactly the playfield.  The board is split into a
``cols x rows`` grid; only a central patch of every cell is sampled so that
grid lines, rounded corners and resampling blur at cell borders are ignored.
Every sampled pixel is assigned to the nearest palette colour (Euclidean RGB
distance, rejected when farther than ``tolerance``) and a cell is labelled by
majority vote.  No DOM, network or game-internal state is used.

Calibration status: the default palette and the 20x20 grid match the *local
fixture* only.  They have NOT been calibrated against IQOS Maze/Flow or any
other real game; real screenshots will need their own ``VisionConfig``.

Conservative policy: if a frame is uncertain (unknown cells, missing or
duplicated head, disconnected/branching body, ambiguous body order, or an
implausible temporal jump) ``observe`` returns ``Observation(state=None,
reason=...)`` instead of guessing.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np

from .model import Cell, Direction, GameState

LABEL_UNKNOWN = -1
LABEL_BACKGROUND = 0
LABEL_WALL = 1
LABEL_FOOD = 2
LABEL_BODY = 3
LABEL_HEAD = 4

_CLASS_BY_KEY: dict[str, int] = {
    "background": LABEL_BACKGROUND,
    "wall": LABEL_WALL,
    "food": LABEL_FOOD,
    "body": LABEL_BODY,
    "head": LABEL_HEAD,
}
LABEL_NAMES: dict[int, str] = {LABEL_UNKNOWN: "unknown", **{v: k for k, v in _CLASS_BY_KEY.items()}}
_N_CLASSES = len(_CLASS_BY_KEY)
_REQUIRED_KEYS = ("head", "body", "background")
_MIN_CELL_PX = 2


def default_palette() -> dict[str, list[int]]:
    """Palette of the local fixture (not a calibrated real-game palette)."""
    return {
        "head": [0xFF, 0xF3, 0xBF],
        "body": [0x42, 0xD4, 0xC6],
        "food": [0xFF, 0x66, 0x88],
        "wall": [0x59, 0x64, 0x78],
        "background": [0x17, 0x21, 0x2F],
    }


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def _parse_one(key: str, value: Any) -> tuple[float, float, float]:
    if isinstance(value, str):
        text = value.strip().lstrip("#")
        if len(text) != 6:
            raise ValueError(f"palette[{key!r}]: bad hex colour {value!r}")
        try:
            return tuple(float(int(text[i:i + 2], 16)) for i in (0, 2, 4))  # type: ignore[return-value]
        except ValueError:
            raise ValueError(f"palette[{key!r}]: bad hex colour {value!r}") from None
    seq = list(value)
    if len(seq) != 3 or not all(_is_number(v) for v in seq):
        raise ValueError(f"palette[{key!r}]: expected [r, g, b], got {value!r}")
    if not all(0 <= float(v) <= 255 for v in seq):
        raise ValueError(f"palette[{key!r}]: channels must be in 0..255, got {value!r}")
    return float(seq[0]), float(seq[1]), float(seq[2])


def _parse_colors(key: str, value: Any) -> list[tuple[float, float, float]]:
    """Accept ``[r,g,b]``, ``"#rrggbb"`` or a list of either (several shades per class)."""
    if isinstance(value, str):
        return [_parse_one(key, value)]
    try:
        seq = list(value)
    except TypeError:
        raise ValueError(f"palette[{key!r}]: unsupported colour {value!r}") from None
    if not seq:
        raise ValueError(f"palette[{key!r}]: empty colour list")
    if len(seq) == 3 and all(_is_number(v) for v in seq):
        return [_parse_one(key, seq)]
    return [_parse_one(key, item) for item in seq]


@dataclass
class VisionConfig:
    """Recognizer settings.

    ``palette`` maps ``head``/``body``/``background`` (required) and
    ``food``/``wall`` (optional) to a colour or list of colours.
    Extra knobs (all optional):

    * ``patch_fraction``: side of the sampled centre patch relative to a cell.
    * ``min_agreement``: share of patch pixels that must agree on one class.
    * ``max_samples_per_axis``: cap on sampled pixels per patch axis.
    * ``max_uncertain_cells``: unknown cells tolerated (they become obstacles).
    * ``max_head_step``: max head displacement (cells) per observed frame;
      it scales with the number of frames since the reference state.
    * ``stale_after``: seconds after which history is dropped (None = never).
    * ``search_budget``: node budget for the snake-order search.
    """

    cols: int = 20
    rows: int = 20
    palette: dict[str, list[int]] = field(default_factory=default_palette)
    tolerance: float = 65.0
    wrap: bool = False
    patch_fraction: float = 0.5
    min_agreement: float = 0.6
    max_samples_per_axis: int = 9
    max_uncertain_cells: int = 0
    max_head_step: int = 1
    stale_after: float | None = 2.0
    search_budget: int = 20_000

    def __post_init__(self) -> None:
        if int(self.cols) < 2 or int(self.rows) < 2:
            raise ValueError("cols and rows must be >= 2")
        self.cols, self.rows = int(self.cols), int(self.rows)
        if not self.tolerance > 0:
            raise ValueError("tolerance must be > 0")
        if not 0 < self.patch_fraction <= 1:
            raise ValueError("patch_fraction must be in (0, 1]")
        if not 0.5 < self.min_agreement <= 1:
            raise ValueError("min_agreement must be in (0.5, 1]")
        if self.max_samples_per_axis < 1 or self.max_head_step < 1 or self.search_budget < 1:
            raise ValueError("max_samples_per_axis, max_head_step and search_budget must be >= 1")
        if self.max_uncertain_cells < 0:
            raise ValueError("max_uncertain_cells must be >= 0")
        if self.stale_after is not None and self.stale_after <= 0:
            raise ValueError("stale_after must be > 0 or None")
        if not isinstance(self.palette, Mapping):
            raise ValueError("palette must be a mapping")
        unknown = set(self.palette) - set(_CLASS_BY_KEY)
        if unknown:
            raise ValueError(f"unknown palette keys {sorted(unknown)}; allowed: {sorted(_CLASS_BY_KEY)}")
        missing = [k for k in _REQUIRED_KEYS if k not in self.palette]
        if missing:
            raise ValueError(f"palette is missing required keys {missing}")
        self.palette_arrays()  # validate colours eagerly

    def palette_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(colors[K,3] float32, class_ids[K] int)``."""
        colors: list[tuple[float, float, float]] = []
        classes: list[int] = []
        for key, value in self.palette.items():
            for c in _parse_colors(key, value):
                colors.append(c)
                classes.append(_CLASS_BY_KEY[key])
        return np.asarray(colors, dtype=np.float32), np.asarray(classes, dtype=np.int64)


@dataclass(frozen=True, eq=False)
class Observation:
    """Result of one frame. ``labels`` is indexed ``[row, col]``."""

    state: GameState | None
    reason: str
    labels: np.ndarray | None = None

    @property
    def ok(self) -> bool:
        return self.state is not None


# --------------------------------------------------------------------------- image -> labels

def _as_rgb(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"expected HxWx3 RGB array, got shape {arr.shape}")
    arr = arr[..., :3]
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("image contains non-finite values")
        out = arr.astype(np.float32)
        if out.size and float(out.max()) <= 1.0:
            out = out * 255.0
        return out
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float32)
    raise ValueError(f"unsupported image dtype {arr.dtype}")


def _sample_coords(size: int, n: int, fraction: float, max_samples: int) -> np.ndarray:
    """Pixel indices (n, k) sampling the centre patch of each of ``n`` cells."""
    edges = np.linspace(0.0, float(size), n + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    span = (size / n) * fraction
    k = int(max(1, min(max_samples, round(span))))
    rel = ((np.arange(k) + 0.5) / k - 0.5) * span
    coords = np.floor(centers[:, None] + rel[None, :]).astype(np.int64)
    return np.clip(coords, 0, size - 1)


def classify_cells(rgb: Any, config: VisionConfig,
                   palette: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Label every cell. Returns ``(labels[rows, cols] int8, agreement[rows, cols])``.

    Raises ``ValueError`` for malformed or too-small images.
    """
    img = _as_rgb(rgb)
    h, w = img.shape[:2]
    if h < config.rows * _MIN_CELL_PX or w < config.cols * _MIN_CELL_PX:
        raise ValueError(f"image {w}x{h} too small for {config.cols}x{config.rows} grid")
    colors, classes = palette if palette is not None else config.palette_arrays()
    ys = _sample_coords(h, config.rows, config.patch_fraction, config.max_samples_per_axis)
    xs = _sample_coords(w, config.cols, config.patch_fraction, config.max_samples_per_axis)
    samples = img[ys[:, None, :, None], xs[None, :, None, :]]          # rows, cols, ky, kx, 3
    dist = np.sqrt(((samples[..., None, :] - colors) ** 2).sum(-1))      # ..., K
    nearest = dist.argmin(-1)
    min_dist = np.take_along_axis(dist, nearest[..., None], -1)[..., 0]
    pix = np.where(min_dist <= config.tolerance, classes[nearest], LABEL_UNKNOWN)
    flat = pix.reshape(config.rows, config.cols, -1)
    counts = np.stack([(flat == c).sum(-1) for c in range(_N_CLASSES)], axis=-1)
    agreement = counts.max(-1) / flat.shape[-1]
    labels = np.where(agreement >= config.min_agreement, counts.argmax(-1), LABEL_UNKNOWN).astype(np.int8)
    return labels, agreement.astype(np.float32)


# --------------------------------------------------------------------------- grid geometry

def _neighbors(cell: Cell, cols: int, rows: int, wrap: bool) -> list[Cell]:
    x, y = cell
    out: list[Cell] = []
    for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
        nx, ny = x + dx, y + dy
        if wrap:
            nx, ny = nx % cols, ny % rows
        elif not (0 <= nx < cols and 0 <= ny < rows):
            continue
        n = (nx, ny)
        if n != cell and n not in out:
            out.append(n)
    return out


def _axis_delta(d: int, size: int, wrap: bool) -> int:
    if wrap and size > 2:
        d %= size
        if d > size // 2:
            d -= size
    return d


def _distance(a: Cell, b: Cell, cols: int, rows: int, wrap: bool) -> int:
    return abs(_axis_delta(b[0] - a[0], cols, wrap)) + abs(_axis_delta(b[1] - a[1], rows, wrap))


_DIR_BY_DELTA = {d.delta: d for d in Direction}


def _step_direction(a: Cell, b: Cell, cols: int, rows: int, wrap: bool) -> Direction | None:
    """Direction of a single step from ``a`` to ``b`` (None if not adjacent)."""
    delta = (_axis_delta(b[0] - a[0], cols, wrap), _axis_delta(b[1] - a[1], rows, wrap))
    return _DIR_BY_DELTA.get(delta)


def _connected(start: Cell, nodes: frozenset[Cell], adj: Mapping[Cell, Sequence[Cell]]) -> bool:
    seen = {start}
    queue = deque([start])
    while queue:
        for v in adj[queue.popleft()]:
            if v not in seen:
                seen.add(v)
                queue.append(v)
    return len(seen) == len(nodes)


def _hamiltonian_paths(start: Cell, nodes: frozenset[Cell] | set[Cell],
                       adj: Mapping[Cell, Sequence[Cell]], *,
                       end_ok: Callable[[Cell], bool] | None = None,
                       limit: int = 2, budget: int = 20_000) -> tuple[list[tuple[Cell, ...]], bool]:
    """Bounded DFS for paths from ``start`` visiting every node exactly once.

    Returns ``(paths, exhausted)``; at most ``limit`` paths, ``exhausted`` is True
    when the budget ran out before the search space was covered.
    """
    n = len(nodes)
    if start not in nodes:
        return [], False
    if n == 1:
        return ([(start,)] if end_ok is None or end_ok(start) else []), False
    visited = {start}
    path = [start]

    def free(u: Cell) -> int:
        return sum(1 for v in adj[u] if v not in visited)

    def ordered(c: Cell):
        cand = [v for v in adj[c] if v not in visited]
        cand.sort(key=free)  # Warnsdorff: most constrained first
        return iter(cand)

    def dead(c: Cell, prev: Cell) -> bool:
        remaining = n - len(path)
        near_c = adj[c]
        for u in {*near_c, *adj[prev]}:
            if u in visited:
                continue
            if free(u) == 0 and not (remaining == 1 and u in near_c):
                return True
        return False

    solutions: list[tuple[Cell, ...]] = []
    stack = [ordered(start)]
    expansions = 0
    while stack:
        nxt = next(stack[-1], None)
        if nxt is None:
            stack.pop()
            visited.discard(path.pop())
            continue
        expansions += 1
        if expansions > budget:
            return solutions, True
        visited.add(nxt)
        path.append(nxt)
        if len(path) == n:
            if end_ok is None or end_ok(nxt):
                solutions.append(tuple(path))
                if len(solutions) >= limit:
                    return solutions, False
            visited.discard(path.pop())
            continue
        if dead(nxt, path[-2]):
            visited.discard(path.pop())
            continue
        stack.append(ordered(nxt))
    return solutions, False


# --------------------------------------------------------------------------- tracker

class VisionTracker:
    """Turns successive board screenshots into validated ``GameState`` objects.

    Head-first body order is taken from temporal tracking when a recent accepted
    state explains the frame (``reason == "ok:tracked"``); otherwise a bounded
    search must find exactly one head-first path through all snake cells
    (``"ok"``).  A head displacement larger than ``max_head_step`` per elapsed
    frame is rejected as ``temporal_jump`` until a following frame confirms the
    new position (``"ok:recovered"``).  Rejected frames never modify history.
    """

    def __init__(self, config: VisionConfig | None = None) -> None:
        self.config = config or VisionConfig()
        self._palette = self.config.palette_arrays()
        self.reset()

    def reset(self) -> None:
        self._frame = 0
        self._last: GameState | None = None
        self._last_frame = 0
        self._last_ts = 0.0
        self._pending: GameState | None = None
        self._pending_frame = 0
        self._pending_ts = 0.0

    @property
    def last_state(self) -> GameState | None:
        return self._last

    def observe(self, rgb: np.ndarray, timestamp: float | None = None) -> Observation:
        self._frame += 1
        ts = time.monotonic() if timestamp is None else float(timestamp)
        obs = self._process(rgb, ts)
        if obs.state is not None:
            self._last, self._last_frame, self._last_ts = obs.state, self._frame, ts
            self._pending = None
        return obs

    # ------------------------------------------------------------------ internals

    def _expire(self, ts: float) -> None:
        limit = self.config.stale_after
        if limit is None:
            return
        if self._last is not None and (ts - self._last_ts > limit or ts < self._last_ts):
            self._last = None
        if self._pending is not None and (ts - self._pending_ts > limit or ts < self._pending_ts):
            self._pending = None

    def _near(self, ref: GameState | None, ref_frame: int, head: Cell, length: int) -> bool:
        if ref is None:
            return False
        cfg = self.config
        allowed = cfg.max_head_step * max(1, self._frame - ref_frame)
        return (_distance(ref.snake[0], head, cfg.cols, cfg.rows, cfg.wrap) <= allowed
                and length >= len(ref.snake))

    def _temporal(self, ref: GameState, ref_frame: int, head: Cell, cells: frozenset[Cell],
                  adj: Mapping[Cell, Sequence[Cell]]) -> list[tuple[Cell, ...]]:
        """Snakes of the form ``new_front + ref.snake[:keep]`` consistent with ``cells``."""
        prev = ref.snake
        n = len(cells)
        max_shift = self.config.max_head_step * max(1, self._frame - ref_frame)
        found: list[tuple[Cell, ...]] = []
        for k in range(0, max_shift + 1):
            keep = n - k
            if keep < 1 or keep > len(prev):
                continue
            rest = prev[:keep]
            rest_set = set(rest)
            if len(rest_set) != keep or not rest_set <= cells:
                continue
            if k == 0:
                if rest[0] == head:
                    found.append(tuple(rest))
                continue
            front = cells - rest_set
            if len(front) != k or head not in front:
                continue
            anchor = rest[0]
            sub = {c: tuple(v for v in adj[c] if v in front) for c in front}
            paths, exhausted = _hamiltonian_paths(
                head, front, sub, end_ok=lambda c: anchor in adj[c], limit=2,
                budget=self.config.search_budget)
            if len(paths) == 1 and not exhausted:
                found.append(paths[0] + tuple(rest))
        return list(dict.fromkeys(found))

    def _process(self, rgb: np.ndarray, ts: float) -> Observation:
        cfg = self.config
        try:
            labels, agreement = classify_cells(rgb, cfg, self._palette)
        except ValueError as exc:
            return Observation(None, f"invalid_image: {exc}")

        unknown = [(int(c), int(r)) for r, c in zip(*np.nonzero(labels == LABEL_UNKNOWN))]
        if len(unknown) > cfg.max_uncertain_cells:
            return Observation(None, f"uncertain_cells:{len(unknown)}", labels)
        heads = [(int(c), int(r)) for r, c in zip(*np.nonzero(labels == LABEL_HEAD))]
        if not heads:
            return Observation(None, "missing_head", labels)
        if len(heads) > 1:
            return Observation(None, f"ambiguous_head:{len(heads)}", labels)
        head = heads[0]
        body = [(int(c), int(r)) for r, c in zip(*np.nonzero(labels == LABEL_BODY))]
        cells = frozenset([head, *body])
        adj = {c: tuple(v for v in _neighbors(c, cfg.cols, cfg.rows, cfg.wrap) if v in cells)
               for c in cells}
        if not _connected(head, cells, adj):
            return Observation(None, "snake_disconnected", labels)
        if len(cells) > 1 and sum(1 for c in cells if c != head and len(adj[c]) == 1) > 1:
            return Observation(None, "snake_branching", labels)

        self._expire(ts)
        ref: GameState | None = None
        ref_frame = 0
        recovered = False
        if self._near(self._last, self._last_frame, head, len(cells)):
            ref, ref_frame = self._last, self._last_frame
        elif self._near(self._pending, self._pending_frame, head, len(cells)):
            ref, ref_frame, recovered = self._pending, self._pending_frame, True

        snake: tuple[Cell, ...] | None = None
        tracked = False
        if ref is not None:
            candidates = self._temporal(ref, ref_frame, head, cells, adj)
            if len(candidates) == 1:
                snake, tracked = candidates[0], True
        if snake is None:
            paths, exhausted = _hamiltonian_paths(head, cells, adj, limit=2, budget=cfg.search_budget)
            if len(paths) > 1:
                return Observation(None, "snake_ambiguous", labels)
            if exhausted:
                return Observation(None, "snake_search_budget", labels)
            if not paths:
                return Observation(None, "snake_no_path", labels)
            snake = paths[0]

        direction, dir_conf = self._direction(snake, ref)
        food = frozenset((int(c), int(r)) for r, c in zip(*np.nonzero(labels == LABEL_FOOD)))
        walls = {(int(c), int(r)) for r, c in zip(*np.nonzero(labels == LABEL_WALL))}
        state = GameState(
            width=cfg.cols, height=cfg.rows, snake=snake, food=food,
            obstacles=frozenset(walls | set(unknown)), direction=direction, wrap=cfg.wrap,
            confidence=float(np.clip(agreement.min(), 0.0, 1.0)) * dir_conf, timestamp=ts)

        if self._last is not None and ref is not self._last and not recovered:
            dist = _distance(self._last.snake[0], head, cfg.cols, cfg.rows, cfg.wrap)
            self._pending, self._pending_frame, self._pending_ts = state, self._frame, ts
            return Observation(None, f"temporal_jump:{dist}", labels)
        if recovered:
            return Observation(state, "ok:recovered", labels)
        return Observation(state, "ok:tracked" if tracked else "ok", labels)

    def _direction(self, snake: tuple[Cell, ...], ref: GameState | None) -> tuple[Direction, float]:
        cfg = self.config
        if len(snake) >= 2:
            d = _step_direction(snake[1], snake[0], cfg.cols, cfg.rows, cfg.wrap)
            if d is not None:
                return d, 1.0
        if ref is not None:
            d = _step_direction(ref.snake[0], snake[0], cfg.cols, cfg.rows, cfg.wrap)
            return (d if d is not None else ref.direction), 1.0
        if self._last is not None:
            return self._last.direction, 1.0
        return Direction.RIGHT, 0.5  # unknown: default, flagged via lower confidence


__all__ = [
    "LABEL_BACKGROUND", "LABEL_BODY", "LABEL_FOOD", "LABEL_HEAD", "LABEL_NAMES", "LABEL_UNKNOWN",
    "LABEL_WALL", "Observation", "VisionConfig", "VisionTracker", "classify_cells", "default_palette",
]
