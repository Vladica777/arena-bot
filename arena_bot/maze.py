"""Pac-Man-style maze core: pixel recognizer, pellet/enemy-aware planner and a
deterministic local fixture.

Everything here works on our own rendered frames. Nothing talks to a website,
reads game internals or sends input anywhere; it is not calibrated for, or a
copy of, any real game. The planner uses a conservative worst-case model of
enemy movement and is a heuristic: it can still be caught.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import random
import time
from typing import Any, Iterable, Mapping

import numpy as np
from PIL import Image, ImageDraw

from .model import Cell, Direction, Plan

__all__ = [
    "DEFAULT_ENEMY", "MAZE_PALETTE", "MazeState", "MazeObservation",
    "MazeVisionConfig", "MazeVision", "MazePlanner", "choose_maze_move", "MazeGame",
]

DEFAULT_ENEMY = (222, 70, 90)
# First five colours intentionally equal arena_bot.lab.PALETTE.
MAZE_PALETTE: dict[str, list[int]] = {
    "head": [255, 243, 191], "body": [66, 212, 198], "food": [255, 102, 136],
    "wall": [89, 100, 120], "background": [23, 33, 47], "enemy": list(DEFAULT_ENEMY),
}
_DIRS = (Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)
_INF = 10 ** 9


# --------------------------------------------------------------------------- state

@dataclass(frozen=True)
class MazeState:
    width: int
    height: int
    player: Cell
    pellets: frozenset[Cell] = field(default_factory=frozenset)
    walls: frozenset[Cell] = field(default_factory=frozenset)
    enemies: frozenset[Cell] = field(default_factory=frozenset)
    direction: Direction = Direction.RIGHT
    wrap: bool = False
    timestamp: float = field(default_factory=time.monotonic)
    # Optional IQOS semantics; appended to preserve existing positional callers.
    bonuses: frozenset[Cell] = field(default_factory=frozenset)
    powerups: frozenset[Cell] = field(default_factory=frozenset)  # positively identified utility pickups
    frozen_enemies: frozenset[Cell] = field(default_factory=frozenset)  # contact blocked conservatively
    hazards: frozenset[Cell] = field(default_factory=frozenset)  # occupied static danger cells
    enemy_predictions: frozenset[Cell] = field(default_factory=frozenset)  # observed next-step threat
    # Positively recognised blue flames, edible NOW (current frame only; never in
    # enemies/frozen_enemies/hazards). Eating them is the planner's top priority.
    edible_enemies: frozenset[Cell] = field(default_factory=frozenset)
    # (cell, "freeze" | "utility") for positively identified power-up icons.
    powerup_kinds: frozenset = field(default_factory=frozenset)
    # Cells the player moves before a key sent now acts (turn/reversal cost);
    # set by the delayed-input controller when calibrated.
    control_lag_ticks: int = 1
    # Recognizer's board identity counter (v8 CV/core contracts): bumps only when
    # the accepted cell grid changes; None when the recognizer does not set it.
    # Part of Controller's geometry key; ignored by planning.
    geometry_epoch: Any = None
    # Cells currently read through an edge banner (effect-label pill at the top centre / score toast at the bottom
    # centre): the player is hidden there, so no key can be timed. Planners may avoid them; never a threat.
    occluded: frozenset = field(default_factory=frozenset)

    @property
    def snake(self) -> tuple[Cell, ...]:
        """Compatibility with GameState consumers (UI overlays): the player only."""
        return (self.player,)

    @property
    def confidence(self) -> float:
        return 1.0

    def neighbor(self, cell: Cell, direction: Direction) -> Cell | None:
        dx, dy = direction.delta
        x, y = cell[0] + dx, cell[1] + dy
        if self.wrap:
            return x % self.width, y % self.height
        return (x, y) if 0 <= x < self.width and 0 <= y < self.height else None

    def passable(self, cell: Cell | None) -> bool:
        return cell is not None and cell not in self.walls


@dataclass(frozen=True)
class MazeObservation:
    state: MazeState | None
    reason: str = ""


# -------------------------------------------------------------------------- vision

_SEMANTIC = {"head": "player", "body": "empty", "food": "pellet", "wall": "wall",
             "background": "empty", "enemy": "enemy"}
_GROUPS = ("player", "pellet", "wall", "enemy", "empty")


def _parse_color(key: str, value: Any) -> tuple[float, float, float]:
    if isinstance(value, str):
        text = value.strip().lstrip("#")
        if len(text) != 6:
            raise ValueError(f"palette[{key!r}]: bad hex colour {value!r}")
        return tuple(float(int(text[i:i + 2], 16)) for i in (0, 2, 4))  # type: ignore[return-value]
    seq = [float(v) for v in value]
    if len(seq) != 3 or not all(0 <= v <= 255 for v in seq):
        raise ValueError(f"palette[{key!r}]: expected [r, g, b] in 0..255, got {value!r}")
    return seq[0], seq[1], seq[2]


def _parse_colors(key: str, value: Any) -> list[tuple[float, float, float]]:
    """``[r,g,b]``, ``"#rrggbb"`` or a list of either."""
    if isinstance(value, str):
        return [_parse_color(key, value)]
    seq = list(value)
    if len(seq) == 3 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in seq):
        return [_parse_color(key, seq)]
    if not seq:
        raise ValueError(f"palette[{key!r}]: empty colour list")
    return [_parse_color(key, v) for v in seq]


@dataclass
class MazeVisionConfig:
    """``center_fraction`` is the side of the sampled centre patch relative to a
    cell; it must stay smaller than the rendered pellet (0.4 in MazeGame)."""
    cols: int = 20
    rows: int = 20
    palette: dict[str, Any] = field(default_factory=lambda: {k: list(v) for k, v in MAZE_PALETTE.items()})
    tolerance: float = 60.0
    wrap: bool = False
    center_fraction: float = 0.25


class MazeVision:
    """Grid recognizer for a board-cropped RGB frame.

    Accepts any config object exposing ``cols``, ``rows``, ``palette``,
    ``tolerance`` and ``wrap`` (e.g. MazeVisionConfig or vision.VisionConfig);
    a missing ``enemy`` colour defaults to DEFAULT_ENEMY. Each cell is
    classified by the per-channel median of a small centre patch, so small
    round pellets are seen while thin grid lines and noise are ignored.
    """

    AMBIGUITY_RATIO = 0.6  # best distance must be < ratio * runner-up (other class)

    def __init__(self, config: Any = None):
        cfg = config if config is not None else MazeVisionConfig()
        self.cols, self.rows = int(cfg.cols), int(cfg.rows)
        if self.cols < 2 or self.rows < 2:
            raise ValueError("cols and rows must be >= 2")
        self.tolerance = float(cfg.tolerance)
        if not self.tolerance > 0:
            raise ValueError("tolerance must be > 0")
        self.wrap = bool(getattr(cfg, "wrap", False))
        self.center_fraction = float(getattr(cfg, "center_fraction", 0.25))
        if not 0 < self.center_fraction <= 1:
            raise ValueError("center_fraction must be in (0, 1]")
        palette: Mapping[str, Any] = dict(cfg.palette or {})
        palette.setdefault("enemy", DEFAULT_ENEMY)  # type: ignore[union-attr]
        missing = {"head", "food", "wall", "background"} - set(palette)
        if missing:
            raise ValueError(f"palette missing keys: {sorted(missing)}")
        colors: list[tuple[float, float, float]] = []
        groups: list[int] = []
        for key, value in palette.items():
            if key not in _SEMANTIC:
                continue  # unknown extra keys are ignored, not guessed
            for c in _parse_colors(key, value):
                colors.append(c)
                groups.append(_GROUPS.index(_SEMANTIC[key]))
        self._colors = np.asarray(colors, dtype=np.float64)
        self._groups = np.asarray(groups)
        for i in range(len(colors)):
            for j in range(i + 1, len(colors)):
                if groups[i] != groups[j] and np.allclose(self._colors[i], self._colors[j]):
                    raise ValueError("palette has identical colours for different classes")
        self.reset()

    def reset(self) -> None:
        self._last_player: Cell | None = None
        self._direction = Direction.RIGHT

    # -- helpers
    def _patch_index(self, length: int, count: int) -> np.ndarray:
        size = length / count
        side = max(1, int(round(size * self.center_fraction)))
        starts = np.round((np.arange(count) + 0.5) * size - side / 2).astype(int)
        idx = starts[:, None] + np.arange(side)[None, :]
        return np.clip(idx, 0, length - 1)

    def classify(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (group index grid [rows, cols], best distance, runner-up distance)."""
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"expected HxWx3/4 image, got shape {arr.shape}")
        h, w = arr.shape[:2]
        if h < self.rows or w < self.cols:
            raise ValueError(f"image {w}x{h} smaller than grid {self.cols}x{self.rows}")
        arr = arr[..., :3].astype(np.float64)
        if np.issubdtype(np.asarray(rgb).dtype, np.floating) and arr.max(initial=0) <= 1.0:
            arr = arr * 255.0
        ys, xs = self._patch_index(h, self.rows), self._patch_index(w, self.cols)
        patches = arr[ys[:, None, :, None], xs[None, :, None, :]]  # rows, cols, ph, pw, 3
        med = np.median(patches.reshape(self.rows, self.cols, -1, 3), axis=2)
        dist = np.linalg.norm(med[:, :, None, :] - self._colors[None, None], axis=3)
        gdist = np.full((self.rows, self.cols, len(_GROUPS)), np.inf)
        for g in range(len(_GROUPS)):
            sel = self._groups == g
            if sel.any():
                gdist[:, :, g] = dist[:, :, sel].min(axis=2)
        order = np.argsort(gdist, axis=2)
        best = order[:, :, 0]
        d1 = np.take_along_axis(gdist, order[:, :, :1], axis=2)[:, :, 0]
        d2 = np.take_along_axis(gdist, order[:, :, 1:2], axis=2)[:, :, 0]
        return best, d1, d2

    def observe(self, rgb: np.ndarray, timestamp: float | None = None) -> MazeObservation:
        ts = time.monotonic() if timestamp is None else float(timestamp)
        try:
            best, d1, d2 = self.classify(rgb)
        except ValueError as exc:
            return MazeObservation(None, f"invalid frame: {exc}")
        unknown = np.argwhere(d1 > self.tolerance)
        if len(unknown):
            r, c = unknown[0]
            return MazeObservation(None, f"unknown colour at cell ({c},{r}); {len(unknown)} unknown cells")
        ambiguous = np.argwhere(d1 >= self.AMBIGUITY_RATIO * d2)
        if len(ambiguous):
            r, c = ambiguous[0]
            return MazeObservation(None, f"ambiguous colour at cell ({c},{r}); {len(ambiguous)} ambiguous cells")

        def cells(name: str) -> frozenset[Cell]:
            rr, cc = np.nonzero(best == _GROUPS.index(name))
            return frozenset((int(x), int(y)) for y, x in zip(rr, cc))

        players = cells("player")
        if not players:
            return MazeObservation(None, "player not found")
        if len(players) > 1:
            return MazeObservation(None, f"ambiguous player: {len(players)} candidate cells")
        player = next(iter(players))
        direction = self._direction
        if self._last_player is not None and player != self._last_player:
            probe = MazeState(self.cols, self.rows, self._last_player, wrap=self.wrap)
            for d in _DIRS:
                if probe.neighbor(self._last_player, d) == player:
                    direction = d
                    break
        self._last_player, self._direction = player, direction
        state = MazeState(self.cols, self.rows, player, cells("pellet"), cells("wall"),
                          cells("enemy"), direction, self.wrap, ts)
        return MazeObservation(state, "ok")


# ------------------------------------------------------------------------- planner

def _bfs(state: MazeState, sources: Iterable[Cell], blocked: frozenset[Cell] = frozenset()) -> dict[Cell, int]:
    dist: dict[Cell, int] = {}
    q: deque[Cell] = deque()
    for s in sources:
        if s not in dist:
            dist[s] = 0
            q.append(s)
    while q:
        cur = q.popleft()
        for d in _DIRS:
            n = state.neighbor(cur, d)
            if n is None or n in dist or n in state.walls or n in blocked:
                continue
            dist[n] = dist[cur] + 1
            q.append(n)
    return dist


def _groups(cells: frozenset[Cell], state: MazeState) -> int:
    """Number of 4-connected groups (a sprite between cells claims two)."""
    left, n = set(cells), 0
    while left:
        n += 1
        stack = [left.pop()]
        while stack:
            c = stack.pop()
            for d in _DIRS:
                m = state.neighbor(c, d)
                if m in left:
                    left.discard(m)
                    stack.append(m)
    return n


def _race(state: MazeState, start: Cell, t0: int, enemy_dist: dict[Cell, int],
          reach_cap: int) -> tuple[dict[Cell, int], dict[Cell, Cell]]:
    """Cells the player can reach before any enemy could get there.

    Enemy model: each enemy may move one cell per tick in any direction, but
    its threat radius is capped at ``reach_cap`` cells. For the first
    ``reach_cap`` ticks this is the exact worst case; beyond that it is a
    static danger blob around each enemy (re-planning every tick keeps it
    current). The cap stops the worst case from flooding the whole maze, which
    would make every corridor look equally doomed. Returns arrival times and
    BFS parents.
    """
    arrive = {start: t0}
    parent: dict[Cell, Cell] = {}
    q = deque([start])
    while q:
        cur = q.popleft()
        t = arrive[cur] + 1
        limit = min(t, reach_cap)
        for d in _DIRS:
            n = state.neighbor(cur, d)
            if n is None or n in arrive or n in state.walls or enemy_dist.get(n, _INF) <= limit:
                continue
            arrive[n] = t
            parent[n] = cur
            q.append(n)
    return arrive, parent


def _path(parent: dict[Cell, Cell], start: Cell, goal: Cell) -> tuple[Cell, ...]:
    out = [goal]
    while out[-1] != start:
        out.append(parent[out[-1]])
    return tuple(reversed(out))


REACH_CAP = 4           # enemy threat radius (cells) used beyond the first ticks
ESCAPE_ROOM = 24        # race region at least this big counts as having an escape
PELLET_CANDIDATES = 8   # nearest pellets per move checked for a post-eat escape
EXTRA_CANDIDATES = 4    # nearest bonuses/pickups per move also evaluated
BONUS_VALUE = 6.0       # greedy strategy: a bonus is worth this many steps more than a pellet
BONUS_DETOUR = 1.5      # coverage strategy: extra whole-tour steps accepted to take a bonus now
TOUR_CANDIDATES = 4     # coverage strategy: nearest dots per move scored with a full-tour rollout
TOUR_POLICIES = (0, 1)  # greedy tie-break orders tried per tail; the shorter complete tour wins
POWERUP_VALUE = 8.0     # extra whole-tour steps accepted to collect a safe utility pickup now
POWERUP_PRESSURE_VALUE = 14.0  # extra pickup value at full flame pressure
PRESSURE_RADIUS = 8     # flame distance at which pressure starts to build
COMMIT_BONUS = 2.0      # hysteresis: keep the current destination unless clearly beaten
OSCILLATION_PENALTY = 4.0
VISIT_WEIGHT = 1.0
VISIT_DECAY = 0.9       # per player step
FLEE_GAP_WEIGHT = 1.0   # flee: one cell of flame distance is worth this much room
FLEE_REVERSE_COST = 6.0  # flee: reversing a still-steady escape heading costs this per lag cell
TAIL_WEIGHT = 1.0       # weight of the full-tour rollout length in target scores
RISK_NEAR = 4.0         # route cost per cell within 2 of a moving flame
RISK_MID = 1.5          # route cost per cell within 4 of a moving flame
# Extra route cost per cell by arrival margin (uncapped flame distance minus
# player arrival tick): index 0 = a flame could be there first or together.
MARGIN_RISK = (3.0, 1.5, 0.5)
PINCER_ROOM = 16        # reach-first region (uncapped worst case) below this is penalised...
PINCER_WEIGHT = 1.0     # ...by this many route steps per missing cell (coverage strategy only)
FREE_LIMIT = 40         # reach-first region counting stops here
FLEE_FREE_WEIGHT = 1.0  # flee: one reach-first cell is worth this much (capped) room
TOUR_NEIGHBOURS = 10   # local search: nearest dots per dot tried as new neighbours
TOUR_EVALS = 30000      # local search: move evaluations per tick (deterministic budget)
TOUR_EVALS_THREAT = 6000  # same while a moving flame / prediction is present
TOUR_KICKS = 6          # iterated local search perturbations per tick (anytime; kept tour persists)
EXIT_HORIZON = 80       # ticks of flame arrival computed for entry/exit timing
FREEZE_FLAME_VALUE = 6.0  # freeze icon: extra value per dangerous flame (observed: flames turn blue)
FREEZE_FLAME_CAP = 3
HEAD_ON_GUARD = True      # fresh-v8 FRESH-REQ-5: no food step head-on into a tracked oncoming corridor flame (False: A/B)
HEAD_ON_MARGIN = 1        # ticks of margin on top of control lag + 1 for the corridor meeting
HEAD_ON_SCAN = 16         # corridor cells scanned from the first step
ENTRY_EXIT_TIMING = True  # dead-end pocket / corridor entry-exit budget (False: v7-phase-2 behaviour, for A/B)
DURABLE_FLEE = True       # flee: trap tier by capture time, close-flame tier, reversal damping (False: A/B)
PINCER_TRAP_COST = 4.0   # target/route in a corridor two different flames could close first (worst case);
                         # 80-seed stress A/B: 0/4/12 within noise, 12 slightly worse (see corridors report)
PARTIAL_BRANCH_COST = 2.0  # per pocket depth: a branch left half-cleared costs a walk back in later
PICKUP_RETRY_STEPS = 3  # player steps an unsafe pursued power-up is deferred before a retry


# -- static graph and cached distances ------------------------------------------

def _flood(adj: Mapping[Cell, tuple[Cell, ...]], seeds: Mapping[Cell, int],
           blocked: frozenset[Cell] | set[Cell] = frozenset()) -> dict[Cell, int]:
    """Level-order BFS from seeds with (small, integer) start distances."""
    if not seeds:
        return {}
    pending: dict[int, list[Cell]] = {}
    for cell, d in seeds.items():
        pending.setdefault(d, []).append(cell)
    dist: dict[Cell, int] = {}
    level = min(pending)
    frontier: list[Cell] = []
    while frontier or pending:
        for cell in pending.pop(level, ()):
            if cell not in dist:
                dist[cell] = level
                frontier.append(cell)
        nxt: list[Cell] = []
        for cur in frontier:
            for n in adj.get(cur, ()):
                if n not in dist and n not in blocked:
                    dist[n] = level + 1
                    nxt.append(n)
        frontier = nxt
        level += 1
    return dist


class _Graph:
    """Adjacency for one map. ``adj`` is what the player may walk on (walls and
    hazards removed); ``enemy_adj`` only removes walls, so flames are assumed
    able to pass over hazards (conservative). ``dist_from`` caches static BFS
    maps over ``adj``; it ignores enemies and is only used for long-range
    coverage estimates, never for safety."""

    def __init__(self, state: MazeState):
        walls, hazards = state.walls, state.hazards
        self.adj: dict[Cell, tuple[Cell, ...]] = {}
        self.enemy_adj: dict[Cell, tuple[Cell, ...]] = {}
        for y in range(state.height):
            for x in range(state.width):
                c = (x, y)
                if c in walls:
                    continue
                nb = []
                for d in _DIRS:
                    n = state.neighbor(c, d)
                    if n is not None and n not in walls and n != c:
                        nb.append(n)
                self.enemy_adj[c] = tuple(nb)
                if c not in hazards:
                    self.adj[c] = tuple(n for n in nb if n not in hazards)
        self._dist: dict[Cell, dict[Cell, int]] = {}
        # Integer-indexed copy of ``adj`` for the tour rollouts (hot loop).
        self.cells: list[Cell] = sorted(self.adj)
        self.index: dict[Cell, int] = {c: i for i, c in enumerate(self.cells)}
        self.nbr: list[tuple[int, ...]] = [tuple(self.index[n] for n in self.adj[c]) for c in self.cells]
        self._seen = [0] * len(self.cells)
        self._parent = [0] * len(self.cells)
        self._stamp = 0
        self._matrix: list[list[int]] | None = None
        self._by_dist: dict[int, list[int]] = {}

    def matrix(self) -> list[list[int]]:
        """All-pairs static walking distances over ``adj`` by cell index (-1 =
        unreachable). ~4 ms once per map at 23x15; never used for safety."""
        if self._matrix is None:
            n, nbr = len(self.cells), self.nbr
            rows: list[list[int]] = []
            for s in range(n):
                d = [-1] * n
                d[s] = 0
                frontier, k = [s], 0
                while frontier:
                    k += 1
                    nxt = []
                    for u in frontier:
                        for v in nbr[u]:
                            if d[v] < 0:
                                d[v] = k
                                nxt.append(v)
                    frontier = nxt
                rows.append(d)
            self._matrix = rows
        return self._matrix

    def by_dist(self, i: int) -> list[int]:
        """Reachable cell indices sorted by distance from ``i`` (cached)."""
        out = self._by_dist.get(i)
        if out is None:
            row = self.matrix()[i]
            out = self._by_dist[i] = sorted((j for j in range(len(row)) if row[j] > 0), key=lambda j: (row[j], j))
        return out

    def topology(self) -> tuple[dict[Cell, tuple[Cell, int, Cell]], dict[Cell, tuple[tuple[Cell, int], ...]]]:
        """Entry/exit structure (cached, static, walking graph incl. wrap).

        ``pocket[c] = (exit, depth, root)`` for cells of dead-end pockets (trees
        left by repeatedly peeling degree-1 cells: their entrance is the only
        way out): ``exit`` is the core cell they hang from, ``depth`` the walking
        distance to it, ``root`` the pocket cell adjacent to ``exit`` (branch id).
        ``chain[c] = ((end_a, d_a), (end_b, d_b))`` for core cells of degree 2
        (corridors and wrap tunnels between junctions); a pure cycle has none.
        If everything peels (a tree maze) there is no core and no entries."""
        topo = getattr(self, "_topo", None)
        if topo is not None:
            return topo
        deg = {c: len(n) for c, n in self.adj.items()}
        peeled: set[Cell] = set()
        stack = [c for c, k in deg.items() if k <= 1]
        while stack:
            c = stack.pop()
            if c in peeled:
                continue
            peeled.add(c)
            for n in self.adj[c]:
                if n not in peeled:
                    deg[n] -= 1
                    if deg[n] <= 1:
                        stack.append(n)
        pocket: dict[Cell, tuple[Cell, int, Cell]] = {}
        core = [c for c in self.adj if c not in peeled]
        if core and peeled:
            front = []
            for e in core:
                for n in self.adj[e]:
                    if n in peeled and n not in pocket:
                        pocket[n] = (e, 1, n)
                        front.append(n)
            while front:
                nxt = []
                for c in front:
                    e, d, r = pocket[c]
                    for n in self.adj[c]:
                        if n in peeled and n not in pocket:
                            pocket[n] = (e, d + 1, r)
                            nxt.append(n)
                front = nxt
        chain: dict[Cell, tuple[tuple[Cell, int], ...]] = {}
        cdeg = {c: sum(1 for n in self.adj[c] if n not in peeled) for c in core}
        for c in core:
            if cdeg[c] != 2 or c in chain:
                continue
            ends = []
            for first in (n for n in self.adj[c] if n not in peeled):
                prev, cur, d = c, first, 1
                while cdeg.get(cur) == 2 and cur != c:
                    nxt_c = next(n for n in self.adj[cur] if n not in peeled and n != prev)
                    prev, cur, d = cur, nxt_c, d + 1
                if cur == c:
                    ends = []
                    break   # pure cycle: no junction to escape to
                ends.append((cur, d))
            if len(ends) == 2:
                chain[c] = tuple(ends)
        self._topo = (pocket, chain)
        return self._topo

    def dist_from(self, src: Cell) -> dict[Cell, int]:
        d = self._dist.get(src)
        if d is None:
            d = _flood(self.adj, {src: 0})
            self._dist[src] = d
        return d


_GRAPHS: dict[tuple, _Graph] = {}


def _graph_for(state: MazeState) -> _Graph:
    key = (state.width, state.height, state.wrap, state.walls, state.hazards)
    g = _GRAPHS.get(key)
    if g is None:
        if len(_GRAPHS) >= 4:
            _GRAPHS.pop(next(iter(_GRAPHS)))
        g = _GRAPHS[key] = _Graph(state)
    return g


def _race_fast(adj: Mapping[Cell, tuple[Cell, ...]], start: Cell, t0: int, enemy_dist: Mapping[Cell, int],
               cap: int, blocked: frozenset[Cell]) -> tuple[dict[Cell, int], dict[Cell, Cell]]:
    """Same model as ``_race`` on a precomputed adjacency (hazards already
    removed) with contact cells (all enemies, frozen too) blocked."""
    arrive = {start: t0}
    parent: dict[Cell, Cell] = {}
    frontier = [start]
    t = t0
    while frontier:
        t += 1
        limit = min(t, cap)
        nxt: list[Cell] = []
        for cur in frontier:
            for n in adj.get(cur, ()):
                if n in arrive or n in blocked or enemy_dist.get(n, _INF) <= limit:
                    continue
                arrive[n] = t
                parent[n] = cur
                nxt.append(n)
        frontier = nxt
    return arrive, parent


def _free_region(adj: Mapping[Cell, tuple[Cell, ...]], start: Cell, t0: int, enemy_dist: Mapping[Cell, int],
                 blocked: frozenset[Cell], limit: int) -> int:
    """Number of cells (up to ``limit``) the player, at ``start`` at time
    ``t0``, reaches strictly before any moving enemy could in the UNCAPPED
    worst case (1 cell/tick, any direction): a "reach-first" (Voronoi) region.
    A pincer (flames closing both ends of a corridor, even from far away)
    shrinks it to the corridor; open territory away from flames keeps it
    large. Used only to order already-safe choices, never to allow a move."""
    if enemy_dist.get(start, _INF) <= t0:
        return 0
    seen = {start}
    frontier = [start]
    t = t0
    while frontier and len(seen) < limit:
        t += 1
        nxt: list[Cell] = []
        for cur in frontier:
            for n in adj.get(cur, ()):
                if n in seen or n in blocked or enemy_dist.get(n, _INF) <= t:
                    continue
                seen.add(n)
                nxt.append(n)
        frontier = nxt
    return min(len(seen), limit)


# -- coverage tours -------------------------------------------------------------

def _greedy_tour(graph: _Graph, start: int, dots: Iterable[int], blocked: frozenset[int] = frozenset(),
                 heading: int = -1, mode: int = 0) -> list[int]:
    """Complete static tour from ``start`` eating every reachable dot.

    Base policy (nearest-neighbour with route eating): repeatedly walk the
    shortest path to the nearest remaining dot, eating every dot passed on
    the way. Ties at equal distance go to the dot with the fewest remaining
    dot neighbours (the end of a dot chain, so short stubs are finished
    instead of left behind). ``mode`` 0 then prefers keeping the heading
    (``heading`` is the previous cell, -1 for none) and the lowest cell
    index; ``mode`` 1 is the mirrored order (turn first, highest index), a
    second cheap base tour. ``blocked`` cells are never walked through.
    Returns the walked cells after ``start``. A heuristic, not an optimal tour.
    """
    nbr, seen, parent = graph.nbr, graph._seen, graph._parent
    sign = 1 if mode == 0 else -1
    rem = set(dots)
    rem.discard(start)
    cur, prev = start, heading
    path: list[int] = []
    while rem:
        graph._stamp += 1
        stamp = graph._stamp
        seen[cur] = stamp
        frontier = [cur]
        found: list[int] = []
        while frontier and not found:
            nxt: list[int] = []
            for u in frontier:
                for v in nbr[u]:
                    if seen[v] != stamp and v not in blocked:
                        seen[v] = stamp
                        parent[v] = u
                        if v in rem:
                            found.append(v)
                        nxt.append(v)
            frontier = nxt
        if not found:
            break  # remaining dots cut off by blocked cells
        if len(found) == 1:
            pick = found[0]
        else:
            def key(v: int) -> tuple[int, int, int]:
                first = v  # first step from cur towards v
                while parent[first] != cur:
                    first = parent[first]
                turn = 0 if prev < 0 or _is_straight(graph, prev, cur, first) else 1
                return (sum(1 for w in nbr[v] if w in rem), sign * turn, sign * v)
            pick = min(found, key=key)
        seg: list[int] = []
        v = pick
        while v != cur:
            seg.append(v)
            v = parent[v]
        seg.reverse()
        rem.difference_update(seg)
        path.extend(seg)
        prev = seg[-2] if len(seg) > 1 else cur
        cur = pick
    return path


def _is_straight(graph: _Graph, a: int, b: int, c: int) -> bool:
    (ax, ay), (bx, by), (cx, cy) = graph.cells[a], graph.cells[b], graph.cells[c]
    return (bx - ax, by - ay) == (cx - bx, cy - by)


def _first_visits(walk: Iterable[int], dots: set[int] | frozenset[int]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for v in walk:
        if v in dots and v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _order_walk(graph: _Graph, start: int, order: list[int]) -> list[int]:
    """Concatenate shortest paths start -> order[0] -> order[1] ...; dots
    passed on the way are eaten (and skipped later). Among equal shortest
    steps the one onto a still uneaten dot wins, then the lowest index, so the
    walk is deterministic and never longer than the order's distance sum."""
    D, nbr = graph.matrix(), graph.nbr
    left = set(order)
    cur, walk = start, []
    for target in order:
        if target not in left:
            continue
        row = D[target]
        while cur != target:
            want = row[cur] - 1
            best = -1
            for v in nbr[cur]:
                if row[v] == want and (best < 0 or (v in left, -v) > (best in left, -best)):
                    best = v
            cur = best
            walk.append(cur)
            left.discard(cur)
    return walk


def _improve_order(graph: _Graph, start: int, order: list[int], budget: int,
                   neighbours: int) -> tuple[list[int], bool, int]:
    """Local search on an open dot order with a fixed start (static walking
    distances): 2-opt segment reversal and Or-opt (move a run of 1..3 dots,
    optionally reversed), candidates from each dot's ``neighbours`` nearest
    dots, first improvement. Stops at a local optimum (``converged``) or after
    ``budget`` move evaluations (deterministic, not time based). Returns
    (order, converged, evaluations). A heuristic: no optimality claim."""
    D = graph.matrix()
    s = [start] + list(order)
    n = len(s) - 1
    if n < 3:
        return list(order), True, 0
    dotset = set(order)
    nn: dict[int, list[int]] = {}
    for v in s:
        lst = []
        for w in graph.by_dist(v):
            if w in dotset:
                lst.append(w)
                if len(lst) >= neighbours:
                    break
        nn[v] = lst
    evals = 0
    improved = True
    while improved:
        improved = False
        pos = {v: i for i, v in enumerate(s)}
        # 2-opt: reverse s[i..j] (new edges (s[i-1], s[j]) and (s[i], s[j+1])).
        for i in range(1, n + 1):
            a, b = s[i - 1], s[i]
            dab = D[a][b]
            for c in nn[a]:
                j = pos[c]
                if j <= i:
                    continue
                evals += 1
                if j < n:
                    d = s[j + 1]
                    delta = D[a][c] + D[b][d] - dab - D[c][d]
                else:
                    delta = D[a][c] - dab
                if delta < 0:
                    s[i:j + 1] = s[i:j + 1][::-1]
                    improved = True
                    break
            if improved or evals >= budget:
                break
        if improved:
            continue
        if evals >= budget:
            return s[1:], False, evals
        # Or-opt: move s[i..i+L-1] between s[k] and s[k+1] (k == n: append).
        for length in (1, 2, 3):
            for i in range(1, n - length + 2):
                e = i + length - 1
                first, last = s[i], s[e]
                prev = s[i - 1]
                nxt = s[e + 1] if e < n else -1
                gain = D[prev][first] + (D[last][nxt] - D[prev][nxt] if nxt >= 0 else 0)
                if gain <= 0:
                    continue
                ks = set()
                for x in nn[first] + nn[last]:
                    k = pos[x]
                    ks.add(k)
                    ks.add(k - 1)
                ks.add(0)
                for k in sorted(ks):
                    if k < 0 or i - 1 <= k <= e:
                        continue
                    u = s[k]
                    w = s[k + 1] if k < n else -1
                    evals += 1
                    base = D[u][w] if w >= 0 else 0
                    fwd = D[u][first] + (D[last][w] if w >= 0 else 0) - base
                    rev = D[u][last] + (D[first][w] if w >= 0 else 0) - base
                    add = min(fwd, rev)
                    if add < gain:
                        seg = s[i:e + 1] if fwd <= rev else s[i:e + 1][::-1]
                        rest = s[:i] + s[e + 1:]
                        at = k + 1 if k < i else k + 1 - length
                        s = rest[:at] + seg + rest[at:]
                        improved = True
                        break
                if improved or evals >= budget:
                    break
            if improved or evals >= budget:
                break
        if not improved and evals >= budget:
            return s[1:], False, evals
    return s[1:], True, evals


def _order_cost(D: list[list[int]], start: int, order: list[int]) -> int:
    total, cur = 0, start
    for v in order:
        total += D[cur][v]
        cur = v
    return total


def _kept_order_tail(graph: _Graph, start: int, order: list[int], eaten: set[int]) -> tuple[int, list[int]]:
    """Static length of visiting ``order`` (minus ``eaten`` and ``start``) in
    sequence from ``start``, and that remaining order. An upper bound on the
    walk ``_order_walk`` builds for it; ``_INF`` if a dot is unreachable."""
    D = graph.matrix()
    row_cur = D[start]
    total, rest = 0, []
    for v in order:
        if v == start or v in eaten:
            continue
        d = row_cur[v]
        if d < 0:
            return _INF, []
        total += d
        rest.append(v)
        row_cur = D[v]
    return total, rest


def _optimized_walk(graph: _Graph, start: int, walk: list[int], dots: set[int], budget: int,
                    neighbours: int, kicks: int = 0, converged: bool = False) -> tuple[list[int], bool]:
    """Improve a complete static walk (``start`` excluded) through ``dots``;
    never returns a longer walk than the input. After the first local optimum,
    up to ``kicks`` deterministic perturbations (a random segment reversal
    plus a segment move, seeded by the order size) are each re-optimised and
    kept only when the walk gets shorter (iterated local search)."""
    D = graph.matrix()
    order = _first_visits(walk, dots)
    best = walk
    if not converged:
        order, done, used = _improve_order(graph, start, order, budget, neighbours)
        budget -= used
        cand = _order_walk(graph, start, order)
        if len(cand) < len(best):
            best = cand
        order = _first_visits(best, dots)
        if not done:
            return best, False
    rng = random.Random(len(order) * 7919 + start)
    best_cost = _order_cost(D, start, order)
    for _ in range(kicks):
        if budget <= 0 or len(order) < 8:
            break
        n = len(order)
        trial = list(order)
        i, j = sorted(rng.sample(range(n), 2))
        trial[i:j + 1] = trial[i:j + 1][::-1]
        a = rng.randrange(n - 3)
        seg = trial[a:a + 3]
        del trial[a:a + 3]
        b = rng.randrange(len(trial) + 1)
        trial[b:b] = seg
        trial, ok, used = _improve_order(graph, start, trial, budget, neighbours)
        budget -= used
        if not ok:
            break
        c = _order_cost(D, start, trial)
        if c < best_cost:
            cand = _order_walk(graph, start, trial)
            if len(cand) < len(best):
                best = cand
                order = _first_visits(cand, dots)
                best_cost = _order_cost(D, start, order)
    return best, True


# -- planner --------------------------------------------------------------------

@dataclass
class _Move:
    direction: Direction
    cell: Cell
    room: int                 # size of the race region after this move
    gap: int                  # moving-enemy distance of the next cell
    arrive: dict[Cell, int]
    parent: dict[Cell, Cell]
    free: int = _INF          # reach-first region (capped at FREE_LIMIT); _INF = not computed / no threat


@dataclass
class _Candidate:
    target: Cell
    move: _Move
    t: int
    route: tuple[Cell, ...]
    risk: float
    kind: str
    score: float = 0.0
    tail: tuple[Cell, ...] = ()   # planned static walk after the target (coverage strategy)
    kept: bool = False            # tail is the kept (locally optimised) tour
    rest: list[int] | None = None  # tail is the kept dot order from the target (walk built lazily)


class MazePlanner:
    """Stateful, risk-aware maze planner. ``choose(state) -> Plan``; call
    ``reset()`` on a new level.

    Every tick it rebuilds the safety model from the fresh state:

    * blocked: walls, ``hazards`` and contact cells (``enemies`` plus
      ``frozen_enemies``); moving sources are ``enemies - frozen_enemies``;
      ``enemy_predictions`` are seeded at distance 1 so they are never the
      next cell and push the threat front forward;
    * hard rule (unchanged): the next cell is never blocked, predicted, or
      reachable by a moving enemy in one tick; a frozen enemy may be adjacent;
    * race regions and post-eat escape checks exactly as before (REACH_CAP
      capped worst case, ESCAPE_ROOM).

    Among safe targets (the TOUR_CANDIDATES nearest dots per move, bonus
    diamonds, freeze pickups, the current destination and the kept tour's
    next dot) it minimises
    ``arrival + route risk + tour tail - value - commitment``. The tour tail
    is the length of a complete static tour of every remaining reachable dot
    from the target (nearest-neighbour base policy with route eating, see
    ``_greedy_tour``, on cached graph adjacency, ignoring enemies), so a
    candidate is compared by its whole-route length. The best full tour
    found is kept across ticks (``tour``) and offered again as an upper
    bound for its next dot, so with no flames around the planned remaining
    length never grows (a rollout on top of the greedy baseline, not an
    optimal tour). A bonus may cost at most BONUS_DETOUR extra tour steps; a
    freeze pickup is worth more the closer a moving flame is (its effect is
    never assumed before the state reports ``frozen_enemies``; no duration is
    assumed). The current destination keeps a COMMIT_BONUS while it stays
    valid; it and the kept tour are dropped when collected, gone,
    unreachable/unsafe, when danger appears on the stored route, or when the
    map changes (which also clears visit memory). Fleeing/wandering prefers
    room and distance from flames and penalises recently visited cells and
    A-B-A-B oscillation. Dots that cannot be reached past walls/hazards are
    reported (``unreachable``, plan reason) and ignored. All of this only
    orders already-safe moves.

    ``strategy="greedy"`` disables the rollout, commitment and memory and
    reproduces the original nearest-pellet ordering (used by
    ``choose_maze_move``); the safety model is the same in both strategies.
    """

    STRATEGIES = ("coverage", "greedy")
    # v11 hook: True = legacy lexicographic tier (every safe reachable power-up before any dot,
    # v10b behaviour). The junction planner sets False and overrides ``_power_value``.
    POWER_TIER = True

    def _power_value(self, kind: str, pressure: float, flame_groups: int, n_dots: int,
                     gap: int, state: MazeState, **context: Any) -> float:
        """Extra whole-tour steps a safe power-up is worth (v10b formula; kind only matters for freeze)."""
        value = POWERUP_VALUE + POWERUP_PRESSURE_VALUE * pressure
        if kind == "freeze":
            # Observed (both saved recordings): collecting it turns the
            # flames blue/edible. Worth more the more flames are active;
            # no duration assumed.
            value += FREEZE_FLAME_VALUE * min(FREEZE_FLAME_CAP, flame_groups)
        return value

    def __init__(self, strategy: str = "coverage") -> None:
        if strategy not in self.STRATEGIES:
            raise ValueError(f"strategy must be one of {self.STRATEGIES}, got {strategy!r}")
        self.strategy = strategy
        self.reset()

    def reset(self) -> None:
        self.destination: Cell | None = None
        self.route: tuple[Cell, ...] = ()
        self.replans = 0
        self.last_replan = "reset"
        self.unreachable: frozenset[Cell] = frozenset()
        self._map_key: tuple | None = None
        self._last_player: Cell | None = None
        self._history: deque[Cell] = deque(maxlen=8)
        self._visits: dict[Cell, tuple[float, int]] = {}
        self._tick = 0
        self.tour: tuple[Cell, ...] = ()   # planned walk after ``_tour_from`` (estimate only)
        self._tour_from: Cell | None = None
        self._tour_graph: _Graph | None = None
        self._tour_done = False            # kept tour is a local-search optimum
        self._uneaten: set[Cell] = set()   # blue flames that stayed after the player reached them
        self._edible_last: frozenset[Cell] = frozenset()   # edible cells of the last differing frame
        self._edible_from: dict[Cell, Cell] = {}           # edible cell -> cell it moved from (heading)
        self.lead_targets: frozenset[Cell] = frozenset()   # diagnostics: lag-lead hunt cells this call
        self.deferred: set[Cell] = set()   # targets refused last tick by entry/exit timing
        self._pickup_hold: dict[Cell, int] = {}  # unsafe pursued power-up -> retry after this step

    def _refine_tour(self, p: Cell, graph: _Graph, dots: frozenset[Cell],
                     kept: tuple[Cell, ...] | None, threatened: bool) -> tuple[Cell, ...]:
        """Kept tour improved by local search (``_optimized_walk``); a fresh
        base tour (best greedy tour from ``p``) when none is kept. Static,
        ignores enemies: it is only offered as one more candidate (its next
        dot) and every safety check still applies to it."""
        index, cells = graph.index, graph.cells
        start = index[p]
        dot_idx = {index[c] for c in dots}
        if kept is None:
            prev = self._history[-2] if len(self._history) >= 2 else None
            heading = index[prev] if prev in index and prev in graph.adj[p] else -1
            walk = min((_greedy_tour(graph, start, dot_idx, heading=heading, mode=k) for k in TOUR_POLICIES),
                       key=len)
            plain = _greedy_tour(graph, start, dot_idx)
            if len(plain) < len(walk):
                walk = plain
        else:
            walk = [index[c] for c in kept]
        converged = kept is not None and self._tour_done
        # Under threat the tour is often invalidated, so no kicks and a
        # smaller budget there; calm ticks spend the full budget.
        walk, self._tour_done = _optimized_walk(
            graph, start, walk, dot_idx, TOUR_EVALS_THREAT if threatened else TOUR_EVALS, TOUR_NEIGHBOURS,
            0 if threatened else TOUR_KICKS, converged)
        tour = tuple(cells[i] for i in walk)
        self.tour, self._tour_from, self._tour_graph = tour, p, graph
        return tour

    def _kept_tour(self, p: Cell, graph: _Graph, dots: frozenset[Cell]) -> tuple[Cell, ...] | None:
        """Remaining kept tour from ``p`` if it is still a valid complete walk:
        same graph, the player is where it started or moved along it, and it
        still passes every remaining dot (new dots invalidate it)."""
        tour = self.tour
        if not tour or self._tour_graph is not graph:
            return None
        if p == self._tour_from:
            rest = tour
        elif p in tour[:3]:
            rest = tour[tour.index(p) + 1:]
        else:
            return None
        if not dots <= set(rest):
            return None
        return rest

    # -- memory helpers
    def _visit_penalty(self, cell: Cell) -> float:
        v = self._visits.get(cell)
        if v is None:
            return 0.0
        return VISIT_WEIGHT * v[0] * VISIT_DECAY ** (self._tick - v[1])

    def _remember(self, state: MazeState) -> None:
        key = (state.width, state.height, state.wrap, state.walls, state.hazards)
        if self._map_key is not None and key[:4] != self._map_key[:4]:
            self.reset()
            self.last_replan = "map changed"
        self._map_key = key
        p = state.player
        if p != self._last_player:
            self._tick += 1
            old = self._visits.get(p)
            prev = old[0] * VISIT_DECAY ** (self._tick - old[1]) if old else 0.0
            self._visits[p] = (prev + 1.0, self._tick)
            self._history.append(p)
            self._last_player = p

    def _lag_lead(self, state: MazeState, graph: _Graph, edible_all: frozenset[Cell],
                  p: Cell) -> tuple[frozenset[Cell], frozenset[Cell]]:
        """(chased flames, lead cells) for the lag-lead hunt rule in ``choose``.

        Headings come only from an unambiguous one-cell move between two
        differing edible frames (the vacated neighbour must be unique)."""
        last = self._edible_last
        if edible_all != last:
            moved: dict[Cell, Cell] = {}
            for c in edible_all:
                if c in last:
                    if c in self._edible_from:
                        moved[c] = self._edible_from[c]
                    continue
                near = [q for d in _DIRS if (q := state.neighbor(c, d)) is not None and q in last]
                # prefer the vacated neighbour; a mid-tween sprite claims two
                # cells ({a,b} -> {b} -> {b,c}), then the unique old neighbour
                prev = [q for q in near if q not in edible_all] or near
                if len(prev) == 1:
                    moved[c] = prev[0]
            self._edible_from, self._edible_last = moved, edible_all
        hist = list(self._history)
        back = hist[-2] if len(hist) >= 2 else None
        adj = graph.adj
        chased: set[Cell] = set()
        lead: set[Cell] = set()
        for c, q in self._edible_from.items():
            d = next((k for k in _DIRS if state.neighbor(q, k) == c), None)
            if d is None or c not in adj:
                continue
            if c == p:
                # forecast reached the stale cell: the flame's onward cells
                n = state.neighbor(c, d)
                ahead = {n} if n in adj[c] else set(adj[c]) - {q}
            elif c in hist[-4:-1]:
                # forecast passed it on the player's own path, same direction
                i = len(hist) - 1 - hist[::-1].index(c)
                if hist[i + 1] != state.neighbor(c, d) or state.direction is not d:
                    continue
                n = state.neighbor(p, d)
                ahead = {n} if n in adj.get(p, ()) else set(adj.get(p, ())) - {back}
            else:
                continue
            ahead.discard(back)
            ahead.discard(p)
            if ahead:
                chased.add(c)
                lead |= ahead
        return frozenset(chased), frozenset(lead)

    def _oscillation_cell(self) -> Cell | None:
        h = self._history
        if len(h) >= 4 and h[-1] == h[-3] and h[-2] == h[-4] and h[-1] != h[-2]:
            return h[-2]
        return None

    def _drop(self, why: str, keep_tour: bool = False) -> None:
        if self.destination is not None:
            self.replans += 1
        self.destination, self.route = None, ()
        if not keep_tour:
            self.tour = ()
        self.last_replan = self._dropped = why

    # -- main entry
    def choose(self, state: MazeState) -> Plan:
        self._dropped: str | None = None
        self._remember(state)
        prev_dest = self.destination
        p = state.player
        # Positively identified blue flames are edible this frame (user
        # confirmed): never contact or threat, and the top-priority target.
        # Same rule as maze_motion.without_edible (execution side).
        # DANGER WINS: a cell also listed as a (dangerous) enemy is not edible.
        edible_all = frozenset(getattr(state, "edible_enemies", None) or ()) - state.enemies
        if edible_all & state.frozen_enemies:
            state = replace(state, frozen_enemies=state.frozen_enemies - edible_all)
        frozen = state.frozen_enemies
        contact = state.enemies | frozen
        if p in contact:
            self._drop("caught")
            return Plan(None, (), "caught: player shares a cell with an enemy")
        if p in state.walls:
            self._drop("invalid")
            return Plan(None, (), "invalid state: player inside wall")
        if p in state.hazards:
            self._drop("caught")
            return Plan(None, (), "caught: player on a hazard cell")
        graph = _graph_for(state)
        moving = state.enemies - frozen
        predictions = state.enemy_predictions
        # Share verified-motion threat timing with the input-delay forecast.
        from .maze_motion import threat_seeds
        seeds = threat_seeds(state)
        eadj: Mapping[Cell, tuple[Cell, ...]] = graph.enemy_adj
        if any(c not in eadj for c in seeds):  # sprite reported on a wall cell
            eadj = dict(eadj)
            for c in seeds:
                if c not in eadj:
                    eadj[c] = tuple(n for d in _DIRS if (n := state.neighbor(c, d)) is not None
                                    and n not in state.walls)
        enemy_dist = _flood(eadj, seeds)
        threatened = bool(seeds)

        # ---- entry/exit timing (dead-end pockets, corridors, wrap tunnels)
        # Flame arrival: heading-aware for verified tracks, worst case otherwise
        # (execution-owned maze_motion.threat_distances), walking distance.
        pocket, chain = graph.topology()
        arrival: Mapping[Cell, int] = enemy_dist
        if threatened and (pocket or chain):
            try:
                from .maze_motion import threat_distances
                arrival = threat_distances(state, EXIT_HORIZON)
            except Exception:   # older motion module: uncapped omni distances
                arrival = enemy_dist
            if state.hazards and arrival is not enemy_dist:
                # Unknown icons are not in threat_distances (static contact
                # there); for exit timing they stay worst-case movers.
                hz = _flood(eadj, {h: 0 for h in state.hazards})
                arrival = {c: min(v, hz.get(c, _INF)) for c, v in arrival.items()} | \
                          {c: v for c, v in hz.items() if c not in arrival}
        exit_slack = 1 + max(0, int(getattr(state, "control_lag_ticks", 1) or 0))
        # Which flame closes what (pincer = two different flames): per-group
        # worst-case walking distances; timing itself comes from ``arrival``.
        group_dist: list[dict[Cell, int]] = []
        if threatened and chain:
            # The flames' own cells join their predicted next cells into one
            # group (a tracked source is not a seed, and its alternative next
            # cells are diagonal: without it one flame counted as two).
            danger = set(seeds) | set(state.hazards) | (set(state.enemies) - edible_all) | set(predictions)
            while danger:
                comp, stack = set(), [danger.pop()]
                while stack:
                    c = stack.pop()
                    comp.add(c)
                    for d in _DIRS:
                        m2 = state.neighbor(c, d)
                        if m2 in danger:
                            danger.discard(m2)
                            stack.append(m2)
                group_dist.append(_flood(eadj, {c: 0 for c in comp}))

        def exit_ok(x: Cell, tau: int, extra: int = 0) -> bool:
            return exit_status(x, tau, extra) == 0

        def exit_status(x: Cell, tau: int, extra: int = 0) -> int:
            """Standing on ``x`` at tick ``tau`` and spending ``extra`` more
            ticks inside its pocket: 0 = the player can still get out of the
            pocket and off its corridor before a flame can close it; 2 = a
            flame can reach the dead-end pocket's only exit first (fatal under
            the worst-case arrival: hard refusal); 1 = two-ended corridor /
            junction pincer by different flames under worst-case omni-moving
            flames (a soft cost: on a small maze with two flames that bound
            closes nearly every corridor, and refusing them all froze the
            bot into flee ping-pong; see report)."""
            if not threatened or not ENTRY_EXIT_TIMING:
                return 0
            info = pocket.get(x)
            if info is not None:
                e, d, _root = info
                if arrival.get(e, _INF) <= tau + extra + d + exit_slack:
                    return 2
                x, tau = e, tau + extra + d
            return 0 if corridor_ok(x, tau) else 1

        def corridor_ok(x: Cell, tau: int) -> bool:
            ends = chain.get(x)
            if ends:
                # A corridor is a trap only if DIFFERENT flames can close both
                # ends first (a pincer); one flame cannot hold both ends, and a
                # single flame head-on/behind is the capped race's job. An end
                # reached first still counts as closed when every corridor out
                # of that junction is closed by then (two-level pincer: getting
                # back to the junction one tick ahead of a flame is no escape).
                own = frozenset(y for y, _ in ends)
                closers = []
                for y, dy in ends:
                    deadline = tau + dy + exit_slack
                    if arrival.get(y, _INF) > deadline:
                        onward = beyond(y, tau + dy, own)
                        if onward is None:
                            return True
                        closers.append(onward)
                        continue
                    closers.append(closing(y, deadline))
                return len(closers[0] | closers[1]) <= 1 and closers[0] == closers[1]
            if not chain or sum(1 for k in graph.adj.get(x, ()) if k not in pocket) < 3:
                return True     # not a junction (open area / pure cycle)
            # A junction is only a refuge if some corridor out of it clears
            # before a flame closes it, or a single flame closes them all.
            shut = beyond(x, tau, frozenset())
            return shut is None or len(shut) <= 1

        def closing(y: Cell, deadline: int) -> frozenset:
            """Danger groups that can close ``y`` by ``deadline``. ``arrival``
            (heading-aware tracks / predictions) can be earlier than a group's
            plain flood; then the nearest group is blamed, never a phantom
            extra flame (that turned every single-flame corridor into a pincer)."""
            hit = frozenset(i for i, gd in enumerate(group_dist) if gd.get(y, _INF) <= deadline)
            if hit or not group_dist:
                return hit or frozenset({-1})
            return frozenset({min(range(len(group_dist)), key=lambda i: group_dist[i].get(y, _INF))})

        def beyond(y: Cell, t: int, own: frozenset) -> frozenset | None:
            """None if some corridor leaving junction ``y`` (other than the one
            with ends ``own``) can be cleared before a flame closes its far end
            when the player stands on ``y`` at tick ``t``; else the flames
            closing them all."""
            shut: frozenset = frozenset()
            for n in graph.adj.get(y, ()):
                if n in pocket or n == y or n in contact:
                    continue
                ends2 = chain.get(n)
                if ends2 is None:
                    if sum(1 for k in graph.adj.get(n, ()) if k not in pocket) >= 3:
                        far, dist = n, 1     # adjacent junction
                    else:
                        return None      # pure cycle / unclassified: open
                else:
                    if frozenset(z for z, _ in ends2) == own:
                        continue         # the corridor we are leaving
                    others = [(z, dz) for z, dz in ends2 if z != y]
                    if not others:
                        return None      # loop back to y: room to run
                    far, dz = min(others, key=lambda e: e[1])
                    dist = 1 + dz
                deadline2 = t + dist + exit_slack
                if arrival.get(far, _INF) > deadline2:
                    return None
                shut |= closing(far, deadline2)
            return shut or None
        near1 = {n for f in frozen for n in eadj.get(f, ())}
        near2 = {m for n in near1 for m in eadj.get(n, ())} - near1

        total = len(_flood(graph.adj, {p: 0}, contact))
        need = min(ESCAPE_ROOM, max(1, total // 2))
        static = graph.dist_from(p)

        cov_all = (state.pellets | state.bonuses) - {p}
        reach_cov = frozenset(c for c in cov_all if c in static)
        self.unreachable = cov_all - reach_cov
        pickups = frozenset(c for c in state.powerups if c in static and c not in contact and c != p)
        # A blue flame still shown on a cell the player already reached was
        # not eaten (recognition or game rule differs): stop circling it
        # until it leaves that cell.
        # Lag lead (fresh v8 core): ``p`` is the input-lag FORECAST cell but a
        # flame is its last OBSERVED cell. In a tail chase the forecast reaches
        # or passes that stale cell; the flame was then dropped (``c == p`` /
        # ``_uneaten``) and the planner turned back for food, losing the chase
        # (QA-v7 blue_moving@330). A moving flame (heading known from the last
        # edible frame) on the forecast cell, or behind it on the player's own
        # path going the same way, is still ahead: its onward cells are hunted
        # instead. Never the cell behind the player (no reversal); head-on
        # meetings and still flames are unchanged; every gate below applies.
        chased, lead = self._lag_lead(state, graph, edible_all, p)
        self.lead_targets = lead
        self._uneaten &= edible_all
        self._uneaten |= (edible_all - chased) & set(list(self._history)[-4:-1])
        edible = frozenset(c for c in edible_all
                           if c in static and c not in state.hazards and c != p and c not in self._uneaten
                           and c not in chased)
        edible |= frozenset(c for c in lead if c in static and c not in contact and c not in state.hazards
                            and c not in predictions and c != p)
        kinds = dict(getattr(state, "powerup_kinds", None) or ())
        flame_groups = _groups(moving, state)
        gap_p = enemy_dist.get(p, _INF)
        pressure = 0.0 if not moving and not predictions else \
            max(0.0, min(1.0, (PRESSURE_RADIUS - gap_p) / (PRESSURE_RADIUS - 2)))

        # Objective / danger checks on the remembered destination and route.
        if self.destination is not None and self.strategy == "coverage":
            if self.destination not in reach_cov and self.destination not in pickups \
                    and self.destination not in edible:
                # The kept tour stays: ``_kept_tour`` re-validates it (it must
                # still pass every remaining dot from the player's cell).
                self._drop("destination collected or gone", keep_tour=True)
            elif self.route:
                if p in self.route:
                    rem = self.route[self.route.index(p) + 1:]
                else:
                    rem = self.route
                for i, cell in enumerate(rem, start=1):
                    if cell not in graph.adj or cell in contact or enemy_dist.get(cell, _INF) <= min(i, REACH_CAP):
                        self._drop("danger on route")
                        break

        moves: list[_Move] = []
        for d in _DIRS:
            n = state.neighbor(p, d)
            if n is None or n not in graph.adj or n in contact or n in predictions or enemy_dist.get(n, _INF) <= 1:
                continue
            arrive, parent = _race_fast(graph.adj, n, 1, enemy_dist, REACH_CAP, contact)
            moves.append(_Move(d, n, len(arrive), enemy_dist.get(n, _INF), arrive, parent))
        if not moves:
            self._drop("trapped")
            what = "walls, hazards and enemy reach" if state.hazards else "walls and enemy reach"
            return Plan(None, (), f"trapped: no move avoids {what}")

        osc = self._oscillation_cell()
        coverage_mode = self.strategy == "coverage"
        pincer = coverage_mode and threatened
        free_cache: dict[tuple[Cell, int], int] = {}

        def free(c: Cell, t: int) -> int:
            v = free_cache.get((c, t))
            if v is None:
                v = free_cache[(c, t)] = _free_region(graph.adj, c, t, enemy_dist, contact, FREE_LIMIT)
            return v

        if pincer:
            for m in moves:
                m.free = free(m.cell, 1)

        def stability(m: _Move) -> int:
            return 0 if m.direction == state.direction else 2 if m.direction == state.direction.opposite else 1

        # ---- candidate (move, target) pairs: nearest dots plus bonuses/pickups
        specials = state.bonuses | pickups
        dest = self.destination if coverage_mode else None
        kept = self._kept_tour(p, graph, reach_cov) if coverage_mode else None
        if coverage_mode and reach_cov:
            kept = self._refine_tour(p, graph, reach_cov, kept, threatened)
        kept_target: Cell | None = None
        kept_after = 0
        # Kept (locally optimised) dot order: the reference every candidate's
        # tail is measured against (see ``_kept_order_tail``).
        korder: list[int] = []
        if kept is not None:
            korder = _first_visits((graph.index[c] for c in kept), {graph.index[c] for c in reach_cov})
            for i, cell in enumerate(kept):
                # A pickup the kept walk passes before its next dot is the
                # real next objective (walking there collects it anyway).
                if cell in reach_cov or cell in pickups:
                    # Cells before the first dot hold no dots, so any route to
                    # kept_target followed by the rest is a complete walk.
                    kept_target, kept_after = cell, len(kept) - i - 1
                    break
        per_move = TOUR_CANDIDATES if coverage_mode else PELLET_CANDIDATES
        # fresh-v8 FRESH-REQ-5: corridor head-on. ``corridor_ok`` leaves a
        # single flame to the capped race, which only checks that the player
        # reaches each route cell first -- not that it can get back out after
        # eating with a delayed reversal while the flame keeps closing at 2
        # cells/tick. Reproduced (reviewer live-physics A t96): turn into a
        # branchless row toward a verified flame 6 walking cells away for a
        # pellet, reversal too late, head-on death. Food via such a first step
        # is refused; blue flames and flee are unaffected.
        head_tracks: tuple = ()
        if HEAD_ON_GUARD and threatened:
            from .maze_motion import verified_tracks
            head_tracks = tuple(verified_tracks(state))
        head_lag = max(0, int(getattr(state, "control_lag_ticks", 1) or 0))

        def head_on(m: _Move) -> bool:
            if not head_tracks:
                return False
            prev, cur, path = p, m.cell, []
            for _ in range(HEAD_ON_SCAN):
                path.append(cur)
                nb = graph.enemy_adj.get(cur, ())
                if len(nb) != 2 or prev not in nb:
                    break                    # junction (a branch) or dead end ends the corridor
                prev, cur = cur, (nb[0] if nb[1] == prev else nb[1])
            idx = {c: i for i, c in enumerate(path)}
            for t in head_tracks:
                j = idx.get(t.lead)
                if j is None:
                    continue
                toward = path[j - 1] if j > 0 else p
                if state.neighbor(t.lead, t.heading) == toward and (j + 1) / 2 <= head_lag + 1 + HEAD_ON_MARGIN:
                    return True
            return False

        pairs: list[_Candidate] = []
        for m in moves:
            if m.room < need:
                continue
            m_head_on = head_on(m)
            arr = m.arrive
            pool = sorted((arr[c], c) for c in reach_cov if c in arr)[:per_move]
            pool += sorted((arr[c], c) for c in state.bonuses if c in arr)[:EXTRA_CANDIDATES]
            # A row of nearer diamonds must not exclude a utility pickup.
            pool += sorted((arr[c], c) for c in pickups if c in arr)[:EXTRA_CANDIDATES]
            # Edible blue flames: every one reachable inside the race region.
            pool += sorted((arr[c], c) for c in edible if c in arr)
            for extra in (dest, kept_target):
                if extra is not None and extra in arr:
                    pool.append((arr[extra], extra))
            for t, c in dict.fromkeys(pool):
                route = _path(m.parent, m.cell, c)
                risk = 0.0
                for cell in route:
                    # Walking distance over walls (wrap aware), never geometric.
                    # Soft cost only (never an exclusion): removing it lost a
                    # 3-flame survival in the bounded benchmark (see report).
                    gap = enemy_dist.get(cell, _INF)
                    risk += RISK_NEAR if gap <= 2 else RISK_MID if gap <= 4 else 0.0
                    if cell in near1:
                        risk += 1.5
                    elif cell in near2:
                        risk += 0.5
                    if coverage_mode and gap < _INF:
                        # Time-aware: the capped race admits cells a flame
                        # could reach first (uncapped) once t > REACH_CAP.
                        # Charge each route cell by its arrival margin.
                        margin = gap - arr[cell]
                        if margin < len(MARGIN_RISK):
                            risk += MARGIN_RISK[max(0, margin)]
                # Blue orbs (``bonuses``) are MANDATORY collectibles like dots,
                # only labelled differently; power-ups are effect icons only.
                kind = ("blue flame" if c in edible else "power-up" if c in pickups
                        else "blue orb" if c in state.bonuses else "pellet")
                if m_head_on and kind != "blue flame":
                    self.head_on_rejects = getattr(self, "head_on_rejects", 0) + 1
                    continue
                pairs.append(_Candidate(c, m, t, route, risk, kind))

        cands: list[_Candidate] = []
        index = graph.index
        dot_idx = {index[c] for c in reach_cov} if coverage_mode else set()
        escapes: dict[tuple[Cell, int], bool] = {}
        tails: dict[tuple[Cell, Cell, frozenset[Cell]], tuple[int, tuple[Cell, ...]]] = {}
        korder_tails: dict[tuple[Cell, frozenset[Cell]], tuple[int, list[int]]] = {}
        self.deferred: set[Cell] = set()
        self.rejected: dict[Cell, str] = {}   # diagnostics: why a candidate target was dropped
        branch_items: dict[Cell, list[Cell]] = {}
        if threatened and pocket:
            for x in reach_cov | pickups | edible:
                info = pocket.get(x)
                if info is not None:
                    branch_items.setdefault(info[2], []).append(x)
        D = graph.matrix() if branch_items else None

        def trip_ok(cand: _Candidate) -> float | None:
            """Entry/exit budget. None = refused: some route cell or the target
            itself would not get back out of its dead-end pocket / corridor
            before a flame can close it (reversal/turn cost in ``exit_slack``).
            Otherwise the extra cost: 0 if the whole rest of the target's
            branch can be cleared in the same excursion, else the walk back
            in that a later visit will cost (2 x depth) -- a preference for
            one-visit clearing, not a veto that leaves a big branch forever."""
            arr = cand.move.arrive
            soft = 0.0
            for cell in cand.route[:-1]:
                if cell in pocket or cell in chain:
                    s = exit_status(cell, arr[cell])
                    if s == 2:
                        return None
                    if s == 1:
                        soft = PINCER_TRAP_COST
            c = cand.target
            extra = 0
            info = pocket.get(c)
            if info is not None and D is not None:
                e, depth, root = info
                on_route = set(cand.route)
                ci, ei = index[c], index[e]
                far = [D[ci][index[x]] + D[index[x]][ei] for x in branch_items.get(root, ())
                       if x not in on_route]
                if far:
                    extra = max(0, max(far) - depth)
            s = exit_status(c, cand.t, extra)
            if s == 0:
                return soft
            if s == 1:
                return max(soft, PINCER_TRAP_COST)
            if extra:
                # Partial visit: the player must turn round mid-pocket, not at
                # its wall, and a late reversal overshoots deeper (observed:
                # 2 cells past the target before the reversal acted).
                s = exit_status(c, cand.t, 2 * exit_slack)
                if s != 2:
                    return PARTIAL_BRANCH_COST * info[1] + (PINCER_TRAP_COST if s == 1 else soft)
            return None

        self._debug_exit = (exit_ok, trip_ok, group_dist, arrival)   # diagnostics hook
        for cand in pairs:
            c = cand.target
            revisit = 0.0
            if threatened:
                ok = escapes.get((c, cand.t))
                if ok is None:
                    after, _ = _race_fast(graph.adj, c, cand.t, enemy_dist, REACH_CAP, contact)
                    ok = escapes[(c, cand.t)] = len(after) >= need
                if not ok:
                    self.rejected[c] = "escape"
                    continue  # no way out after eating
                if pocket or chain:
                    trip = trip_ok(cand)
                    if trip is None:
                        self.rejected[c] = "exit"
                        self.deferred.add(c)
                        continue  # would not get back out of a dead end / corridor in time
                    revisit = trip
            tail = 0
            if cand.kind == "blue flame":
                # Top priority: ranked only among edible flames by arrival,
                # time-aware risk and pincer room (no tour tail).
                cand.score = cand.t + cand.risk
                if pincer:
                    deficit = PINCER_ROOM - min(free(c, cand.t), cand.move.free)
                    if deficit > 0:
                        cand.score += PINCER_WEIGHT * deficit
                if c == dest:
                    cand.score -= COMMIT_BONUS
                cand.tail_len = 0  # type: ignore[attr-defined]
                cands.append(cand)
                continue
            if coverage_mode:
                prev = cand.route[-2] if len(cand.route) > 1 else p
                eaten = frozenset(cand.route) & reach_cov
                hit = tails.get((c, prev, eaten))
                if hit is None:
                    left = dot_idx.difference(index[e] for e in eaten)
                    cells = graph.cells
                    best_walk = min((_greedy_tour(graph, index[c], left, heading=index[prev], mode=k)
                                     for k in TOUR_POLICIES), key=len)
                    walk = tuple(cells[i] for i in best_walk)
                    hit = tails[(c, prev, eaten)] = (len(walk), walk)
                tail, cand.tail = hit
                # Unbiased tail: the kept order is locally optimised while the
                # greedy rollout is not, so comparing a kept target's tail to
                # other targets' greedy tails charged every other target
                # (pickups especially) the optimisation gap, often more than a
                # pickup's whole value. Each target also gets the kept order's
                # walk from it (dots eaten on its route removed).
                if korder:
                    kkey = (c, eaten)
                    k_hit = korder_tails.get(kkey)
                    if k_hit is None:
                        k_hit = korder_tails[kkey] = _kept_order_tail(
                            graph, index[c], korder, {index[e] for e in eaten})
                    if k_hit[0] < tail:
                        tail, cand.tail, cand.rest = k_hit[0], (), k_hit[1]
                if c == kept_target and kept_after <= tail:
                    tail, cand.tail, cand.rest = kept_after, kept[len(kept) - kept_after:], None  # type: ignore[index]
                    cand.kept = True
            value = 0.0
            if c in state.bonuses:
                value += BONUS_DETOUR if coverage_mode else BONUS_VALUE
            if c in pickups:
                value += self._power_value(kinds.get(c, "freeze"), pressure, flame_groups,
                                           len(reach_cov), gap_p, state, cell=c, enemy_dist=enemy_dist)
            cand.score = cand.t + cand.risk + TAIL_WEIGHT * tail - value + revisit
            if pincer:
                deficit = PINCER_ROOM - min(free(c, cand.t), cand.move.free)
                if deficit > 0:
                    cand.score += PINCER_WEIGHT * deficit
            if c == dest:
                cand.score -= COMMIT_BONUS
            if osc is not None and cand.move.cell == osc:
                cand.score += OSCILLATION_PENALTY
            cand.tail_len = tail  # type: ignore[attr-defined]
            cands.append(cand)
        self.last_candidates = cands
        # Power-up deferral: a pursued power-up that is no longer safely
        # reachable is held for PICKUP_RETRY_STEPS player steps (no flip-flop),
        # then retried every tick until it is safe again or gone.
        if prev_dest in pickups and not any(k.target == prev_dest for k in cands):
            self._pickup_hold[prev_dest] = self._tick + PICKUP_RETRY_STEPS
        self._pickup_hold = {c: t for c, t in self._pickup_hold.items() if c in pickups and t >= self._tick}

        note = f"; {len(self.unreachable)} unreachable dots ignored" if self.unreachable else ""
        if cands:
            # User objective order (lexicographic, not a scalar trade-off):
            # 1 eat edible blue flames, 2 survive (every candidate here already
            # passed the hard gates, capped race, escape and entry/exit timing),
            # 3 collect ALL safe reachable actual power-ups, 4 minimum total
            # remaining mandatory route (dots + blue orbs).
            hunt = [k for k in cands if k.kind == "blue flame"]
            pups = [] if hunt or not self.POWER_TIER else [k for k in cands if k.kind == "power-up"
                                                          and self._pickup_hold.get(k.target, -1) < self._tick]
            if not self.POWER_TIER:
                # v11: powers compete inside the scalar score (bounded detour by kind/context,
                # ``_power_value``); a held power-up is not pursued while held.
                cands = [k for k in cands if k.kind != "power-up"
                         or self._pickup_hold.get(k.target, -1) < self._tick] or cands
            tier = hunt or pups
            if tier is pups and pups:
                pick = min(pups, key=lambda k: (k.t + k.risk - (COMMIT_BONUS if k.target == dest else 0.0),
                                                k.score, -k.move.room, stability(k.move),
                                                _DIRS.index(k.move.direction), k.target))
            else:
                pick = min(tier or cands, key=lambda k: (k.score, -k.move.room, stability(k.move),
                                                         _DIRS.index(k.move.direction), k.t, k.target))
            if hunt:
                # Chase without disturbing the kept coverage tour (re-validated
                # next tick from wherever the chase leaves the player).
                if pick.target != self.destination:
                    if self.destination is not None:
                        self.replans += 1
                    self.last_replan = f"hunt blue flame at {pick.target}"
                self.destination, self.route = pick.target, pick.route
                more = f"; {len(edible) - 1} more edible" if len(edible) > 1 else ""
                return Plan(pick.move.direction, pick.route,
                            f"eat blue flame in {len(pick.route)} steps (cost {pick.t + pick.risk:.1f}){more}{note}")
            if pick.target != self.destination:
                if self.destination is not None:
                    self.replans += 1
                    self.last_replan = f"switched to better {pick.kind} at {pick.target}"
                else:
                    why = f"{self._dropped} -> " if self._dropped else ""
                    self.last_replan = f"{why}new {pick.kind} at {pick.target}"
            self.destination, self.route = pick.target, pick.route
            if pick.rest is not None:
                walk = _order_walk(graph, index[pick.target], pick.rest)
                pick.tail = tuple(graph.cells[i] for i in walk)
            if coverage_mode:
                self.tour, self._tour_from, self._tour_graph = pick.route + pick.tail, p, graph
                self._tour_done = self._tour_done and pick.kept
                note = f"; tour {len(self.tour)} steps{note}"
            return Plan(pick.move.direction, pick.route,
                        f"{pick.kind} in {len(pick.route)} steps (cost {pick.t + pick.risk:.1f}){note}")

        # ---- no safe target: flee / wander
        if self.destination is not None:
            self._drop("no safe target")
        self.tour = ()
        roomy = [m for m in moves if m.room >= need]

        def exit_margin(x: Cell) -> int:
            """Ticks to spare getting out of x's pocket/corridor (large if none)."""
            info = pocket.get(x)
            if info is not None:
                return arrival.get(info[0], _INF) - (1 + info[1])
            ends = chain.get(x)
            if ends:
                return max(arrival.get(y, _INF) - (1 + dy) for y, dy in ends)
            return _INF

        lag = max(0, int(getattr(state, "control_lag_ticks", 1) or 0))
        close_gap = 2 + lag   # flame this near the next cell: a delayed key cannot save a wrong guess

        def steady(m: _Move) -> bool:
            return exit_ok(m.cell, 1) and m.gap > close_gap

        # Durable escape (review R-3): a reversal acts ``lag`` cells late and
        # spends the lead it was meant to buy, so while carrying on along the
        # heading is still a steady escape, a reversal must win by a margin.
        ahead = next((m for m in moves if m.direction == state.direction), None)
        keep_heading = ahead is not None and steady(ahead) and (ahead.room >= need or not roomy)

        cap_cache: dict[Cell, int] = {}

        def capture_time(c: Cell) -> int:
            """Worst-case ticks until capture after stepping onto ``c``: the
            latest flame arrival over cells the player reaches strictly first
            (its whole free region, walking distance incl. wrap). Inside a
            pocket this is the flames' arrival at its far end."""
            v = cap_cache.get(c)
            if v is None:
                best, seen, frontier = arrival.get(c, _INF), {c}, [c]
                t = 1   # the move's cell is reached on tick 1
                while frontier and len(seen) < 600:
                    t += 1
                    nxt = []
                    for a in frontier:
                        for n in graph.adj.get(a, ()):
                            if n in seen or n in contact:
                                continue
                            arr_n = arrival.get(n, _INF)
                            if t >= arr_n:
                                continue
                            seen.add(n)
                            best = max(best, arr_n)
                            nxt.append(n)
                    frontier = nxt
                v = cap_cache[c] = int(min(best, 99))
            return v

        def flee_key(m: _Move) -> tuple:
            if not coverage_mode:  # legacy ordering
                return (-m.room, -min(m.gap, 50), stability(m), _DIRS.index(m.direction))
            # Never flee deeper into a dead end / corridor the flames close
            # first when another move keeps an exit; if none does, the move with
            # the most time to get out wins. Next, never step toward a flame
            # already within the control-lag window when another move does not.
            # A reversal acts ``lag`` cells late: it spends that much margin.
            pen = self._visit_penalty(m.cell) + (OSCILLATION_PENALTY if m.cell == osc else 0.0)
            if DURABLE_FLEE:
                rev = (1 + lag) if stability(m) == 2 else 0
                trap = (0, 0) if exit_ok(m.cell, 1) else (1, -(capture_time(m.cell) - rev))
                trap = trap + (0 if m.gap > close_gap else 1,)
                if keep_heading and stability(m) == 2:
                    pen += FLEE_REVERSE_COST * (1 + lag)
            else:
                trap = (0, 0, 0) if exit_ok(m.cell, 1) else (1, -min(exit_margin(m.cell), 50), 0)
            fr = min(m.free, FREE_LIMIT) if pincer else 0
            if roomy:
                return trap + (-(m.room + FLEE_GAP_WEIGHT * min(m.gap, 10) + FLEE_FREE_WEIGHT * fr) + pen,
                               stability(m), _DIRS.index(m.direction))
            return trap + (-(m.room + FLEE_FREE_WEIGHT * fr), -min(m.gap, 50), pen, stability(m),
                           _DIRS.index(m.direction))

        pick_m = min(roomy or moves, key=flee_key)
        self.last_flee = [(m.direction.name, m.cell, m.room, m.gap, flee_key(m)) for m in moves]
        self.route = (pick_m.cell,)
        if not roomy:
            why = f"cornered: best escape region {pick_m.room} cells"
        elif threatened or state.enemies:
            why = "flee: no pellet with a safe exit"
        else:
            why = "wander: no reachable pellet"
        return Plan(pick_m.direction, (pick_m.cell,), why + note)


def choose_maze_move(state: MazeState) -> Plan:
    """Stateless compatibility planner (one ``MazePlanner("greedy")`` decision).

    Hard rule: never step onto a wall/hazard/enemy (frozen included), onto a
    predicted enemy cell, or onto a cell a moving enemy can reach in one tick.
    For each remaining move (reversing allowed) the race region is computed
    (see ``_race``); a move "has an escape" when that region holds at least
    ESCAPE_ROOM cells (or half the open area). Escaping moves take the
    cheapest nearby target whose end still leaves an escape, with cells close
    to moving enemies penalised and bonuses/freeze pickups credited. With no
    such target it flees to the biggest region; with no safe move at all it
    returns ``Plan(None)`` (fail closed). On states without the optional IQOS
    fields this reproduces the original nearest-pellet behaviour. It is a
    heuristic, not a guarantee; ``MazePlanner()`` adds the coverage rollout,
    destination commitment and anti-oscillation memory.
    """
    return MazePlanner("greedy").choose(state)


# ------------------------------------------------------------------------- fixture

class MazeGame:
    """Deterministic, locally generated pellet maze with wandering enemies.

    Original layout: a braided (dead-end-free) random maze with extra
    shortcuts, carved on the odd lattice inside a border wall (with even
    dimensions the last inner row/column stays solid). Every open cell except
    the start holds a pellet. The player moves one cell per step and keeps its
    heading when a requested turn is blocked; walls block rather than kill.
    Enemies start far from the player and move on two of every three steps,
    chasing with probability ``chase``. Touching an enemy sets ``alive`` to
    False; eating every pellet sets ``won``. ``step`` returns True while the
    step ran and the player survived, False once the game is over. Frames
    draw enemies over pellets, so pellets under enemies are not visible.
    """

    LOOP_CHANCE = 0.2

    def __init__(self, seed: int = 1, cols: int = 20, rows: int = 20,
                 enemy_count: int = 3, chase: float = 0.5):
        if cols < 7 or rows < 7:
            raise ValueError("cols and rows must be >= 7")
        self.seed, self.cols, self.rows = seed, cols, rows
        self.enemy_count, self.chase = enemy_count, chase
        self.reset()

    # -- generation
    def _carve(self) -> set[Cell]:
        rng = self.rng
        lattice = [(x, y) for y in range(1, self.rows - 1, 2) for x in range(1, self.cols - 1, 2)]
        lat = set(lattice)
        open_: set[Cell] = {lattice[0]}
        stack = [lattice[0]]
        while stack:
            x, y = stack[-1]
            nbrs = [(x + 2 * dx, y + 2 * dy, dx, dy) for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0))
                    if (x + 2 * dx, y + 2 * dy) in lat and (x + 2 * dx, y + 2 * dy) not in open_]
            if not nbrs:
                stack.pop()
                continue
            nx, ny, dx, dy = rng.choice(nbrs)
            open_ |= {(x + dx, y + dy), (nx, ny)}
            stack.append((nx, ny))
        # Braid: knock through a wall at every dead end so corridors form loops.
        for x, y in lattice:
            exits = [(dx, dy) for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)) if (x + dx, y + dy) in open_]
            if len(exits) <= 1:
                cand = [(dx, dy) for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0))
                        if (x + dx, y + dy) not in open_ and (x + 2 * dx, y + 2 * dy) in lat]
                if cand:
                    dx, dy = rng.choice(cand)
                    open_.add((x + dx, y + dy))
        # Extra shortcuts so few regions hang off a single chokepoint.
        for x, y in lattice:
            for dx, dy in ((1, 0), (0, 1)):
                if (x + 2 * dx, y + 2 * dy) in lat and (x + dx, y + dy) not in open_ \
                        and rng.random() < self.LOOP_CHANCE:
                    open_.add((x + dx, y + dy))
        return open_

    def reset(self) -> None:
        self.rng = random.Random(self.seed)
        open_ = self._carve()
        self.walls = {(x, y) for y in range(self.rows) for x in range(self.cols)} - open_
        self.player: Cell = (1, 1)
        self.direction = Direction.RIGHT
        dist = _bfs(self._blank(), [self.player])
        # Enemies start far away and spread apart (deterministic farthest-point picks).
        min_start = max(6, (self.cols + self.rows) // 3)
        far = sorted((c for c, d in dist.items() if d >= min_start), key=lambda c: (-dist[c], c))
        self.enemies: list[Cell] = []
        self.enemy_dirs: list[Direction] = []
        for _ in range(self.enemy_count):
            if not far:
                break
            if self.enemies:
                ed = _bfs(self._blank(), self.enemies)
                pick = max(far, key=lambda c: (min(ed.get(c, 0), dist[c]), c))
            else:
                pick = far[0]
            far.remove(pick)
            self.enemies.append(pick)
            self.enemy_dirs.append(Direction.LEFT)
        self.pellets = set(open_) - {self.player}
        self.score = self.steps = 0
        self.alive = True
        self.won = False

    def _blank(self) -> MazeState:
        return MazeState(self.cols, self.rows, self.player, walls=frozenset(self.walls))

    def state(self) -> MazeState:
        return MazeState(self.cols, self.rows, self.player, frozenset(self.pellets),
                         frozenset(self.walls), frozenset(self.enemies), self.direction, False)

    # -- dynamics
    def _move_enemies(self) -> None:
        if (self.steps % 3) == 2:
            return  # enemies rest one step in three
        base = self._blank()
        toward = _bfs(base, [self.player])
        taken: set[Cell] = set()
        for i, (pos, cur) in enumerate(zip(self.enemies, self.enemy_dirs)):
            moves = [(d, base.neighbor(pos, d)) for d in _DIRS]
            moves = [(d, n) for d, n in moves if base.passable(n) and n not in taken]
            if not moves:
                taken.add(pos)
                continue
            forward = [m for m in moves if m[0] != cur.opposite] or moves
            if self.rng.random() < self.chase:
                d, n = min(forward, key=lambda m: (toward.get(m[1], _INF), _DIRS.index(m[0])))
            else:
                d, n = self.rng.choice(forward)
            self.enemies[i], self.enemy_dirs[i] = n, d
            taken.add(n)

    def step(self, direction: Direction | None) -> bool:
        """Advance one tick. Returns True if the step ran and the player is alive."""
        if not self.alive or self.won:
            return False
        base = self._blank()
        if direction is not None and base.passable(base.neighbor(self.player, direction)):
            self.direction = direction
        nxt = base.neighbor(self.player, self.direction)
        old = self.player
        if base.passable(nxt):
            self.player = nxt  # type: ignore[assignment]
        self.steps += 1
        if self.player in self.enemies:
            self.alive = False
            return False
        if self.player in self.pellets:
            self.pellets.discard(self.player)
            self.score += 1
        before = list(self.enemies)
        self._move_enemies()
        for b, a in zip(before, self.enemies):
            if a == self.player or (b == self.player and a == old):
                self.alive = False
                return False
        if not self.pellets:
            self.won = True
        return True

    # -- rendering
    def frame(self, cell_size: int = 24, palette: Mapping[str, Any] | None = None) -> np.ndarray:
        colors = {k: tuple(int(v) for v in c) for k, c in (palette or MAZE_PALETTE).items()}
        colors.setdefault("enemy", DEFAULT_ENEMY)
        cs = int(cell_size)
        if cs < 4:
            raise ValueError("cell_size must be >= 4")
        im = Image.new("RGB", (self.cols * cs, self.rows * cs), colors["background"])
        draw = ImageDraw.Draw(im)
        m = max(1, cs // 12)
        for x, y in self.walls:
            draw.rectangle((x * cs + m, y * cs + m, (x + 1) * cs - 1 - m, (y + 1) * cs - 1 - m), fill=colors["wall"])
        size = max(3, round(cs * 0.4))
        off = (cs - size) // 2
        for x, y in self.pellets:
            box = (x * cs + off, y * cs + off, x * cs + off + size - 1, y * cs + off + size - 1)
            (draw.ellipse if size >= 6 else draw.rectangle)(box, fill=colors["food"])
        pm = max(1, cs // 8)
        for x, y in self.enemies:
            draw.rounded_rectangle((x * cs + pm, y * cs + pm, (x + 1) * cs - 1 - pm, (y + 1) * cs - 1 - pm),
                                   radius=max(1, cs // 4), fill=colors["enemy"])
        x, y = self.player
        draw.ellipse((x * cs + pm, y * cs + pm, (x + 1) * cs - 1 - pm, (y + 1) * cs - 1 - pm), fill=colors["head"])
        return np.asarray(im).copy()
