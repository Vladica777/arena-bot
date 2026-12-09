"""Adapter: IQOS maze state -> vendored junction-level MCTS (montecarlo_pacman, MIT).

``MctsMazePlanner`` has the ``MazePlanner`` API (``choose(state) -> Plan``, ``reset()``,
``unreachable``/``replans``/... delegated to the legacy planner). The legacy coverage
planner always runs (unchanged cost and tour memory) and its plan is returned while
the gate is off. The gate turns on when a moving normal flame is within walking
distance ``enter_radius`` or an edible blue flame is present (hysteresis: off again
beyond ``exit_radius`` with no edible for ``edible_hold_s``). While on, the vendored
open-loop MCTS (upstream useGhostPositions=false mode) searches a small stochastic
forward model of the CURRENT observation:

* static per map: integer cells, per-direction neighbour tables (player: walls and
  hazards blocked; flames: walls only; ``state.neighbor`` so tunnels wrap),
  all-pairs walking distances, and DIRECTED non-reversing flame reach per
  (cell, heading) -> target (the model's own flame dynamics);
* required dots = ``pellets | bonuses`` (small blue orbs are required pellets);
* DANGER WINS exactly as MazePlanner.choose: edible = edible_enemies - enemies,
  frozen = frozen_enemies - edible, moving = enemies - frozen;
* moving flames never reverse (recorded); heading from verified tracks, else
  sampled; speed sampled from {1.0, 0.9} x player; chase probability sampled from
  a fixed range (unknown ghost logic, fixed before any A/B);
* frozen flames: stationary and lethal; may only thaw into lethal movers, never
  become passable; thaw time lower-bounded by the recorded freeze (>= 7.39 s);
* edible blue flames: stationary (recorded), eat reward, remaining time sampled
  with lower bound 7.39 s minus the elapsed time since the edible ONSET, where the
  onset is the first edible frame minus the CV confirmation and control lag;
  seconds -> ticks with the measured player cell period; contact after expiry =
  death; eaten flames stay gone (horizon ~3 s < recorded 4.85 s no-respawn);
* freeze pickup: moving flames become stationary edible for a sampled duration
  (lower bound 7.39 s); heart/'utility' pickups: value only, NO protection;
  unknown icons are hazards (walls for the player);
* bounded playouts, death penalty anywhere, completion reward, leaf term
  -alpha * walking distance to the nearest remaining required dot (one deviation).

Search structure (upstream MyPacMan/isAtNode): the tree root is the NEXT
decision node along the current heading from the cell where a key sent now acts
(junction, against a wall, or power-pickup node); the root's children are the
moves at that node plus, mid-corridor, the reversal-now child. The tree persists
while the player travels the corridor toward that node and is discarded once the
node is passed (upstream discardTreeOnDecision) or a verified flame heading appears or
changes (statistics are conditional on the heading belief). Between nodes the planner
keeps the current heading unless continuing fails the root hard rule (imminent
contact; emergency reversal, D9'). Root move at a node = upstream max(mean + evaluator bonus)
among moves passing the hard rule; the three upstream evaluators are ported.

Compute accountant: every DISTINCT observed scene adds a fixed number of
simulations (``call_sims``) to the persistent tree, seeded from the scene CONTENT
(crc32), so the decision is a function of the observation sequence only (not of
frame rate, display, window size, object ids or machine speed). Repeat frames and
same-frame commit replans reuse the tree at zero cost. A token bucket on
observation time caps the long-run CPU at ``cpu_share`` (charged
``call_sims x sim_cost_s``); the thread CPU clock is only an emergency abort at
``abort_s`` (counted in ``stats['overrun']``; tests assert 0).
"""
from __future__ import annotations

import time
import zlib
from collections import deque
from dataclasses import dataclass
from random import Random
from typing import Optional

from .maze import MazePlanner, MazeState
from .model import Cell, Direction, Plan
from .vendor.montecarlo_pacman import GameNode, MonteCarloSimulator, Parameters

__all__ = ["MctsMazePlanner", "MctsConfig"]

_DIRS = (Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)
_DIDX = {d: i for i, d in enumerate(_DIRS)}
_REV = (2, 3, 0, 1)
_BIG = 10 ** 6
_TICK_S = 0.150                       # default player cell period (one recording) until measured
_FREEZE_MIN_S = 7.39                  # recorded freeze/edible indicator lower bound (seconds)
_FREEZE_MIN_TICKS = 49                # = floor(7.39 / 0.150), the default-period lower bound
_REVERSE_NOW = 4                      # root child move code offset: 4 + d = reverse to d at once (mid-corridor)


@dataclass
class MctsConfig:
    # compute accountant
    call_sims: int = 40              # simulations per DISTINCT scene (fixed; calibrated per-call p95 <= 2.5 ms)
    sim_cost_s: float = 0.00006      # charged per simulation (measured mean ~0.05 ms on IQOS boards)
    abort_s: float = 0.0075          # emergency abort per call on thread CPU time (3 x 2.5 ms slice), stats['overrun']
    cpu_share: float = 0.08          # sustained <= 12 ms per 150 ms of observation time while gated on
    bucket_s: float = 0.250          # burst capacity (seconds of charged CPU)
    max_sims_per_tree: int = 600
    sims_per_frame: bool = False     # NOW-1: True = call_sims per new frame of a scene (not frame-count invariant)
    min_root_visits: int = 3         # starvation: fewer total root visits per child
    decision: str = "max_mean"       # upstream bestNode (R2). "veto" (D11) kept as a non-default option.
    death_tol: float = 0.05
    emergency_death: Optional[float] = None   # D9': None = reverse mid-corridor ONLY on imminent contact
                                     # (hard rule). A death-rate trigger (0.5, reviewer draft) was measured:
                                     # cross-tree estimate disagreement -> F4 ABAB
    # gate (R5)
    enter_radius: int = 14
    exit_radius: int = 18
    edible_hold_s: float = 2.0
    # model / reward (fixed before A/B)
    horizon: int = 20                # ticks (~3 s at ~150 ms/cell)
    dot_value: float = 10.0
    blue_value: float = 200.0
    pickup_value: float = 50.0       # upstream power-pill score
    leaf_alpha: float = 2.0          # per cell to nearest remaining required dot at the horizon
    chase: tuple[float, float] = (0.3, 0.9)
    speeds: tuple[float, ...] = (1.0, 0.9)
    extra_ticks: int = 40            # sampled spread above the evidence lower bounds
    confirm_frames: int = 1          # production CV trusts blue from the 2nd consecutive frame (track rule)
    # upstream evaluators (defaults kept)
    ghost_bonus: float = 400.0
    pill_bonus: float = 200.0
    pp_distance: int = 10
    pp_penalty: float = 300.0


class _Map:
    """Static graph for one board (cached per walls/hazards/size/wrap)."""

    def __init__(self, state: MazeState):
        w, h = state.width, state.height
        walls, hazards = state.walls, state.hazards
        cells = [(x, y) for y in range(h) for x in range(w) if (x, y) not in walls]
        self.cells = cells
        self.index = {c: i for i, c in enumerate(cells)}
        n = len(cells)
        self.enb = [[-1] * 4 for _ in range(n)]
        self.pnb = [[-1] * 4 for _ in range(n)]
        for i, c in enumerate(cells):
            for k, d in enumerate(_DIRS):
                m = state.neighbor(c, d)
                if m is None or m in walls or m == c:
                    continue
                j = self.index[m]
                self.enb[i][k] = j
                if c not in hazards and m not in hazards:
                    self.pnb[i][k] = j
        self.pexits = [tuple(k for k in range(4) if self.pnb[i][k] >= 0) for i in range(n)]
        self.eexits = [tuple(k for k in range(4) if self.enb[i][k] >= 0) for i in range(n)]
        self.junction = [len(e) >= 3 for e in self.pexits]
        # flame options per (cell, heading): non-reverse exits (dead end: reverse); index 4 = unknown heading
        self.fwd = []
        for i in range(n):
            ex = self.eexits[i]
            row = []
            for hd in range(4):
                o = tuple((k, self.enb[i][k]) for k in ex if k != _REV[hd]) or tuple((k, self.enb[i][k]) for k in ex)
                row.append(o)
            row.append(tuple((k, self.enb[i][k]) for k in ex))
            self.fwd.append(row)
        self.pd = self._apsp(self.pnb)
        self.ed = self._apsp(self.enb)
        # reachable cells by (player distance, index): nearest-dot scan with the same tie-break as the
        # bitmask loop, O(rank of the nearest dot) instead of O(#dots) on dense boards
        self.order = [tuple(j for j in sorted(range(n), key=row.__getitem__) if row[j] < _BIG) for row in self.pd]
        # content key: no object ids, no process-dependent hashes
        self.crc = zlib.crc32(repr((w, h, bool(state.wrap), sorted(walls), sorted(hazards))).encode())
        # precomputed once per board (~ the APSP cost): no lazy BFS spikes inside the timed search
        self._rd: dict = {}
        self.rd = [self.reach_to(t) for t in range(n)]

    @staticmethod
    def _apsp(nb):
        n = len(nb)
        out = []
        for s in range(n):
            d = [_BIG] * n
            d[s] = 0
            fr, k = [s], 0
            while fr:
                k += 1
                nx = []
                for u in fr:
                    for v in nb[u]:
                        if v >= 0 and d[v] == _BIG:
                            d[v] = k
                            nx.append(v)
                fr = nx
            out.append(d)
        return out

    def reach_to(self, target: int) -> list:
        """directed reach: ticks for a flame at state (cell c, heading h) -> index c*4+h to reach
        ``target`` moving only along ``fwd`` (never reversing except at dead ends), i.e. exactly the
        forward model's flame dynamics. One reverse BFS per target, memoised per map."""
        r = self._rd.get(target)
        if r is not None:
            return r
        preds = self.__dict__.get("_preds")
        if preds is None:
            n = len(self.cells)
            preds = [[] for _ in range(n * 4)]
            for i in range(n):
                for hd in range(4):
                    for k, j in self.fwd[i][hd]:
                        preds[j * 4 + k].append(i * 4 + hd)
            self._preds = preds
        r = [_BIG] * len(preds)
        fr = [target * 4 + hd for hd in range(4)]
        for s in fr:
            r[s] = 0
        k = 0
        while fr:
            k += 1
            nx = []
            for s in fr:
                for q in preds[s]:
                    if r[q] == _BIG:
                        r[q] = k
                        nx.append(q)
            fr = nx
        self._rd[target] = r
        return r

    def node_ahead(self, p: int, ph: int, node_cells) -> tuple[int, int]:
        """Upstream isAtNode walk: first decision node at/after ``p`` along heading ``ph``
        (junction, against a wall, or power-pickup node). Returns (node cell, cells walked)."""
        steps = 0
        while not (self.junction[p] or self.pnb[p][ph] < 0 or p in node_cells):
            p = self.pnb[p][ph]
            steps += 1
            if steps > len(self.cells):          # straight wrap loop without a node: treat as node
                break
        return p, steps

    def toward(self, p: int, target: int) -> int:
        """Upstream getNextMoveTowardsTarget(PATH): first move on a shortest player path (-1 if none)."""
        best, bd = -1, self.pd[p][target]
        if bd >= _BIG or bd == 0:
            return -1
        for k in self.pexits[p]:
            j = self.pnb[p][k]
            if self.pd[j][target] < bd:
                best, bd = k, self.pd[j][target]
        return best


_MAPS: dict = {}


def _map_for(state: MazeState) -> _Map:
    key = (state.width, state.height, state.wrap, state.walls, state.hazards)
    m = _MAPS.get(key)
    if m is None:
        if len(_MAPS) >= 4:
            _MAPS.pop(next(iter(_MAPS)))
        m = _MAPS[key] = _Map(state)
    return m


# flame modes; flame record = [cell, mode, heading, timer, tracked]
_MOVE, _FROZEN, _EDIBLE, _GONE = 0, 1, 2, 3


class _Model:
    """Forward model (ForwardModel protocol of the vendored simulator)."""
    __slots__ = ("m", "cfg", "p", "ph", "want", "fl", "dots", "picks", "utils", "t", "score", "dead", "won",
                 "chase", "speed", "rng", "freeze_len", "node_cells", "ate_pick", "pre", "root_moves", "pending")

    def copy(self) -> "_Model":
        c = _Model.__new__(_Model)
        c.m, c.cfg, c.p, c.ph, c.want = self.m, self.cfg, self.p, self.ph, self.want
        c.fl = [f[:] for f in self.fl]
        c.dots, c.picks, c.utils, c.t, c.score = self.dots, self.picks, self.utils, self.t, self.score
        c.dead, c.won, c.ate_pick = self.dead, self.won, self.ate_pick
        c.chase, c.speed, c.rng, c.freeze_len = self.chase, self.speed, self.rng, self.freeze_len
        c.node_cells, c.pre, c.root_moves, c.pending = self.node_cells, self.pre, self.root_moves, self.pending
        return c

    # -- protocol
    @property
    def terminal(self) -> bool:
        return self.dead or self.won or self.t >= self.cfg.horizon

    def possible_moves(self):
        if self.pre > 0:                       # mid-corridor root: node moves + reversal-now
            return self.root_moves
        return self.m.pexits[self.p]

    def play(self, move) -> None:
        if self.pre > 0:
            if move >= _REVERSE_NOW:
                self.want = move - _REVERSE_NOW
                self.pre = 0
            else:
                self.pending = move            # walk to the root node first, then turn there
            return
        self.want = move

    def advance_to_node(self) -> None:
        if self.pending is not None:
            for _ in range(self.pre):
                self.want = None
                self.step()
                if self.terminal:
                    self.pending = None
                    self.pre = 0
                    return
            self.want, self.pending, self.pre = self.pending, None, 0
        self.step()
        while not self.terminal and not self._at_node():
            self.step()

    def rollout(self, rng) -> None:
        while not self.terminal:
            if self._at_node() or self._danger_near(3) or self._adjacent_flame():
                self.want = self._policy(rng)
            self.step()

    def _adjacent_flame(self) -> bool:
        """catch-up guard: a lethal flame next to the player (e.g. a slower flame being caught
        from behind) -> the policy runs, which never steps into its current/next-tick cell."""
        row = self.m.ed[self.p]
        for f in self.fl:
            if f[1] <= _FROZEN and row[f[0]] <= 1:
                return True
        return False

    def value(self) -> float:
        v = self.score
        if self.dead:
            v -= 10000.0
        elif self.won:
            v += 10000.0
        elif self.dots:
            v -= self.cfg.leaf_alpha * self._nearest_dot()[1]
        return v

    # -- dynamics
    def _at_node(self) -> bool:
        p = self.p
        if self.m.junction[p] or self.m.pnb[p][self.ph] < 0:   # junction or against wall
            return True
        return p in self.node_cells                              # power-pickup node

    def _reach(self, f, q: int) -> int:
        """Ticks for lethal flame ``f`` to reach cell ``q``: directed non-reversing reach for tracked
        movers, undirected walking distance otherwise (untracked heading, frozen)."""
        if f[1] == _MOVE and f[4] and f[2] >= 0:
            return self.m.rd[q][f[0] * 4 + f[2]]
        return self.m.ed[f[0]][q]

    def _danger_near(self, r: int) -> bool:
        p = self.p
        for f in self.fl:
            if f[1] <= _FROZEN and self._reach(f, p) <= r:
                return True
        return False

    def _nearest_dot(self):
        row = self.m.pd[self.p]
        d = self.dots
        if d.bit_count() > 12:                 # dense: scan cells in distance order (same result)
            for i in self.m.order[self.p]:
                if d >> i & 1:
                    return i, row[i]
            return -1, 0
        best, bd = -1, _BIG
        while d:
            low = d & -d
            i = low.bit_length() - 1
            if row[i] < bd:
                best, bd = i, row[i]
            d ^= low
        return best, (bd if best >= 0 else 0)

    def _next_threat_cells(self) -> set:
        """Cells a lethal flame occupies now or can occupy next tick along its heading (
        covers catch-up contact with slower flames; untracked movers: all neighbours)."""
        m, out = self.m, set()
        for f in self.fl:
            if f[1] > _FROZEN:
                continue
            out.add(f[0])
            if f[1] == _MOVE:
                if f[4] and f[2] >= 0:
                    out.update(j for _, j in m.fwd[f[0]][f[2]])
                else:
                    out.update(j for j in m.enb[f[0]] if j >= 0)
        return out

    def _policy(self, rng) -> int:
        """Host default policy (upstream StarterPacMan not usable): flee a lethal flame that can reach
        us within 5 ticks under the model's own (directed) dynamics, eat a close blue, else nearest
        required dot; 5% random forward move. Never steps into a flame's current/next-tick cell
        when another exit exists."""
        m, p = self.m, self.p
        exits = m.pexits[p]
        if not exits:
            return self.ph
        blocked = self._next_threat_cells()
        free = tuple(k for k in exits if m.pnb[p][k] not in blocked)
        if free:
            exits = free
        close = [f for f in self.fl if f[1] <= _FROZEN and self._reach(f, p) <= 5]
        if close:
            return max(exits, key=lambda k: (min(self._reach(f, m.pnb[p][k]) for f in close),
                                             m.junction[m.pnb[p][k]]))
        if rng.random() < 0.05:
            fw = [k for k in exits if k != _REV[self.ph]] or exits
            return fw[int(rng.random() * len(fw))]
        blues = [f[0] for f in self.fl if f[1] == _EDIBLE and m.pd[p][f[0]] <= 10]
        if blues:
            b = min(blues, key=lambda e: m.pd[p][e])
            return min(exits, key=lambda k: m.pd[m.pnb[p][k]][b])
        tgt, _ = self._nearest_dot()
        if tgt < 0:
            return exits[0]
        pd = m.pd
        return min(exits, key=lambda k: (pd[m.pnb[p][k]][tgt], k == _REV[self.ph]))

    def step(self) -> None:
        m, cfg = self.m, self.cfg
        old = self.p
        if self.want is not None and m.pnb[old][self.want] >= 0:
            self.ph = self.want
        nxt = m.pnb[old][self.ph]
        if nxt >= 0:
            self.p = nxt
        p = self.p
        self.t += 1
        if self._collide(p):
            return
        bit = 1 << p
        if self.dots & bit:
            self.dots ^= bit
            self.score += cfg.dot_value
            if not self.dots:
                self.won = True
                return
        if self.utils & bit:                 # heart/utility: value only, no protection
            self.utils ^= bit
            self.score += cfg.pickup_value
        if self.picks & bit:                 # freeze pickup
            self.picks ^= bit
            self.ate_pick = True
            self.score += cfg.pickup_value
            ln = self.freeze_len
            for f in self.fl:
                if f[1] == _MOVE:
                    f[1], f[3] = _EDIBLE, ln
        rnd, fwd = self.rng.random, m.fwd
        rowp = m.ed[p]                       # undirected graph: ed symmetric
        for f in self.fl:
            mode = f[1]
            if mode == _GONE:
                continue
            if mode != _MOVE:
                f[3] -= 1
                if f[3] <= 0:                # thaw / expiry: becomes a lethal mover in place, heading unknown
                    f[1] = _MOVE
                    f[2] = -1
                    f[4] = False
                continue
            if rnd() > self.speed:
                continue
            pos = f[0]
            opts = fwd[pos][f[2]] if f[2] >= 0 else fwd[pos][4]
            n = len(opts)
            if not n:
                continue
            if n == 1:
                k, j = opts[0]
            elif rnd() < self.chase:
                k, j = opts[0]
                bd = rowp[j]
                for kk, jj in opts:
                    if rowp[jj] < bd:
                        k, j, bd = kk, jj, rowp[jj]
            else:
                k, j = opts[int(rnd() * n)]
            f[0], f[2] = j, k
            if j == p or (pos == p and j == old):
                self.dead = True
                return

    def _collide(self, p: int) -> bool:
        for f in self.fl:
            if f[0] != p:
                continue
            if f[1] == _EDIBLE:
                f[1] = _GONE
                f[0] = -1
                self.score += self.cfg.blue_value
            elif f[1] != _GONE:
                self.dead = True
                return True
        return False


@dataclass
class _Scene:
    m: _Map
    p: int                  # observed player cell (simulations start here)
    land: int               # cell where a key sent now acts (after the forced lag cells)
    forced: int
    ph: int
    flames: list            # (idx, mode, heading, tracked)
    dots: int
    picks: int
    utils: int
    node_cells: frozenset
    danger: frozenset       # root hard rule cells (contact, predictions, next-tick reach of movers)
    root: int               # next decision node at/after land along ph
    pre: int                # cells from land to root
    root_moves: tuple       # children of the root
    tree_key: tuple         # persistent tree identity: map content, root node, heading, scene type
    scene_key: tuple        # exact observation content (predictions excluded)
    seed: int               # crc32 of scene_key
    belief: tuple = ()      # sorted verified flame headings


class _Sampled:
    """Root model for the simulator: every simulation copies a freshly sampled hypothesis.

    ``forced``: cells the player moves along its heading before a key sent now can act
    (``control_lag_ticks - 1``); flames move meanwhile, so these are simulated per sample."""
    __slots__ = ("base", "rng", "cfg", "m", "edible_lb", "frozen_lb", "forced", "freeze_lb")
    terminal = False

    def __init__(self, base: _Model, rng, cfg: MctsConfig, edible_lb: int, frozen_lb: int, forced: int = 0,
                 freeze_lb: int = _FREEZE_MIN_TICKS):
        self.base, self.rng, self.cfg, self.m = base, rng, cfg, base.m
        self.edible_lb, self.frozen_lb, self.forced, self.freeze_lb = edible_lb, frozen_lb, forced, freeze_lb

    def copy(self) -> _Model:
        rng, cfg = self.rng, self.cfg
        g = self.base.copy()
        g.rng = rng
        g.chase = rng.uniform(*cfg.chase)
        g.speed = cfg.speeds[int(rng.random() * len(cfg.speeds))]
        g.freeze_len = rng.randint(self.freeze_lb, self.freeze_lb + cfg.extra_ticks)
        for f in g.fl:
            if f[1] == _FROZEN:
                f[3] = rng.randint(self.frozen_lb, self.frozen_lb + cfg.extra_ticks)
            elif f[1] == _EDIBLE:
                f[3] = rng.randint(self.edible_lb, self.edible_lb + cfg.extra_ticks)
            elif f[2] < 0:     # untracked mover: unknown heading (sampled; policy still treats it undirected)
                ex = self.m.eexits[f[0]]
                f[2] = ex[int(rng.random() * len(ex))] if ex else -1
        pre = g.pre
        g.pre = 0
        for _ in range(self.forced):
            if g.terminal:
                break
            g.want = None
            g.step()
        g.pre = pre
        if not g.dead and not g.won:
            g.t = 0                                  # horizon counts from the first controllable cell
        else:
            g.pre = 0
        return g


class MctsMazePlanner:
    """MazePlanner-compatible facade: legacy tour when calm, vendored MCTS near threats."""

    def __init__(self, config: Optional[MctsConfig] = None, legacy: Optional[MazePlanner] = None,
                 clock=time.thread_time):
        # clock: THREAD CPU time (stats + emergency abort): GIL waits / other threads never count, so the
        # abort only binds on a genuinely runaway search, never because the GUI thread was busy.
        self.cfg = config or MctsConfig()
        self.legacy = legacy or MazePlanner()
        self.clock = clock
        self.reset()

    def reset(self) -> None:
        self.legacy.reset()
        self._tree = None            # [tree_key, MonteCarloSimulator, set(scene_keys searched), belief]
        self._tokens = self.cfg.bucket_s
        self._last_wall: Optional[float] = None
        self._gate = False
        self._decided = 0            # MCTS decisions since the gate turned on
        self._edible_seen: Optional[float] = None   # state.timestamp of last edible observation
        self._edible_since: Optional[float] = None
        self._frozen_since: Optional[float] = None
        self._cell_t: Optional[tuple] = None         # (player cell, timestamp of entry) for the cell period
        self._periods = deque(maxlen=16)
        self._frame_dts = deque(maxlen=16)
        self.stats = dict(calls=0, gated=0, searches=0, sims=0, search_s=0.0, max_call_s=0.0, fallback=0,
                          overrun=0, guard_skips=0, emergency=0, corridor=0, trees=0)
        self.last_mode = "reset"
        self.last_root = None
        self.decision_sims = deque(maxlen=4096)     # diagnostics (R12): root visits per finished tree

    _OWN = frozenset({"cfg", "legacy", "clock", "_tree", "_tokens", "_last_wall", "_gate", "_decided",
                      "_edible_seen", "_edible_since", "_frozen_since", "_cell_t", "_periods", "_frame_dts",
                      "stats", "last_mode", "last_root", "decision_sims"})

    def __getattr__(self, name):     # MazePlanner attributes read by controller/UI/diagnostics
        if name in MctsMazePlanner._OWN:
            raise AttributeError(name)
        return getattr(self.legacy, name)

    def __setattr__(self, name, value):   # ...and written (e.g. destination/deferred) go to the legacy planner
        if name in MctsMazePlanner._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self.legacy, name, value)

    # ------------------------------------------------------------------ timing evidence
    def _observe_time(self, state: MazeState, now: float) -> None:
        """Measured player cell period and frame period, from observation timestamps only."""
        if self._last_wall is not None and now > self._last_wall:
            self._frame_dts.append(now - self._last_wall)
        cell = state.player
        if self._cell_t is None or self._cell_t[0] != cell:
            if self._cell_t is not None and now > self._cell_t[1]:
                dt = now - self._cell_t[1]
                if 0.06 <= dt <= 0.40:
                    self._periods.append(dt)
            self._cell_t = (cell, now)

    def tick_s(self) -> float:
        if len(self._periods) < 3:
            return _TICK_S
        return sorted(self._periods)[len(self._periods) // 2]

    def frame_s(self) -> float:
        if not self._frame_dts:
            return 1 / 30
        return min(0.2, sorted(self._frame_dts)[len(self._frame_dts) // 2])

    def _elapsed_lb(self, since: Optional[float], now: float, lag_ticks: int = 0) -> int:
        """Remaining-ticks lower bound of a recorded >= 7.39 s effect. Elapsed is counted from the
        effect ONSET = first observed frame - (CV confirmation frames x frame period + control lag
        ticks x cell period) (never hide expiry risk); seconds -> ticks with the measured cell
        period. ``since=None`` = an effect that starts inside the simulation (freeze pickup)."""
        tick = self.tick_s()
        if since is None:
            return max(2, int(_FREEZE_MIN_S / tick))
        elapsed = max(0.0, now - since) + self.cfg.confirm_frames * self.frame_s() + lag_ticks * tick
        return max(2, int((_FREEZE_MIN_S - elapsed) / tick))

    # ------------------------------------------------------------------ scene
    def _scene(self, state: MazeState) -> Optional[_Scene]:
        m = _map_for(state)
        p = m.index.get(state.player)
        if p is None:
            return None
        try:
            from .maze_motion import verified_tracks
            tracks = verified_tracks(state)
        except Exception:
            tracks = ()
        # DANGER WINS, exactly as MazePlanner.choose (maze.py ~1118-1121)
        edible = frozenset(getattr(state, "edible_enemies", None) or ()) - state.enemies
        frozen = state.frozen_enemies - edible
        moving = state.enemies - frozen
        heads, contact = {}, set()
        in_track = set().union(*(t.cells for t in tracks)) if tracks else set()
        for t in tracks:
            # One sprite = one flame (model consistency): a tweening flame is reported in its lead cell
            # AND in its next cell; the next cell is the track's own prediction. Model ONE tracked flame at
            # the front cell (heading lead -> front); the rear cells stay contact danger.
            partner = [c for c in t.next_cells & moving if c not in in_track]
            li = m.index.get(t.lead)
            if len(partner) == 1 and li is not None and partner[0] in m.index:
                pi = m.index[partner[0]]
                k = next((k for k in range(4) if m.enb[li][k] == pi), None)
                if k is not None:
                    heads[partner[0]] = k
                    contact.update(m.index[c] for c in t.cells if c in m.index)
                    continue
            if len(t.cells) > 1 and li is not None:
                # NOW-2 (reviewer R-N1): the track itself already holds BOTH tween cells (maze_motion
                # _lead_of: lead = front cell of the pair). One flame at the lead with the verified heading;
                # the other cell(s) stay contact danger. fix1 modelled each cell as its own tracked flame
                # (A11 t64: 4 model flames for 2 real ones -> every root child death 0.77-1.0).
                heads[t.lead] = _DIDX[t.heading]
                contact.update(m.index[c] for c in t.cells if c in m.index and c != t.lead)
                continue
            for c in t.cells:
                heads[c] = _DIDX[t.heading]
        flames = []
        loose = set()
        for c in sorted(moving):
            i = m.index.get(c)
            if i is None or i in contact:
                continue
            hd = heads.get(c, -1)
            if hd >= 0:
                flames.append((i, _MOVE, hd, True))
            else:
                loose.add(i)
        # Untracked enemy cells: the controller's delayed-input forecast inflates each flame into a
        # reachability blob (contact cells for the legacy planner). One connected group = ONE untracked
        # flame for the forward model, placed at the group cell nearest the player (worst case); every
        # group cell stays root hard-rule danger (contact).
        pd_p = m.pd[p]
        owned = contact | {f[0] for f in flames}          # cells of tracked flames (+ their rear tween cells)
        while loose:
            s0 = min(loose)
            group, stack = {s0}, [s0]
            loose.discard(s0)
            while stack:
                u = stack.pop()
                for v in m.enb[u]:
                    if v in loose:
                        loose.discard(v)
                        group.add(v)
                        stack.append(v)
            if any(v in owned for u in group for v in m.enb[u]):
                contact |= group                          # forecast cone of a tracked flame: contact only
                continue
            if len(group) > 1:
                contact |= group
            flames.append((min(group, key=lambda j: (min(pd_p[j], m.ed[j][p]), j)), _MOVE, -1, False))
        flames.sort()
        for c in sorted(frozen):
            if c in m.index:
                flames.append((m.index[c], _FROZEN, -1, False))
        for c in sorted(edible):
            if c in m.index:
                flames.append((m.index[c], _EDIBLE, -1, False))
        dots = 0
        for c in state.pellets | state.bonuses:
            i = m.index.get(c)
            if i is not None and c != state.player:
                dots |= 1 << i
        kinds = dict(getattr(state, "powerup_kinds", None) or ())
        picks = utils = 0
        for c in state.powerups:
            i = m.index.get(c)
            if i is None:
                continue
            if kinds.get(c) == "freeze":
                picks |= 1 << i
            else:
                utils |= 1 << i
        node_cells = frozenset(m.index[c] for c in state.powerups if c in m.index)
        danger = set(contact)
        for idx, mode, hd, tracked in flames:
            if mode == _EDIBLE:
                continue
            danger.add(idx)
            if mode == _MOVE:
                if tracked:                  # never the cell behind a tracked mover (it cannot reverse)
                    danger.update(j for _, j in m.fwd[idx][hd])
                else:
                    danger.update(j for j in m.enb[idx] if j >= 0)
        danger |= {m.index[c] for c in state.enemy_predictions if c in m.index}
        ph = _DIDX[state.direction]
        forced = max(0, int(getattr(state, "control_lag_ticks", 1) or 1) - 1)
        land = p
        for _ in range(forced):
            nxt = m.pnb[land][ph]
            if nxt < 0:
                break
            land = nxt
        root, pre = m.node_ahead(land, ph, node_cells)
        if pre > 0:
            root_moves = m.pexits[root] + ((_REVERSE_NOW + _REV[ph],) if m.pnb[land][_REV[ph]] >= 0 else ())
        else:
            root_moves = m.pexits[land]
        has_e = any(md == _EDIBLE for _, md, _, _ in flames)
        has_f = any(md == _FROZEN for _, md, _, _ in flames)
        tree_key = (m.crc, root, ph, has_e, has_f)
        # exact observation CONTENT: cells/modes only. Predictions and motion-track metadata are excluded
        # (they age with wall-clock time on repeated identical frames), so repeat frames never add sims.
        scene_key = (m.crc, p, ph, forced, tuple(sorted(moving)), tuple(sorted(frozen)), tuple(sorted(edible)),
                     dots, picks, utils)
        seed = zlib.crc32(repr(scene_key).encode())
        # flame BELIEF signature (verified headings): tree statistics are conditional on it
        belief = tuple(sorted(f[2] for f in flames if f[1] == _MOVE and f[3]))
        return _Scene(m, p, land, forced, ph, flames, dots, picks, utils, node_cells, frozenset(danger),
                      root, pre, root_moves, tree_key, scene_key, seed, belief)

    def _gate_on(self, sc: _Scene, now: float) -> bool:
        cfg, ed, p = self.cfg, sc.m.ed, sc.p
        near = min((ed[f[0]][p] for f in sc.flames if f[1] == _MOVE), default=_BIG)
        edible = any(f[1] == _EDIBLE for f in sc.flames)
        if edible:
            self._edible_seen = now
        recent_edible = self._edible_seen is not None and now - self._edible_seen <= cfg.edible_hold_s
        if self._gate:
            self._gate = near <= cfg.exit_radius or recent_edible
        else:
            self._gate = near <= cfg.enter_radius or edible
        return self._gate

    # ------------------------------------------------------------------ choose
    def choose(self, state: MazeState) -> Plan:
        t0 = self.clock()
        self.stats["calls"] += 1
        legacy = self.legacy.choose(state)
        now = float(getattr(state, "timestamp", 0.0) or 0.0)
        self._observe_time(state, now)
        sc = self._scene(state)
        # edible/frozen first-seen stamps (lower bounds for the sampled remaining time)
        has_e = sc is not None and any(f[1] == _EDIBLE for f in sc.flames)
        has_f = sc is not None and any(f[1] == _FROZEN for f in sc.flames)
        self._edible_since = (self._edible_since if self._edible_since is not None else now) if has_e else None
        self._frozen_since = (self._frozen_since if self._frozen_since is not None else now) if has_f else None
        self._refill(now)
        if sc is None or not sc.m.pexits[sc.land] or not self._gate_on(sc, now):
            self.last_mode = "legacy"
            self._drop_tree()
            self._decided = 0
            return legacy
        self.stats["gated"] += 1
        lag = int(getattr(state, "control_lag_ticks", 1) or 1)
        sim = self._search(sc, now, lag)
        plan = self._decide(sc, sim, legacy)
        dt = self.clock() - t0
        self.stats["max_call_s"] = max(self.stats["max_call_s"], dt)
        return plan

    def _refill(self, now: float) -> None:
        """Token bucket on OBSERVATION time (live: monotonic frames; simulators: game time)."""
        if self._last_wall is not None and now > self._last_wall:
            dt = now - self._last_wall
            self._tokens = min(self.cfg.bucket_s, self._tokens + dt * self.cfg.cpu_share)
        if self._last_wall is None or now > self._last_wall:
            self._last_wall = now

    def _drop_tree(self) -> None:
        if self._tree is not None:
            self.decision_sims.append(self._tree[1].root.visits)
        self._tree = None

    def _search(self, sc: _Scene, now: float, lag: int) -> MonteCarloSimulator:
        cfg = self.cfg
        tree = self._tree
        # discard: node passed / scene type changed (upstream discardTreeOnDecision), or NEW heading
        # evidence (a verified heading appears or changes: earlier statistics sampled other headings).
        # A track that merely drops out for a frame is no new evidence and keeps the tree.
        if (tree is None or tree[0] != sc.tree_key
                or (sc.belief and sc.belief != tree[3])):
            self._drop_tree()
            sim = MonteCarloSimulator(Parameters(max_simulations=cfg.max_sims_per_tree))
            sim.set_game_state(None)
            tree = self._tree = [sc.tree_key, sim, set(), sc.belief]
            self.stats["trees"] += 1
        _, sim, seen, _ = tree
        moves = set(sc.root_moves)
        if sim.root.children and any(c.move not in moves for c in sim.root.children):
            # the reversal-now child exists only mid-corridor; at the node it is the node's own reverse move
            sim.root.children = [c for c in sim.root.children if c.move in moves] or None
        if sim.root.children and len(sim.root.children) < len(moves):
            # S1: a root action that became legal while the tree persists (the reversal-now move once the player
            # has left the wall / dead end where the tree was born) is ADDED as an unvisited child, as upstream
            # treats a new action (UCB: unvisited = +inf, explored by the next simulation). Without it the
            # corridor emergency reversal (_corridor: blocked ahead -> rev child) cannot fire until the next node.
            have = {c.move for c in sim.root.children}
            sim.root.children.extend(GameNode(k, sim.root) for k in sc.root_moves if k not in have)
        # NOW-1 ("fixed N_call per call, accumulated on the persistent tree"): every new OBSERVATION
        # (scene content, frame timestamp) adds call_sims; a same-frame replan (same timestamp) adds none.
        # fix1 keyed on scene content only, so the 3-4 frames of one tick added 0 sims and decisions ran on
        # n=40 (live01 W2/D14 vs frame-accumulated mcts1 W4/D12). The k-th observation of one scene gets
        # seed crc32(scene seed, k): a function of the observation sequence, never of wall-clock timing.
        obs = (sc.scene_key, now if cfg.sims_per_frame else None)
        if obs in seen:
            return sim                         # same-frame commit replan: zero cost
        k = sum(1 for o in seen if o[0] == sc.scene_key)
        seen.add(obs)
        if sim.simulations >= cfg.max_sims_per_tree:
            return sim
        charge = cfg.call_sims * cfg.sim_cost_s
        if self._tokens < charge:
            self.stats["guard_skips"] += 1
            return sim                         # CPU accountant: keep the tree, add nothing this scene
        rng = Random(sc.seed if k == 0 else zlib.crc32(b"%d:%d" % (sc.seed, k)))
        base = _Model.__new__(_Model)
        base.m, base.cfg, base.p, base.ph, base.want = sc.m, cfg, sc.p, sc.ph, None
        base.fl = [[i, md, hd, 0, tr] for i, md, hd, tr in sc.flames]
        base.dots, base.picks, base.utils = sc.dots, sc.picks, sc.utils
        base.t, base.score, base.dead, base.won, base.ate_pick = 0, 0.0, False, False, False
        base.chase = base.speed = 0.0
        base.rng, base.freeze_len, base.node_cells = rng, 0, sc.node_cells
        base.pre, base.root_moves, base.pending = sc.pre, sc.root_moves, None
        sim.game = _Sampled(base, rng, cfg, self._elapsed_lb(self._edible_since, now, lag),
                            self._elapsed_lb(self._frozen_since, now, lag), sc.forced,
                            self._elapsed_lb(None, now))
        n = min(cfg.call_sims, cfg.max_sims_per_tree - sim.simulations)
        s0, c0 = sim.simulations, self.clock()
        limit = c0 + cfg.abort_s
        for _ in range(n):
            sim.run_simulation(rng)
            if self.clock() >= limit:
                self.stats["overrun"] += 1     # emergency only (badly overloaded machine)
                break
        self._tokens -= charge
        self.stats["searches"] += 1
        self.stats["sims"] += sim.simulations - s0
        self.stats["search_s"] += self.clock() - c0
        return sim

    def _evaluators(self, sc: _Scene, kids: list, p: Optional[int] = None) -> dict:
        """Upstream DistanceToOpportunity / PowerPillDistance / PowerPillActive (code semantics),
        evaluated at the decision node ``p`` (default: the cell where a key sent now acts)."""
        cfg, m = self.cfg, sc.m
        p = sc.land if p is None else p
        bonus = {n.move: 0.0 for n in kids}
        blues = [f[0] for f in sc.flames if f[1] == _EDIBLE]
        if blues:
            b = min(blues, key=lambda i: m.pd[p][i])
            k = m.toward(p, b)
            if k in bonus:
                bonus[k] += cfg.ghost_bonus
        if sc.dots:
            row, best, bd, d = m.pd[p], -1, _BIG, sc.dots
            while d:
                low = d & -d
                i = low.bit_length() - 1
                if row[i] < bd:
                    best, bd = i, row[i]
                d ^= low
            k = m.toward(p, best) if best >= 0 else -1
            if k in bonus:
                bonus[k] += cfg.pill_bonus
        eats = {k for k in bonus if k < _REVERSE_NOW and self._move_eats_pick(sc, k, p)}
        if eats:
            ghosts = [f[0] for f in sc.flames if f[1] != _GONE]
            nearest = min((m.pd[p][i] if m.pd[p][i] < _BIG else m.ed[i][p] for i in ghosts), default=_BIG)
            if nearest < cfg.pp_distance:          # upstream code (not its javadoc)
                for k in eats:
                    bonus[k] -= cfg.pp_penalty
            if blues:                              # PowerPillActive: any flame edible
                for k in eats:
                    bonus[k] -= cfg.pp_penalty
        return bonus

    @staticmethod
    def _move_eats_pick(sc: _Scene, k: int, p: Optional[int] = None) -> bool:
        """moveEatsPowerPill: the corridor walked by move k up to the next node holds a freeze pickup."""
        m, h = sc.m, k
        p = sc.land if p is None else p
        for _ in range(64):
            nxt = m.pnb[p][h]
            if nxt < 0:
                return False
            p = nxt
            if sc.picks >> p & 1:
                return True
            if m.junction[p] or m.pnb[p][h] < 0:
                return False
        return False

    @staticmethod
    def _rate(n: GameNode) -> float:
        return n.deaths / n.visits if n.visits else 1.0

    def _decide(self, sc: _Scene, sim: MonteCarloSimulator, legacy: Plan) -> Plan:
        if sc.pre > 0:
            return self._corridor(sc, sim, legacy)
        return self._at_node(sc, sim, legacy)

    def _corridor(self, sc: _Scene, sim: MonteCarloSimulator, legacy: Plan) -> Plan:
        """D9': between nodes keep the heading (upstream decides only at isAtNode), except an
        emergency reversal when continuing fails the root hard rule (imminent contact: a flame cell, its
        next-tick cell or an observed prediction) and the reversal cell does not."""
        cfg, m = self.cfg, sc.m
        kids = sim.root.children or []
        node_kids = [n for n in kids if n.move < _REVERSE_NOW]
        rev = next((n for n in kids if n.move >= _REVERSE_NOW), None)
        ahead = m.pnb[sc.land][sc.ph]
        bonus = self._evaluators(sc, node_kids, sc.root)
        best = None
        if node_kids:
            best = max(node_kids, key=lambda n: (n.mean if n.visits else -float("inf")) + bonus.get(n.move, 0.0))
        cont_rate = self._rate(best) if best is not None else 1.0
        visits = sum(n.visits for n in node_kids)
        self.last_root = [(("rev-" if n.move >= _REVERSE_NOW else "") + _DIRS[n.move % 4].value, n.visits,
                           round(n.mean), round(self._rate(n), 2)) for n in kids]
        blocked = ahead in sc.danger
        deadly = (cfg.emergency_death is not None and visits >= cfg.min_root_visits
                  and cont_rate >= cfg.emergency_death)
        if rev is not None and (blocked or deadly):
            rcell = m.pnb[sc.land][rev.move - _REVERSE_NOW]
            rev_ok = rcell not in sc.danger
            if rev_ok and (blocked or (rev.visits and self._rate(rev) < cfg.emergency_death)):
                self.stats["emergency"] += 1
                self.last_mode = "mcts-emergency"
                d = _DIRS[rev.move - _REVERSE_NOW]
                why = "continuing hits a threat cell" if blocked else f"continue death={cont_rate:.2f}"
                return Plan(d, self._path(sc, d), f"flee {d.value}: mcts reversal ({why}; "
                                                    f"rev death={self._rate(rev):.2f} n={sim.simulations})")
        self.stats["corridor"] += 1
        self.last_mode = "mcts-corridor"
        d = _DIRS[sc.ph]
        if legacy.direction is d:
            return Plan(d, legacy.path, f"{legacy.reason} [mcts corridor n={sim.simulations}]")
        return Plan(d, self._path(sc, d), f"mcts corridor {d.value} to node {m.cells[sc.root]} "
                                          f"(continue death={cont_rate:.2f} n={sim.simulations})")

    def _at_node(self, sc: _Scene, sim: MonteCarloSimulator, legacy: Plan) -> Plan:
        cfg = self.cfg
        kids = sim.root.children or []
        bonus = self._evaluators(sc, kids)
        safe = [n for n in kids if sc.m.pnb[sc.land][n.move] not in sc.danger]
        pool = safe or kids
        self.last_root = [(_DIRS[n.move].value, n.visits, round(n.mean), bonus.get(n.move, 0.0),
                           round(n.deaths / n.visits, 2) if n.visits else None, n in safe) for n in kids]
        if not pool:
            self.last_mode = "legacy"
            return legacy
        # legacy only for the FIRST decision after gate-on when the tree is starved; afterwards a
        # low-visit tree still decides by MCTS (no per-frame legacy/MCTS interleaving).
        if sum(n.visits for n in pool) < cfg.min_root_visits * len(pool) and self._decided == 0:
            self.stats["fallback"] += 1
            self.last_mode = "mcts-fallback-legacy"
            return legacy
        if not any(n.visits for n in pool):    # no simulation at all (CPU accountant): keep heading if safe
            d = _DIRS[sc.ph]
            if any(n.move == sc.ph for n in pool):
                self.last_mode = "mcts-starved-keep"
                return Plan(d, self._path(sc, d), f"mcts starved: keep {d.value}")
            self.last_mode = "legacy"
            return legacy
        self._decided += 1
        if cfg.decision == "veto" and legacy.direction is not None:
            ln = next((n for n in pool if n.move == _DIDX[legacy.direction]), None)
            if ln is not None and ln.visits:
                rmin = min(n.deaths / n.visits for n in pool if n.visits)
                r = ln.deaths / ln.visits
                if r <= rmin + cfg.death_tol + (max(r, 0.02) * (1.0 - r) / ln.visits) ** 0.5:
                    self.last_mode = "mcts-keeps-legacy"
                    return legacy
        # upstream bestNode: highest mean + evaluator bonus (strict >, first wins)
        best, best_v = None, -float("inf")
        for n in pool:
            v = (n.mean if n.visits else 0.0) + bonus.get(n.move, 0.0)
            if v > best_v:
                best, best_v = n, v
        self.last_mode = "mcts"
        d = _DIRS[best.move]
        if legacy.direction is d:
            return Plan(d, legacy.path, f"{legacy.reason} [mcts agrees n={sim.simulations}]")
        r = self._rate(best)
        kind = "trapped" if not safe else ("flee" if r > 0.25 else "mcts")
        reason = (f"{kind} {d.value}: mcts v={best_v:.0f} death={r:.2f} n={best.visits}/{sim.simulations} "
                  f"[legacy {legacy.reason[:40]}]")
        return Plan(d, self._path(sc, d), reason)

    @staticmethod
    def _path(sc: _Scene, d: Direction) -> tuple[Cell, ...]:
        m, k = sc.m, _DIDX[d]
        p, out = sc.land, []
        for _ in range(12):
            nxt = m.pnb[p][k]
            if nxt < 0:
                break
            p = nxt
            out.append(m.cells[p])
            if m.junction[p]:
                break
        return tuple(out)     # walls stop the player (no auto-cornering): path ends at the corner
