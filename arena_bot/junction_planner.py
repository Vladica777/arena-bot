"""v11 deterministic tactic / junction planner for the IQOS Maze (MCTS OFF on this path).

``JunctionMazePlanner`` keeps the ``MazePlanner`` API (``choose(state) -> Plan``,
``reset()``, attribute delegation to the legacy planner exactly like
``MctsMazePlanner``) so the controller, dispatch, cadence, UI and geometry
recovery are unchanged.

Layers:

1. BELIEF (``maze_belief.MazeBelief``, fed once per observed frame by the
   controller hook ``sanitize``): fire tracks for all colours, flicker EXPIRING
   latch, effect episodes, conditional contact window.  Edible fires the player
   cannot reach inside their lower bound become LETHAL for planner AND execution.
2. TACTIC SELECTOR, in the user's order:
     HUNT    edible fire with a time-safe path (wall-respecting, heading-aware
             flame arrival per cell), post-eat survival, contact inside the
             window; moving blues are intercepted along their observed heading.
     SURVIVE every chosen first move must have a survivable junction path over
             a fixed horizon (dead ends walked out again = pocket feasibility,
             tunnels via ``state.neighbor`` wrap); otherwise the best surviving
             move replaces it (``flee`` prefix -> controller escape guards).
     POWER   context value by kind inside the scalar collect score (bounded
             detour): freeze / flameHunter worth most when lethal fires are near,
             shield/speed small, magnet/x3 scale with remaining dots.  No
             duration, shield safety or speed multiplier is assumed.
     COLLECT legacy global tour (kept/optimised tour, commitment, pockets).
3. Deterministic and capped: no randomness, path enumeration capped at
   ``max_expansions`` nodes per call.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import replace
from typing import Optional

from .maze import MazePlanner, MazeState
from .maze_belief import MazeBelief
from .model import Cell, Direction, Plan

__all__ = ["JunctionMazePlanner", "JunctionConfig"]

_DIRS = (Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)
_DIDX = {d: i for i, d in enumerate(_DIRS)}
_REV = (2, 3, 0, 1)
_INF = 10 ** 6
_TICK_S = 0.150


class JunctionConfig:
    horizon: int = 14            # survival horizon (ticks ~2.1 s)
    hunt_post_horizon: int = 8   # survival after the eat (ticks)
    max_expansions: int = 3000   # DFS node cap per survival query
    arrival_limit: int = 40      # threat_distances horizon
    near_radius: int = 16        # survival layer active only when a lethal fire is this close (walking)
    persist_cells: int = 2       # keep the current hunt target unless a new one is this much faster
    imminent: int = 6            # SURVIVE: legacy move replaced only if the worst case catches it within this many ticks
    min_speed: float = 1.5       # cells/s: an edible track below this is treated as stationary
    intercept_depth: int = 18    # fire-future steps searched for a meeting cell (all non-reverse branches)
    chase_max_ratio: float = 0.85  # fire cells/tick at or above which a tail chase is refused (cannot close)
    refuse_tail_chase: bool = False  # OFF: v11 fallback (aim at the fire's cells) kept when no forced meeting
    intercept_slack: float = 0.5   # ticks the player must be at a meeting cell BEFORE the fire (speed/lag noise)
    # OFF (measured): hiding forecast-contact / no-intercept fires from the legacy hunt broke the legacy lag-lead
    # chase at 330 ms (test_moving_blue_flames_both_hunted: ping-pong, 0 eaten, expiry death)
    hide_skipped_from_legacy: bool = False
    # 0.99 = only cells the fire is FORCED to pass (its corridor up to and including the next junction). Measured:
    # probability-weighted branch bets (t/p) flip between fires/branches and reverse repeatedly
    # (test_moving_blue_flames_both_hunted@330: 0 eaten, expiry death); forced-only passes it.
    intercept_min_p: float = 0.99
    # SURVIVE when the worst case is saturated: re-rank with measured fire headings/speeds (``_survive_tracked``)
    tracked_survival: bool = False   # OFF pending soak: per-frame overrides ping-pong with legacy (blue_expire@330 death)
    tracked_gain: int = 4        # ticks longer (tracked model) another move must live when none lives the horizon
    # A first-move TURN/REVERSAL must also survive the key acting ``late_cells`` later (latency jitter around
    # the forecast's floor/ceil cell boundary; live L4: 1.7 cells vs forecast 1).
    lag_robust: bool = True
    late_cells: int = 1
    # cells the player keeps its heading after the first move before the DFS may turn again (the next key also
    # lands with jitter). Measured on the fixture suite: 1 = no death anywhere but two efficiency thresholds
    # missed (tailgate@330 dots_at_40 21 vs >= 24.8, one-flame seed 1 score 96 vs >= 100); 0 = a death
    # (escape_v7 comb_chase_9@230). Survival first: 1.
    settle_cells: int = 1
    # OFF: measured no benefit on the synthetic smoke (14 seeds: 3 deaths/1 clear with it vs 2/2 without);
    # the controller's R-3 flee flip-flop guard already refuses physically unnecessary flee reversals.
    escape_keep: bool = False
    dfs_reverse: bool = True     # survival paths may contain planned reversals (pocket walk-out, eat-and-return)
    safe_collect: bool = True    # worst-case-sound dot target when legacy would flee/wander with no target
    safe_collect_k: int = 8
    wander_hold: bool = True     # refuse no-target ping-pong reversals when carrying on is safe
    wait_margin: int = 4         # ticks of worst-case margin required on every cell of the carried-on run
    # with a lethal fire near, publish ``last_route`` = the plan's path + the best worst-case survival
    # continuation from its end, so the controller can pre-send the escape turn the rating relied on.
    route_continuation: bool = True


class _V11Legacy(MazePlanner):
    """Legacy coverage planner with powers in the scalar score (no lexicographic power tier)."""

    POWER_TIER = False

    def __init__(self) -> None:
        self.belief_ctx: dict = {}
        super().__init__()

    def _power_value(self, kind, pressure, flame_groups, n_dots, gap, state, cell=None, enemy_dist=None, **_):
        ctx = self.belief_ctx
        n = min(3, flame_groups)
        # fires near the ICON (wall-respecting flame distance, maze _flood) or near the player: eating chances
        near_icon = (enemy_dist or {}).get(cell, 10 ** 9) if cell is not None else 10 ** 9
        hot = max(pressure, min(1.0, max(0.0, (12 - near_icon) / 8.0)))
        # Base = bounded detour (extra whole-tour steps accepted to take the icon now; v10b POWERUP_VALUE 8),
        # context terms on top. No lexicographic tier: a far icon is not chased across the board.
        if kind == "freeze":
            # all released fires turquoise + stopped (observed/render fact): eat or escape
            v = 8.0 + 3.0 * n + 18.0 * hot if n else 6.0
        elif kind == "flameHunter":
            # frightened fires turquoise (render fact); motion unknown -> slightly below freeze
            v = 8.0 + 3.0 * n + 16.0 * hot if n else 6.0
        elif kind in ("utility", "shield"):
            v = 8.0 + 5.0 * pressure            # MAYBE protected: never used as safety
        elif kind == "speed":
            v = 6.0 + 3.0 * pressure            # multiplier unknown; faster = harder to steer at 230 ms lag
        elif kind in ("magnet", "goldRush", "triple"):
            v = 6.0 + min(6.0, n_dots / 12.0)
        else:
            v = 8.0
        # No "effect already active" discount: effect lifecycles are server-sent and unobserved for utility/speed/
        # magnet/goldRush/x3 (a pickup record never ends), so it would permanently halve later icons (REVIEW).
        # Only visible evidence counts: fires already edible halve freeze/flameHunter.
        if kind in ("freeze", "flameHunter") and ctx.get("edible"):
            v *= 0.5
        return v


class JunctionMazePlanner:
    """MazePlanner-compatible facade: belief + tactic selector + deterministic junction paths."""

    _OWN = frozenset({"cfg", "legacy", "belief", "clock", "stats", "last_mode", "last_detail", "_hunt_fid",
                      "_cell_t", "_periods", "_observed_ts", "decision_log", "_esc", "_hunt_skip", "runlog",
                      "_meet", "_obs_state", "last_route", "ext_tick_s", "speed_factor"})

    def __init__(self, config: Optional[JunctionConfig] = None, legacy: Optional[MazePlanner] = None,
                 clock=time.thread_time):
        self.cfg = config or JunctionConfig()
        self.legacy = legacy or _V11Legacy()
        self.belief = MazeBelief()
        self.clock = clock
        from .maze_runlog import RunLog, runlog_enabled
        self.runlog = RunLog(runlog_enabled())     # minimal automatic run log (survives reset())
        self.reset()

    def reset(self) -> None:
        self.legacy.reset()
        self.belief.reset()
        self.stats = dict(calls=0, hunt=0, hunt_reject=0, survive_override=0, survive_checks=0, legacy=0,
                          expansions=0, max_call_s=0.0, total_s=0.0, conversions=0)
        self.last_mode = "reset"
        self.last_detail = ""
        self._hunt_fid: Optional[int] = None
        self._esc: Optional[int] = None
        self._meet: Optional[tuple] = None
        self._obs_state = None          # last RAW observed state (sanitize hook): measured-tracking survival
        self.last_route = None          # (player, dir, path + survival continuation, ticks) of the last call
        self._hunt_skip: set = set()
        self._cell_t: Optional[tuple] = None
        self._periods = deque(maxlen=16)
        # speed hunt: set by the controller every frame. ext_tick_s = the controller's measured,
        # speed-power-aware player cell time (MazeInputTiming.tick_ms / 1000); speed_factor = the player's
        # speed multiplier (1.0 normal, maze_belief.SPEED_FACTOR while a speed effect runs).
        self.ext_tick_s: Optional[float] = None
        self.speed_factor = 1.0
        self._observed_ts: Optional[float] = None
        self.decision_log = deque(maxlen=256)

    def __getattr__(self, name):
        if name in JunctionMazePlanner._OWN:
            raise AttributeError(name)
        return getattr(self.legacy, name)

    def __setattr__(self, name, value):
        if name in JunctionMazePlanner._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self.legacy, name, value)

    # ------------------------------------------------------------------ timing / belief
    def tick_s(self) -> float:
        # speed hunt: prefer the controller's tick (window mean of BFS-cell intervals, rescaled at once
        # on speed pickup/end). The own median below drops every interval < 60 ms, i.e. every 1-frame cell at
        # speed (~55 ms capture), so live it read 108-117 ms instead of ~83 ms during speed and took 1.6-3.5 s
        # to switch at the start/end of the effect (rec 20261207T122700077Z).
        ext = self.ext_tick_s
        if ext is not None and 0.02 <= ext <= 0.5:
            return ext
        if len(self._periods) < 3:
            return _TICK_S
        return sorted(self._periods)[len(self._periods) // 2]

    def _observe_time(self, state, now: float) -> None:
        cell = state.player
        if self._cell_t is None or self._cell_t[0] != cell:
            if self._cell_t is not None and now > self._cell_t[1]:
                dt = now - self._cell_t[1]
                if 0.06 <= dt <= 0.40:
                    self._periods.append(dt)
            self._cell_t = (cell, now)

    def sanitize(self, state, now: Optional[float] = None):
        """Controller hook, RAW observed state once per frame: update belief, return the state with
        unreachable-in-time edible fires turned lethal (also used by execution checks)."""
        self._observed_ts = "hooked"
        self._obs_state = state
        out = self._sanitize(state, now)
        self.runlog.observe(state, float(getattr(state, "timestamp", 0.0) or 0.0) if now is None else float(now), self)
        return out

    def _sanitize(self, state, now: Optional[float] = None):
        ts = float(getattr(state, "timestamp", 0.0) or 0.0) if now is None else float(now)
        self._observe_time(state, ts)
        lag = 2
        out = self.belief.sanitize(state, self.tick_s(), lag, ts)
        self.stats["conversions"] = self.belief.stats["conversions"]
        return out

    def _apply_belief(self, state):
        """Forecast states from the controller (timestamps run ahead by the lag): apply the conversion of
        the last OBSERVED frame only. Without the controller hook (tests / replays calling ``choose``
        directly) the state itself is the observation."""
        if self._observed_ts != "hooked":
            return self._sanitize(state)
        return self.belief.reapply(state)          # edible -> lethal only; never the other way

    # ------------------------------------------------------------------ choose
    def choose(self, state: MazeState) -> Plan:
        t0 = self.clock()
        self.stats["calls"] += 1
        state = self._apply_belief(state)
        now = float(getattr(state, "timestamp", 0.0) or 0.0)
        edible = frozenset(getattr(state, "edible_enemies", None) or ()) - state.enemies
        self.legacy.belief_ctx = {"active": {e.kind for e in self.belief.active_effects(now)}, "edible": bool(edible)}
        ctx = None
        try:
            ctx = _Ctx(state, self.cfg)
        except Exception as exc:                     # never break the controller: legacy stands
            self.last_detail = f"ctx error {exc!r}"
        # HUNT first: fires the junction hunt refuses as targets (forecast contact already happening,
        # or an equally fast fire with no meeting cell) are hidden from the legacy hunt too, else legacy
        # tail-chases / reverses into them. Only EDIBLE-ONLY cells are hidden; enemies are never touched.
        hunt, self._hunt_skip = None, set()
        if edible and ctx is not None and ctx.ok:
            try:
                hunt = self._hunt(state, ctx, edible, now)
            except Exception as exc:
                self.stats["errors"] = self.stats.get("errors", 0) + 1
                self.last_detail = f"junction hunt error {exc!r}"
                hunt, self._hunt_skip = None, set()
        lstate = state
        if self._hunt_skip and self.cfg.hide_skipped_from_legacy:
            try:
                lstate = replace(state, edible_enemies=frozenset(state.edible_enemies) - frozenset(self._hunt_skip))
            except (TypeError, ValueError):
                lstate = state
        legacy = self.legacy.choose(lstate)
        plan, mode = legacy, "collect" if legacy.direction is not None else "legacy-none"
        if legacy.reason.startswith("eat blue"):
            mode = "legacy-hunt"
        elif legacy.reason.startswith(("flee", "cornered", "trapped", "wander")):
            mode = "legacy-flee"
        elif legacy.reason.startswith("power-up"):
            mode = "power"
        if ctx is not None and ctx.ok:
            base_plan, base_mode = plan, mode
            try:
                if hunt is not None:
                    plan, mode = hunt, "hunt"
                if mode != "hunt":
                    self._hunt_fid = None
                if mode == "legacy-flee" and self.cfg.safe_collect:
                    alt = self._safe_collect(state, ctx)
                    if alt is not None:
                        plan, mode = alt, "collect-junction"
                if mode == "legacy-flee" and self.cfg.wander_hold:
                    alt = self._wander_hold(state, ctx, plan)
                    if alt is not None:
                        plan, mode = alt, "wait"
                plan, mode = self._survive(state, ctx, plan, mode)
            except Exception as exc:                 # fail safe: never break the controller loop
                self.stats["errors"] = self.stats.get("errors", 0) + 1
                self.last_detail = f"junction error {exc!r}"
                plan, mode = base_plan, base_mode
            self.stats["expansions"] += ctx.expansions
        self.last_route = None
        if (self.cfg.route_continuation and ctx is not None and ctx.ok and ctx.threat_near
                and plan.direction is not None and mode != "hunt"):
            try:
                self.last_route = self._continuation(state, ctx, plan)
            except Exception as exc:                 # telemetry/pre-send aid only: never break the loop
                self.stats["errors"] = self.stats.get("errors", 0) + 1
                self.last_detail = f"continuation error {exc!r}"
                self.last_route = None
        if mode in ("collect", "power", "legacy-flee", "legacy-hunt", "legacy-none"):
            self.stats["legacy"] += 1
        self.last_mode = mode
        self.runlog.decision(mode)
        dt = self.clock() - t0
        self.stats["total_s"] += dt
        self.stats["max_call_s"] = max(self.stats["max_call_s"], dt)
        self.decision_log.append((now, state.player, mode, plan.direction.value if plan.direction else None,
                                  plan.reason[:80]))
        return plan

    def _continuation(self, state, ctx: "_Ctx", plan: Plan):
        """(player, direction, route cells, ticks) or None: the plan's own path (must be time-safe cell by cell
        under the worst-case arrival) followed by the best survival branch from its end."""
        m, A = ctx.m, ctx.A
        u, hd, t = ctx.p, None, 0
        cells = list(plan.path)
        for c in cells:
            v = m.index.get(c)
            if v is None:
                return None
            k = next((k for k in range(4) if m.pnb[u][k] == v), None)
            if k is None:
                return None
            t += 1
            if A[v] <= t:
                return None                          # the plan's own path is raced: no continuation credit
            u, hd = v, k
        if hd is None:
            return None
        H = self.cfg.horizon
        if t >= H:
            return (state.player, plan.direction, tuple(cells), t)
        tt, _, cont = ctx.best_path(u, hd, t, H - t)
        return (state.player, plan.direction, tuple(cells) + tuple(cont), t + tt)

    # ------------------------------------------------------------------ HUNT
    def _hunt(self, state, ctx: "_Ctx", edible, now: float) -> Optional[Plan]:
        cfg, tick = self.cfg, self.tick_s()
        dist, parent = ctx.safe_bfs()
        best = None
        rejects = []
        seen = set()
        skip = self._hunt_skip = set()     # edible cells legacy must not chase (being eaten / no interception)
        for c in sorted(edible):
            f = self.belief.fire_at(c)
            key = f.fid if f is not None else c
            if key in seen:
                continue
            seen.add(key)
            targets = [x for x in (f.cells if f is not None else (c,)) if x in edible]
            if state.player in targets or c == state.player:
                # (forecast) contact already happening: never re-route around a fire being eaten; legacy must not
                # chase it either (dense S9: legacy reversed 'eat blue flame in 1 steps' -> mode flip-flop)
                skip.update(targets)
                continue
            lo, basis = self.belief.contact_window(f, now) if f is not None else (0.0, "untracked")
            if basis == "untracked":
                lo = 0.45         # no track evidence: only a near contact counts as safe (as "unproven-steady")
            meet_t: dict = {}
            # interception along an observed heading (moving blue)
            if f is not None and f.heading is not None and f.speed >= cfg.min_speed:
                meet = self._intercept(state, ctx, f, targets, dist, tick, now)
                if meet is None:
                    if cfg.refuse_tail_chase and f.speed * tick >= cfg.chase_max_ratio:
                        # as fast as the player and no meeting cell ahead of it: a tail chase never closes the
                        # gap (dense S9 trace: 41 steps, 4 reversals); leave it to other targets / collection
                        rejects.append((key, "no-intercept"))
                        skip.update(targets)
                        continue
                else:
                    # the fire will NOT be on its current cell when we get there: aim at the meeting cell only
                    targets = [meet[1]]
                    meet_t[meet[1]] = meet[0]
            for x in targets:
                d = dist.get(x, _INF)
                if d >= _INF or d == 0:
                    continue
                arrive_s = meet_t.get(x, d) * tick
                in_window = arrive_s <= lo
                if basis == "flicker-onset" and not in_window:
                    rejects.append((key, "window"))
                    continue
                if not in_window and basis not in ("no-flicker-yet", "reduced-motion-unbounded"):
                    rejects.append((key, "window"))
                    continue
                path = _path(parent, state.player, x)
                if not path:
                    continue
                if not ctx.survives_from(x, d, cfg.hunt_post_horizon, path[-2] if len(path) > 1 else state.player):
                    rejects.append((key, "post-eat"))
                    continue
                score = meet_t.get(x, d) - (cfg.persist_cells if f is not None and f.fid == self._hunt_fid else 0)
                cand = (score, d, x, path, key, basis, lo, in_window)
                if best is None or cand[:3] < best[:3]:
                    best = cand
        if best is None:
            if rejects:
                self.stats["hunt_reject"] += 1
                self.last_detail = f"hunt rejected {rejects[:4]}"
            return None
        score, d, x, path, key, basis, lo, in_window = best
        self._hunt_fid = key if isinstance(key, int) else None
        self.stats["hunt"] += 1
        first = path[0]
        direction = next((dd for dd in _DIRS if state.neighbor(state.player, dd) == first), None)
        if direction is None:
            return None
        more = len(edible) - 1
        tag = "contact in window" if in_window else "approach (flicker will warn)"
        return Plan(direction, tuple(path),
                    f"eat blue flame in {d} steps [junction hunt fire {key} {basis} lo={lo:.1f}s {tag}"
                    + (f"; {more} more edible" if more > 0 else "") + "]")

    def _intercept(self, state, ctx: "_Ctx", f, targets, dist, tick: float, now: float):
        """Meeting cell for a MOVING edible fire, or None.

        Time base: ``state`` is the input-lag FORECAST (player at its landing cell, timestamp ahead of the last
        observed frame) while the fire cells are the last OBSERVED ones, so the fire has already walked
        ``speed * lag_s`` cells by the forecast time (the v11 rule ignored this and accepted cells the
        fire had passed -> tail chase). The fire never reverses (observed: 0 reversals in ~1240 tracked frame
        pairs) and may take ANY non-reverse exit at a junction; each future cell carries the probability of a
        uniform branch choice (no ghost behaviour model is assumed: uniform = no preference) and the earliest step count.
        A cell counts only if the player (time-safe BFS ``dist``) is there no later than the fire. Pick the
        minimum expected meeting time ``t_meet / p``: forced corridor cells (p = 1) first, a branch is a bet
        that is re-planned every frame as the fire commits. Returns (t_meet_ticks, cell, p)."""
        r = f.speed * tick                                     # fire cells per player tick
        if r <= 0:
            return None
        obs = getattr(self.belief, "_last_ts", None)
        lag_s = max(0.0, min(0.6, now - obs)) if (obs is not None and self._observed_ts == "hooked") else 0.0
        walked = f.speed * lag_s
        lead = [x for x in targets if state.neighbor(x, f.heading) not in f.cells] or list(targets)
        fut = ctx.fire_futures(lead[0], f.heading, self.cfg.intercept_depth)
        best = None
        prev = self._meet if (self._meet is not None and self._meet[0] == f.fid) else None
        keep = None
        for x, (k, p) in fut.items():
            if p < self.cfg.intercept_min_p:
                continue                                       # a branch bet (measured: flip-flop, see config)
            tf = (k - walked) / r                              # ticks after the forecast time
            if tf < 0.5:
                continue                                       # the fire is (about) there already / passed it
            d = dist.get(x, _INF)
            if d >= _INF or d == 0 or d > tf - self.cfg.intercept_slack:
                continue                                       # arrive strictly before the fire (speed/lag noise)
            t_meet = max(float(d), tf)
            cost = t_meet / max(p, 1e-3)
            cand = ((cost, t_meet, x), x, p, t_meet)
            if best is None or cand[0] < best[0]:
                best = cand
            if prev is not None and x == prev[1]:
                keep = cand
        if best is None:
            self._meet = None
            return None
        if keep is not None and keep[0][0] <= 1.25 * best[0][0] + 1.0:
            best = keep                                        # hysteresis: no flip between near-equal meetings
        self._meet = (f.fid, best[1])
        self.last_detail = f"intercept fire {f.fid} at {best[1]} t={best[3]:.1f} p={best[2]:.2f} lag={lag_s:.2f}s"
        return best[3], best[1], best[2]

    # ------------------------------------------------------------------ COLLECT fallback
    def _safe_collect(self, state, ctx: "_Ctx") -> Optional[Plan]:
        """Legacy found no target passing its escape-room / exit-slack gates and would flee or wander (the
        observed flee ping-pong). Under the SAME worst-case arrival model take the nearest required dot (pellet or
        blue orb) whose path is time-safe cell by cell AND from which the player still survives the whole
        horizon (planned reversals allowed). Deterministic; nearest ``safe_collect_k`` dots only."""
        cfg = self.cfg
        H = cfg.horizon
        dist, parent = ctx.safe_bfs()
        dots = [(dist[c], c) for c in (state.pellets | state.bonuses) if c in dist and dist[c] > 0]
        if not dots:
            return None
        dots.sort()
        surv = {k: ctx.move_survival(k, H)[0] for k in range(4) if ctx.m.pnb[ctx.p][k] >= 0}
        base = max(surv.values(), default=0)
        # Need = full horizon when some move lives it. When NO move does (worst-case tree trap: e.g. a comb of
        # dead-end teeth joined to the fire's loop by one stub, REVIEW S10_T2_comb_patrol), refusing every dot
        # buys no worst-case safety: accept a dot whose path + post-eat survival is no shorter than the best
        # non-collecting move, while that best move is still not imminent (> ``imminent`` ticks).
        if base >= H:
            need, tag = H, f"survives {H} ticks after"
        elif base > cfg.imminent:
            need, tag = base, f"no worse than best move ({base}/{H} ticks worst case)"
        else:
            return None
        best = None
        for d, c in dots[:cfg.safe_collect_k]:
            path = _path(parent, state.player, c)
            if not path:
                continue
            post = ctx.survival_from(c, d, H)
            if (post < H) if need >= H else (d + post < need):
                continue
            first = path[0]
            k = next((k for k in range(4) if ctx.m.pnb[ctx.p][k] >= 0 and ctx.m.cells[ctx.m.pnb[ctx.p][k]] == first),
                     None)
            if k is None or surv.get(k, 0) < need:
                continue
            if need >= H:
                best = (d, c, path, k)
                break                                # full-horizon safe: nearest dot (v11 rule)
            # SATURATED worst case ('no worse than best'): moves tie on survival ticks, so the nearest dot
            # decided alone (live D8 g2 L5 start: LEFT 'pellet in 1' head-on into an approaching fire, RIGHT tied
            # 11/14). Rank by the worst-case arrival margin along the path first, nearest second.
            marg = min((ctx.A[ctx.m.index[x]] - (i + 1) for i, x in enumerate(path) if x in ctx.m.index),
                       default=0)
            key = (marg, -d)
            if best is None or key > best[4]:
                best = (d, c, path, k, key)
        if best is None:
            return None
        d, c, path, k = best[:4]
        self.stats["safe_collect"] = self.stats.get("safe_collect", 0) + 1
        kind = "blue orb" if c in state.bonuses else "pellet"
        return Plan(_DIRS[k], tuple(path), f"{kind} in {d} steps [junction safe-collect: time-safe path, {tag}]")

    def _wander_hold(self, state, ctx: "_Ctx", plan: Plan) -> Optional[Plan]:
        """No target and no imminent threat: legacy's flee/wander reversal is the visible ping-pong (static or
        parked fires near the remaining dots keep every dot 'unsafe'). Refuse the reversal when carrying on along
        the heading keeps a margin >= ``wait_margin`` on every cell to the next node or wall stop (where the player
        simply waits without keys) AND the heading survives the whole horizon. Imminent danger is untouched."""
        cfg, m = self.cfg, ctx.m
        if plan.direction is None or _DIDX[plan.direction] != _REV[ctx.ph]:
            return None
        k = ctx.ph
        p, t = ctx.p, 0
        while True:
            nxt = m.pnb[p][k]
            if nxt < 0:
                break                                # wall stop: the player halts here and waits
            t += 1
            if ctx.A[nxt] - t < cfg.wait_margin:
                return None
            p = nxt
            if m.junction[p] or t > 12:
                break
        if t == 0:
            if ctx.A[ctx.p] < cfg.wait_margin + 2:   # already stopped at a wall: stay only if far from fires
                return None
        elif ctx.move_survival(k, cfg.horizon)[0] < cfg.horizon:
            return None
        self.stats["wait"] = self.stats.get("wait", 0) + 1
        d = _DIRS[k]
        return Plan(d, ctx.path_cells(k), f"wander {d.value}: wait (no safe dot; carrying on is safe, "
                                          f"no ping-pong reversal; was: {plan.reason[:40]})")

    # ------------------------------------------------------------------ SURVIVE
    def _survive(self, state, ctx: "_Ctx", plan: Plan, mode: str):
        cfg = self.cfg
        if not ctx.threat_near or mode == "hunt":
            return plan, mode
        self.stats["survive_checks"] += 1
        p = state.player
        res = {}
        for k in range(4):
            n = ctx.m.pnb[ctx.p][k]
            if n < 0:
                continue
            res[k] = ctx.move_survival(k, cfg.horizon)
        if not res:
            return plan, mode
        best_k = max(res, key=lambda k: (res[k][0], res[k][1], k == ctx.ph, -k))
        best_t, best_m = res[best_k]
        if plan.direction is None:
            if best_t > 0:
                d = _DIRS[best_k]
                self.stats["survive_override"] += 1
                return Plan(d, ctx.path_cells(best_k), f"flee {d.value}: junction escape (legacy: {plan.reason[:40]}; "
                                                      f"survives {best_t}/{cfg.horizon} ticks)"), "escape"
            return plan, mode
        k0 = _DIDX[plan.direction]
        t_leg, m_leg = res.get(k0, (0, -_INF))
        esc = self._esc
        if (cfg.escape_keep and esc is not None and self.stats["calls"] - esc <= 4 and k0 == _REV[ctx.ph] and mode != "hunt"
                and res.get(ctx.ph, (0, 0))[0] >= cfg.horizon):
            # Escape persistence (anti ping-pong): right after a junction escape, a legacy reversal back is
            # refused while carrying on along the escape heading still survives the whole horizon.
            d = _DIRS[ctx.ph]
            self.stats["escape_keep"] = self.stats.get("escape_keep", 0) + 1
            return Plan(d, ctx.path_cells(ctx.ph), f"flee {d.value}: keep junction escape heading "
                                                   f"(refused reversal: {plan.reason[:40]})"), "escape"
        if t_leg >= cfg.horizon:
            return plan, mode
        # NOTE CONTROL: 'saturated keep' (no move lives the horizon -> refuse a legacy reversal not rated strictly
        # longer) was tried for the D1 phys200 / g2C L5 632 reversals: it killed test_full_speed_chase (once 250 +
        # buffered 310, death step 8) and F3 blue_respawn@230, and did not save D1 142.30@200 (dies at (18,9)
        # instead of (15,9)) -> not shipped (code removed).
        # Only a move that survives the WHOLE horizon under the worst-case arrival replaces the legacy move.
        # Measured: overriding for a merely LONGER partial
        # survival steered into pockets that only delay the catch (3 deaths vs 1).
        # Second measurement: overriding every legacy move that fails the full worst-case horizon was timid
        # (it left the tour: 0 clears vs 4). Override only IMMINENT failures (worst case catches within
        # ``imminent`` ticks, e.g. a pocket/corridor the fires close) when another move lives the horizon.
        if best_t >= cfg.horizon and t_leg <= cfg.imminent:
            if best_k == k0:
                return plan, mode
            d = _DIRS[best_k]
            self.stats["survive_override"] += 1
            self._esc = self.stats["calls"]
            self.last_detail = f"survive override {plan.direction.value}->{d.value} ({t_leg} vs {best_t} ticks)"
            return Plan(d, ctx.path_cells(best_k),
                        f"flee {d.value}: junction escape ({plan.direction.value} survives {t_leg}/{cfg.horizon} "
                        f"ticks, {d.value} {best_t}; was: {plan.reason[:40]})"), "escape"
        # NOTE CONTROL: the STRATEGY 'lethal override' (legacy caught <= 2 ticks -> best move if >= 3 longer) was
        # re-measured WITH the controller pre-send on (QUALITY q_live_warm, 11 live deaths x 4 starts): faithful
        # deaths 28/31 unchanged, +2 deaths at D1 starts v11 survives -> not shipped (code removed).
        if best_t < cfg.horizon and cfg.tracked_survival:
            alt = self._survive_tracked(state, ctx, plan, k0, res)
            if alt is not None:
                return alt
        return plan, mode

    def _survive_tracked(self, state, ctx: "_Ctx", plan: Plan, k0: int, res: dict):
        """SATURATED worst case (no first move survives the horizon under the omnidirectional flood; real
        replay: 33% of threat-near calls, QUALITY F2) -> SURVIVE above cannot discriminate and the legacy move
        stands unexamined (observed arena deaths: legacy collect walks into a loop two fires close). Re-rank
        the moves with the MEASURED-TRACKING arrival (``_Ctx.tracked_arrival``: observed heading, no reversal
        except at dead ends, measured speed, input-lag offset, 1-2 cell reversal band; untracked fires and
        hazards stay omnidirectional). The legacy move is replaced only when it is imminent under that model
        too and another move survives the horizon or lives ``tracked_gain`` ticks longer."""
        cfg = self.cfg
        obs = self.belief._last_ts if self._observed_ts == "hooked" else None
        now = float(getattr(state, "timestamp", 0.0) or 0.0)
        lag_s = max(0.0, min(0.6, now - obs)) if obs is not None else 0.0
        A2 = ctx.tracked_arrival(self.belief, self._obs_state, self.tick_s(), lag_s, obs)
        if A2 is None:
            return None
        res2 = ctx.survival_with(A2, list(res), cfg.horizon)
        t2_leg = res2.get(k0, (0, -_INF))[0]
        best2 = max(res2, key=lambda k: (res2[k][0], res2[k][1], k == ctx.ph, -k))
        b_t = res2[best2][0]
        self.stats["tracked_checks"] = self.stats.get("tracked_checks", 0) + 1
        if best2 == k0 or t2_leg > cfg.imminent:
            return None
        if not (b_t >= cfg.horizon or b_t - t2_leg >= cfg.tracked_gain):
            return None
        d = _DIRS[best2]
        self.stats["tracked_override"] = self.stats.get("tracked_override", 0) + 1
        self._esc = self.stats["calls"]
        self.last_detail = (f"tracked survive override {plan.direction.value}->{d.value} "
                            f"({t2_leg} vs {b_t} ticks tracked; worst case {res.get(k0, (0,))[0]}/{res[best2][0]})")
        return Plan(d, ctx.path_cells(best2),
                    f"flee {d.value}: tracked escape ({plan.direction.value} {t2_leg}/{cfg.horizon} ticks, "
                    f"{d.value} {b_t} on measured fire headings; was: {plan.reason[:40]})"), "escape"


class _Ctx:
    """Per-call graph view: reuse the cached board graph of mcts_planner._Map (APSP, exits, wrap)."""

    def __init__(self, state, cfg: JunctionConfig):
        from .mcts_planner import _map_for
        from .maze_motion import threat_distances
        self.state, self.cfg = state, cfg
        self.m = m = _map_for(state)
        self.p = m.index.get(state.player)
        self.ok = self.p is not None
        if not self.ok:
            return
        self.ph = _DIDX[state.direction]
        arr = threat_distances(state, cfg.arrival_limit)
        # cells are indices; hazards are walls in the player graph already (pnb)
        self.A = [arr.get(c, _INF) for c in m.cells]
        edible = frozenset(getattr(state, "edible_enemies", None) or ()) - state.enemies
        contact = (state.enemies | state.frozen_enemies) - edible
        for c in contact:
            i = m.index.get(c)
            if i is not None:
                self.A[i] = 0
        for c in state.enemy_predictions:
            i = m.index.get(c)
            if i is not None:
                self.A[i] = min(self.A[i], 1)
        # survival layer only when some lethal fire can reach a cell next to the player soon
        nb = [j for j in m.pnb[self.p] if j >= 0] + [self.p]
        self.threat_near = min((self.A[j] for j in nb), default=_INF) <= cfg.near_radius
        self.expansions = 0

    # time-safe BFS: cell reached at tick t only if every lethal fire arrives strictly later
    def safe_bfs(self):
        m, A, p = self.m, self.A, self.p
        dist = {self.state.player: 0}
        parent = {}
        fr = [p]
        seen = {p}
        t = 0
        while fr and t < 60:
            t += 1
            nx = []
            for u in fr:
                for k in m.pexits[u]:
                    v = m.pnb[u][k]
                    if v in seen or A[v] <= t:
                        continue
                    seen.add(v)
                    c = m.cells[v]
                    dist[c] = t
                    parent[c] = m.cells[u]
                    nx.append(v)
            fr = nx
        return dist, parent

    def forward_cells(self, cell: Cell, heading: Direction, n: int) -> list:
        """Cells a fire walks along ``heading`` (enemy graph) until a junction; stops there."""
        m = self.m
        i = m.index.get(cell)
        out = []
        if i is None:
            return out
        hd = _DIDX[heading]
        for _ in range(n):
            j = m.enb[i][hd]
            if j < 0:
                ex = [k for k in m.eexits[i] if k != _REV[hd]]
                if len(ex) != 1:
                    break
                hd = ex[0]
                j = m.enb[i][hd]
            out.append(m.cells[j])
            i = j
            if len(m.eexits[i]) >= 3:
                break
        return out

    def fire_futures(self, cell: Cell, heading: Direction, depth: int, cap: int = 600) -> dict:
        """{cell: (earliest steps, probability)} a non-reversing fire may occupy within ``depth`` steps from
        ``cell`` (enemy graph, wrap aware): any non-reverse exit at a junction (uniform), reversal only at a
        dead end. Probabilities of different arrival steps on the same cell are summed (capped at 1)."""
        m = self.m
        i = m.index.get(cell)
        out: dict = {}
        if i is None:
            return out
        stack = [(i, _DIDX[heading], 0, 1.0)]
        n = 0
        while stack and n < cap:
            u, hd, k, p = stack.pop()
            n += 1
            if k >= depth or p < 0.02:
                continue
            ex = [e for e in m.eexits[u] if e != _REV[hd]] or list(m.eexits[u])
            if not ex:
                continue
            q = p / len(ex)
            for e in ex:
                v = m.enb[u][e]
                if v < 0:
                    continue
                c = m.cells[v]
                rec = out.get(c)
                out[c] = (k + 1, q) if rec is None else (min(rec[0], k + 1), min(1.0, rec[1] + q))
                stack.append((v, e, k + 1, q))
        return out

    def _dfs(self, start: int, heading: int, t0: int, horizon: int) -> tuple[int, int]:
        """(ticks survived up to horizon, min margin over the best path) walking from ``start`` (already
        at tick t0) without reversing except at dead ends; branches at junctions; capped and memoised
        on (cell, heading, tick) with the best margin seen (dominated branches pruned)."""
        m, A = self.m, self.A
        budget = self.cfg.max_expansions
        used = 0
        best = (0, -_INF)
        memo: dict = {}
        stack = [(start, heading, t0, _INF)]
        while stack:
            u, hd, t, marg = stack.pop()
            used += 1
            if used > budget:
                break
            key = (u, t) if self.cfg.dfs_reverse else (u, hd, t)
            if memo.get(key, -_INF - 1) >= marg:
                continue
            memo[key] = marg
            if t - t0 >= horizon:
                cand = (horizon, marg)
                if cand > best:
                    best = cand
                    if marg >= 6:
                        break
                continue
            if (t - t0, marg) > best:
                best = (t - t0, marg)
            if self.cfg.dfs_reverse:
                # planned reversals are allowed anywhere (a later key can turn the player round): a move toward a
                # dot that is then walked back out is not a death. Straight ahead first (LIFO: pushed last).
                ex = sorted(m.pexits[u], key=lambda k: (k == hd, k != _REV[hd]))
            else:
                ex = [k for k in m.pexits[u] if k != _REV[hd]] or list(m.pexits[u])
            for k in ex:
                v = m.pnb[u][k]
                a = A[v]
                if a <= t + 1:
                    continue
                stack.append((v, k, t + 1, min(marg, a - (t + 1))))
        self.expansions += used
        return best

    def best_path(self, start: int, heading: int, t0: int, horizon: int, budget: int = 1500) -> tuple:
        """(ticks, margin, cells) of the best worst-case survival branch from ``start`` (on it at tick
        ``t0``, arrived with ``heading``) -- same rules as ``_dfs`` (planned reversals allowed when
        ``dfs_reverse``), but returns the branch's cells so the controller can EXECUTE the continuation the
        survival rating relied on (QUALITY g3 L5: 12/14 credited via a turn the plan never commits to)."""
        m, A = self.m, self.A
        best = (0, -_INF, ())
        memo: dict = {}
        stack = [(start, heading, t0, _INF, ())]
        used = 0
        while stack:
            u, hd, t, marg, cells = stack.pop()
            used += 1
            if used > budget:
                break
            key = (u, t) if self.cfg.dfs_reverse else (u, hd, t)
            if memo.get(key, -_INF - 1) >= marg:
                continue
            memo[key] = marg
            if t - t0 >= horizon:
                if (horizon, marg) > best[:2]:
                    best = (horizon, marg, cells)
                    if marg >= 6:
                        break
                continue
            if (t - t0, marg) > best[:2]:
                best = (t - t0, marg, cells)
            if self.cfg.dfs_reverse:
                ex = sorted(m.pexits[u], key=lambda k: (k == hd, k != _REV[hd]))
            else:
                ex = [k for k in m.pexits[u] if k != _REV[hd]] or list(m.pexits[u])
            for k in ex:
                v = m.pnb[u][k]
                a = A[v]
                if a <= t + 1:
                    continue
                stack.append((v, k, t + 1, min(marg, a - (t + 1)), cells + (m.cells[v],)))
        self.expansions += used
        return best

    def survival_with(self, A2: list, moves: list, horizon: int) -> dict:
        """move_survival for ``moves`` under another arrival array (restores ``self.A``)."""
        saved = self.A
        try:
            self.A = A2
            return {k: self.move_survival(k, horizon) for k in moves}
        finally:
            self.A = saved

    def tracked_arrival(self, belief, obs_state, tick: float, lag_s: float, obs_ts) -> Optional[list]:
        """Earliest tick (relative to the FORECAST time of ``self.state``) a lethal fire may occupy each cell,
        from MEASURED tracking instead of the omnidirectional flood:

        * a lethal belief track seen on the last observed frame with a heading and a speed measured from
          cell-change intervals, still moving (cell change within 0.5 s): it walks along its heading, may take
          ANY non-reverse exit at a junction and reverses only at a dead end (observed: no reversal in ~1240
          tracked frame pairs); time = (steps - speed*lag) / r, r = min(1, 1.1 x measured cells/tick);
          cells it may already hold at the forecast time are 0, and a reversal band of 1-2 cells around them
          is 1/2 ticks (an unobserved short reversal stays covered);
        * every other lethal cell of the last OBSERVED frame (untracked, stalled, merged group) and every
          hazard: omnidirectional at player speed from (observed position - lag), exactly as worst case.
        None when there is no observed frame (no hook) -> caller keeps the worst case."""
        if obs_state is None or obs_ts is None:
            return None
        m, st = self.m, obs_state
        n = len(m.cells)
        A2 = [_INF] * n
        lag_t = lag_s / tick if tick > 0 else 0.0
        edible = frozenset(getattr(st, "edible_enemies", None) or ()) - st.enemies
        lethal = (st.enemies | st.frozen_enemies) - edible
        covered = set()
        for f in belief.fires:
            if f.colour != "lethal" or obs_ts - f.last_ts > 1e-6 or not (f.cells <= lethal):
                continue
            if f.heading is None or f.speed <= 0 or f.move_ts is None or obs_ts - f.move_ts > 0.5:
                continue
            r = min(1.0, max(0.4, 1.1 * f.speed * tick))
            walked = f.speed * lag_s
            # heading-aware BFS over (cell, heading) on the enemy graph
            starts = [m.index[c] for c in f.cells if c in m.index]
            if not starts:
                continue
            covered |= set(f.cells)
            hd0 = _DIDX[f.heading]
            seen = {(i, hd0) for i in starts}
            front = [(i, hd0) for i in starts]
            steps = {i: 0 for i in starts}
            k = 0
            while front and k < self.cfg.arrival_limit:
                k += 1
                nxt = []
                for u, hd in front:
                    ex = [e for e in m.eexits[u] if e != _REV[hd]] or list(m.eexits[u])
                    for e in ex:
                        v = m.enb[u][e]
                        if v < 0 or (v, e) in seen:
                            continue
                        seen.add((v, e))
                        if v not in steps:
                            steps[v] = k
                        nxt.append((v, e))
                front = nxt
            now_cells = []
            for i, s in steps.items():
                t = (s - walked) / r
                if s <= walked + 1e-9:
                    now_cells.append(i)
                    A2[i] = 0
                else:
                    A2[i] = min(A2[i], max(0, int(t + 0.999)))   # ceil
            # reversal band around where it may be now
            ring = set(now_cells) or set(starts)
            for band in (1, 2):
                nring = set()
                for u in ring:
                    for e in m.eexits[u]:
                        v = m.enb[u][e]
                        if v >= 0 and A2[v] > band:
                            A2[v] = band
                            nring.add(v)
                ring = nring
        # untracked lethal cells + hazards: omnidirectional at player speed, lag-advanced
        seeds = [m.index[c] for c in (lethal - covered) if c in m.index]
        hz = [c for c in st.hazards if c in m.index]
        dist = {i: 0 for i in seeds}
        front = list(seeds)
        k = 0
        while front and k < self.cfg.arrival_limit:
            k += 1
            nxt = []
            for u in front:
                for e in m.eexits[u]:
                    v = m.enb[u][e]
                    if v >= 0 and v not in dist:
                        dist[v] = k
                        nxt.append(v)
            front = nxt
        for i, s in dist.items():
            A2[i] = min(A2[i], max(0, int(s - lag_t + 0.999)))
        for c in hz:                                    # static unknown icon cells: contact (pnb treats them as walls)
            A2[m.index[c]] = 0
        # predictions from the recogniser / tracker that are not explained by a measured track: keep at 1
        for c in getattr(self.state, "enemy_predictions", ()):
            i = m.index.get(c)
            if i is not None and m.cells[i] not in covered:
                A2[i] = min(A2[i], 1)
        return A2

    def move_survival(self, k: int, horizon: int) -> tuple[int, int]:
        v = self.m.pnb[self.p][k]
        a = self.A[v]
        if a <= 1:
            return (0, -_INF)
        if not self.cfg.lag_robust:
            t, marg = self._dfs(v, k, 1, horizon - 1)
            return (t + 1, min(marg, a - 1))
        res = self._settle(v, k, 1, a - 1, horizon)
        if k != self.ph and self.m.pnb[self.p][self.ph] >= 0:
            late = self._late_branch(k, horizon)
            if late < res:
                res = late
        return res

    def _settle(self, u: int, h: int, t: int, marg: int, horizon: int) -> tuple[int, int]:
        """Player on ``u`` at tick ``t`` heading ``h``: the NEXT key is decided on a later frame and also lands
        with the input lag, so the player keeps ``h`` for ``late_cells`` more cells (stops at a wall) before
        the free DFS may turn/reverse (v11's DFS turned on the very next cell: live death-1 probe 'right'
        14/14 via an instant reversal in a dead corridor)."""
        m, A = self.m, self.A
        for _ in range(max(0, int(self.cfg.settle_cells))):
            if t >= horizon:
                break
            nxt = m.pnb[u][h]
            if nxt < 0:
                break
            if A[nxt] <= t + 1:
                return (t, -_INF)
            t += 1
            marg = min(marg, A[nxt] - t)
            u = nxt
        if t >= horizon:
            return (horizon, marg)
        tt, mm = self._dfs(u, h, t, horizon - t)
        return (min(horizon, t + tt), min(marg, mm))

    def _late_branch(self, k: int, horizon: int) -> tuple[int, int]:
        """Survival when the key for a TURN/REVERSAL ``k`` acts one cell LATE (live L4 deaths: latency
        ~1.7 cells vs the forecast's 1, keys landed 16 ms after the planned cell): the player first moves one
        more cell along its heading; the server keeps the key buffered and applies it at the first cell where
        ``k`` is legal (live bot-key evidence: 106 taps applied at a later junction); from there free DFS."""
        m, A = self.m, self.A
        u, t, marg, h = self.p, 0, _INF, self.ph
        late = max(1, int(self.cfg.late_cells))
        for i in range(late + 6):
            if i >= late and m.pnb[u][k] >= 0:
                break                                    # buffered key applies here
            nxt = m.pnb[u][h]
            if nxt < 0:
                break                                    # stopped at a wall: the key applies (or a new one) here
            t += 1
            if A[nxt] <= t:
                return (t - 1, -_INF)                    # caught on the cells walked before the key acts
            marg = min(marg, A[nxt] - t)
            u = nxt
        v = m.pnb[u][k]
        if v < 0:
            tt, mm = self._dfs(u, h, t, horizon - t)
            return (min(horizon, t + tt), min(marg, mm))
        t += 1
        if A[v] <= t:
            return (t - 1, -_INF)
        return self._settle(v, k, t, min(marg, A[v] - t), horizon)

    def survives_from(self, cell: Cell, t0: int, horizon: int, came_from: Cell) -> bool:
        return self.survival_from(cell, t0, horizon) >= horizon

    def survival_from(self, cell: Cell, t0: int, horizon: int) -> int:
        """Worst-case ticks survived (capped at ``horizon``) after standing on ``cell`` at tick ``t0``;
        after eating, a reversal is allowed (the player may turn back the way it came)."""
        m = self.m
        i = m.index.get(cell)
        if i is None:
            return 0
        best = 0
        for k in m.pexits[i]:
            v = m.pnb[i][k]
            if self.A[v] <= t0 + 1:
                continue
            t, _ = self._dfs(v, k, t0 + 1, horizon - 1)
            best = max(best, t + 1)
            if best >= horizon:
                break
        return min(best, horizon)

    def path_cells(self, k: int) -> tuple:
        m = self.m
        p, out = self.p, []
        for _ in range(12):
            nxt = m.pnb[p][k]
            if nxt < 0:
                break
            p = nxt
            out.append(m.cells[p])
            if m.junction[p]:
                break
        return tuple(out)


def _path(parent: dict, start: Cell, goal: Cell) -> list:
    out = []
    c = goal
    while c != start:
        out.append(c)
        c = parent.get(c)
        if c is None:
            return []
    out.reverse()
    return out
