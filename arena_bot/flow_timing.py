"""Online timing model for IQOS Flow (Snake): tick, input latency, send lead.

How the game moves (observed in the game client)
------------------------------------------------
* The snake is simulated on the server. Every tick the server sends a
  snapshot (head cells + direction); the client draws the head gliding from
  where it is towards the new cell over 1.25 ticks. In steady state the drawn
  head therefore moves at one cell per tick and lags the server: a straight
  move becomes visible (the drawn head crosses into the new cell) 0.75 tick
  after the snapshot arrived, the first cell after a turn 0.625 tick after.
* A key is read by the client's frame loop (``key.isDown``), sent to the
  server, and applied on the first server tick after it arrives. Seen from the
  bot: a key sent at time ``t`` acts on the first snapshot that arrives at or
  after ``t + L`` (``L`` = key-to-snapshot latency, including capture delay).
* The client keeps one turn in flight: a second turn is queued (at most two)
  and sent when the server confirms the first, so it acts exactly one cell
  after the first (a "chain"). Turns two or more cells apart must be timed.

What is learned
---------------
* ``tick_ms``: median of recent snapshot-arrival intervals. Arrival times come
  from the observed cell changes corrected by the head's tween progress, so
  the estimate is not quantised by the capture rate. Three samples in a row
  that disagree with the estimate by more than 20 % in the same direction
  replace the window at once (speed boost, slow-down, a new level).
* ``latency_ms`` (``L``): every acknowledged turn gives an interval
  ``(A_hit - T - t_sent, A_hit - t_sent]`` (it acted on snapshot ``A_hit`` and
  not on the one before). The estimate is the middle of the (trimmed)
  intersection of recent intervals.
* Landing: each turn's planned cell is compared with the cell where it really
  turned (hit / early / late), logged for the recorder.

Lead
----
``prepare(now)`` finds the first snapshot ``A_j >= now + L`` (one more if the
slack is below ``LATE_MARGIN_MS``): the key sent now turns the snake at the
cell the server head holds just before ``A_j``. ``horizon`` is the number of
cells from the visible head to that cell; the planner plans from the forecast
state there. ``should_wait(now)`` holds a turn while the next frame would land
it on the same cell with the send time closer to the middle of its window, so
an error of up to half a tick in ``L`` still lands on the planned cell.

Values are kept per board size and level in
``flow_timing.json`` next to the settings file (:func:`arena_bot.platform.paths.settings_dir`, or the
directory of ``ARENA_BOT_SETTINGS``; override with
``ARENA_FLOW_TIMING_FILE``; ``ARENA_FLOW_TIMING_STORE=0`` disables it), so the
next round starts calibrated.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Optional

from .model import Cell, Direction, GameState
from .planner import advance
from .timing import InputTiming, _heading, _step_direction, _steps_between

__all__ = ["FlowTiming", "FlowTimingStore", "default_store_path"]

SEED_TICK_MS = 190.0        # measured live 2026-12-09 (26 rounds, 21x14, level 1): 186-200 ms per cell
SEED_LATENCY_MS = 110.0     # key -> snapshot arrival, measured on the acknowledged live turns
GLIDE_STRAIGHT = 0.75       # visible cell change after the snapshot, in ticks (client glide 1.25 ticks)
GLIDE_TURN = 0.625          # first cell after a turn (the new axis glides from 0 to 1 over 1.25 ticks)
LATE_MARGIN_MS = 25.0       # slack below this: the key is planned for the next cell
WALL_TARGET = 0.75          # send-slack target (fraction of a tick) when the cell after the turn is fatal
MIN_TICK_MS, MAX_TICK_MS = 60.0, 600.0


def default_store_path() -> Optional[Path]:
    if os.environ.get("ARENA_FLOW_TIMING_STORE", "1").strip().lower() in ("0", "off", "no", "false"):
        return None
    p = os.environ.get("ARENA_FLOW_TIMING_FILE")
    if p:
        return Path(p).expanduser()
    settings = os.environ.get("ARENA_BOT_SETTINGS")     # keep it next to a relocated settings file
    if settings:
        return Path(settings).expanduser().parent / "flow_timing.json"
    from .platform.paths import settings_dir
    return settings_dir() / "flow_timing.json"


class FlowTimingStore:
    """Learned tick/latency per board key (``"21x14:L1"``), one small JSON file. Never raises."""

    def __init__(self, path: Optional[Path]):
        self.path = Path(path) if path else None
        self.errors = 0

    def load(self, key: str) -> dict:
        if self.path is None:
            return {}
        try:
            data = json.loads(self.path.read_text())
            row = data.get("boards", {}).get(key) or {}
            return row if isinstance(row, dict) else {}
        except FileNotFoundError:
            return {}
        except Exception:
            self.errors += 1
            return {}

    def save(self, key: str, row: dict) -> bool:
        if self.path is None:
            return False
        try:
            try:
                data = json.loads(self.path.read_text())
                if not isinstance(data, dict):
                    data = {}
            except Exception:
                data = {}
            data.setdefault("format", "flow-timing-1")
            data.setdefault("boards", {})[key] = row
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
            os.replace(tmp, self.path)
            return True
        except Exception:
            self.errors += 1
            return False


class FlowTiming(InputTiming):
    """Drop-in for ``InputTiming`` in the Snake controller (same contract, plus lead and chain)."""

    WINDOW = 9
    SAVE_INTERVAL_S = 3.0

    def __init__(self, initial_delay_ms: float = 0, *, seed_tick_ms: float = SEED_TICK_MS,
                 seed_latency_ms: float = SEED_LATENCY_MS, store: Optional[FlowTimingStore] = None,
                 use_store: bool = True, max_horizon: int = 8, clock=time.monotonic):
        self.seed_tick_ms = float(seed_tick_ms)
        self.seed_latency_ms = float(seed_latency_ms)
        if store is None and use_store:
            store = FlowTimingStore(default_store_path())
        self.store = store
        self.clock = clock
        self.level = 1
        self.board_key: Optional[str] = None
        super().__init__(initial_delay_ms, max_horizon=max_horizon)

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        super().reset()
        self._arr_samples: deque[float] = deque(maxlen=self.WINDOW)
        self._lat_lo: deque[float] = deque(maxlen=12)
        self._lat_hi: deque[float] = deque(maxlen=12)
        self._latency: Optional[float] = None
        self._tick: Optional[float] = None
        self._arrival: Optional[float] = None       # arrival time of the snapshot holding the visible head
        self._prev_arrival: Optional[float] = None
        self._last_mv: Optional[Direction] = None
        self._obs_times: deque[float] = deque(maxlen=16)
        self._planned: Optional[Cell] = None
        self._planned_k: Optional[int] = None
        self._chain: Optional[tuple[Direction, float]] = None
        self._chained_planned: Optional[Cell] = None
        self.last_slack_ms: Optional[float] = None
        self.last_horizon: int = 0
        self.landings: list[dict] = []              # recent turns (recorder drains ``new_landings``)
        self.new_landings: list[dict] = []
        self.tick_changes = 0
        self.lost_turns = 0
        self.chains = 0
        self.hits = self.early = self.late = 0
        self._dirty = False
        self._last_save = -1e9
        self._seeded_from: Optional[str] = None

    def reset_tracking(self) -> None:
        super().reset_tracking()
        self._arrival = self._prev_arrival = None
        self._last_mv = None
        self._chain = None
        self._planned = self._planned_k = None

    def set_board(self, width: int, height: int, level: Optional[int] = None) -> None:
        """Select the stored calibration for this board size/level (seeds tick and latency once)."""
        if level is not None:
            self.level = int(level)
        key = f"{int(width)}x{int(height)}:L{self.level}"
        if key == self.board_key:
            return
        self.flush()
        self.board_key = key
        row = self.store.load(key) if self.store is not None else {}
        tick, lat = row.get("tick_ms"), row.get("latency_ms")
        if isinstance(tick, (int, float)) and MIN_TICK_MS <= tick <= MAX_TICK_MS:
            self.seed_tick_ms = float(tick)
        if isinstance(lat, (int, float)) and 0 <= lat <= 400:
            self.seed_latency_ms = float(lat)
        self._seeded_from = key if row else None

    # ------------------------------------------------------------ estimates
    @property
    def tick_ms(self) -> Optional[float]:
        if self._tick is not None:
            return self._tick
        return self.seed_tick_ms

    @property
    def latency_ms(self) -> float:
        return self._latency if self._latency is not None else self.seed_latency_ms

    @property
    def delay_ms(self) -> float:
        """Key-to-snapshot latency (the v1 key-to-visible median is ``visible_delay_ms``)."""
        return self.latency_ms

    @property
    def visible_delay_ms(self) -> float:
        return super().delay_ms

    @property
    def frame_ms(self) -> float:
        t = list(self._obs_times)
        if len(t) < 3:
            return 60.0
        return max(10.0, min(200.0, statistics.median(b - a for a, b in zip(t, t[1:])) * 1000.0))

    @property
    def phase_known(self) -> bool:
        return self._arrival is not None

    # ------------------------------------------------------------- observing
    def observe(self, state: GameState, now: float, progress: Optional[float] = None) -> None:
        if not state.snake:
            return
        self._effects_tick(now)
        self._obs_times.append(now)
        prev = self._last_state
        moved = prev is not None and prev.snake and state.snake[0] != prev.snake[0]
        pend = (self._pending_dir, self._pending_time, self._pending_head)
        heading = _heading(state)
        arrival = None
        mv_dir = None
        if moved:
            steps = _steps_between(prev, state)
            T = self.tick_ms or self.seed_tick_ms
            mv_dir = _step_direction(state, prev.snake[0], state.snake[0]) if steps == 1 else None
            # Turned = the head really moved along a new axis (the head sprite turns earlier, when the
            # snapshot arrives, so the drawn heading alone cannot tell).
            turned = mv_dir is not None and self._last_mv is not None and mv_dir != self._last_mv
            self._last_mv = mv_dir
            glide = GLIDE_TURN if turned else GLIDE_STRAIGHT
            speed = 1.25 if turned else 1.0
            if progress is not None and -0.55 <= progress <= 0.55:
                cross = now - (progress + 0.5) * speed * T / 1000.0
            else:
                cross = now - 0.5 * self.frame_ms / 1000.0
            arrival = cross - glide * T / 1000.0
            if self._arrival is not None and steps >= 1:
                per = (arrival - self._arrival) * 1000.0 / steps
                if MIN_TICK_MS <= per <= MAX_TICK_MS:
                    self._add_tick(per)
            self._prev_arrival, self._arrival = self._arrival, arrival
        # Chain: both turns may become visible in one frame (dropped frames).
        ch = self._chain
        super().observe(state, now)
        if moved and pend[0] is not None and self._pending_dir is None:
            self._landed(prev, state, pend, arrival, mv_dir)
            if ch is not None:
                self._promote_chain(state, ch)
        elif (moved and pend[0] is not None and ch is not None and heading == ch[0]
              and state.snake[0] != pend[2]):
            self.clear_pending()
            self.acknowledged += 1
            self._chain = None
            self._record_landing(pend[0], pend[1], None, None, arrival, note="chain_both")
        self._maybe_save()

    def _add_tick(self, per: float) -> None:
        cur = self._tick
        self._arr_samples.append(per)
        if cur is not None and len(self._arr_samples) >= 3:
            last = list(self._arr_samples)[-3:]
            if all(x > 1.2 * cur for x in last) or all(x < cur / 1.2 for x in last):
                self._arr_samples.clear()
                self._arr_samples.extend(last)
                self.tick_changes += 1
        if len(self._arr_samples) >= 2:
            self._tick = statistics.median(self._arr_samples)
        self._dirty = True

    def _landed(self, prev: GameState, state: GameState, pend, arrival: float, mv_dir=None) -> None:
        d, t_sent, head0 = pend
        T = self.tick_ms or self.seed_tick_ms
        if mv_dir is not None and mv_dir != d:
            # The head sprite already shows the new direction while the head is still gliding into
            # the turn cell: the turn snapshot arrived one tick after this cell's snapshot.
            turn_cell = state.snake[0]
            arrival = arrival + T / 1000.0
        else:
            turn_cell = state.neighbor(state.snake[0], d.opposite)
        hi = (arrival - t_sent) * 1000.0
        lo = hi - T
        if -50.0 <= hi <= 600.0:
            self._lat_hi.append(max(0.0, hi))
            self._lat_lo.append(lo)
            self._update_latency()
        self._record_landing(d, t_sent, turn_cell, head0, arrival, prev=prev)

    def _record_landing(self, d, t_sent, turn_cell, head0, arrival, prev=None, note=""):
        planned = self._planned
        res = "unknown"
        if planned is not None and turn_cell is not None:
            if turn_cell == planned:
                res = "hit"
                self.hits += 1
            elif prev is not None and head0 is not None:
                k_act = _cells_along(prev, head0, _heading(prev), turn_cell)
                k_plan = self._planned_k
                if k_act is not None and k_plan is not None:
                    res = "early" if k_act < k_plan else "late"
                else:
                    res = "late"
                if res == "early":
                    self.early += 1
                else:
                    self.late += 1
        row = {"dir": d.value if hasattr(d, "value") else str(d),
               "planned": list(planned) if planned else None,
               "actual": list(turn_cell) if turn_cell else None, "result": res,
               "latency_hi_ms": round((arrival - t_sent) * 1000.0, 1),
               "latency_ms": round(self.latency_ms, 1), "tick_ms": round(self.tick_ms or 0.0, 1)}
        if note:
            row["note"] = note
        self.landings.append(row)
        del self.landings[:-40]
        self.new_landings.append(row)
        self._planned = self._planned_k = None

    def _update_latency(self) -> None:
        lo, hi = sorted(self._lat_lo), sorted(self._lat_hi)
        if len(lo) >= 4:
            lo_b, hi_b = lo[-2], hi[1]           # trim one outlier on each side
        else:
            lo_b, hi_b = lo[-1], hi[0]
        if lo_b <= hi_b:
            est = 0.5 * (max(0.0, lo_b) + hi_b)
        else:
            est = max(0.0, statistics.median(hi) - 0.5 * (self.tick_ms or self.seed_tick_ms))
        est = min(400.0, est)
        self._latency = est if self._latency is None or len(hi) <= 2 else 0.5 * self._latency + 0.5 * est
        self._dirty = True

    def _promote_chain(self, state: GameState, ch) -> None:
        d2, t2 = ch
        self._chain = None
        self._pending_dir, self._pending_time, self._pending_head = d2, t2, state.snake[0]
        self._planned = self._chained_planned or state.snake[0]
        self._planned_k = 0
        self._chained_planned = None

    # ------------------------------------------------------------ item effects
    def expect_speed(self, factor: float, now: float, duration_s: float) -> None:
        """A speed item was taken: scale the tick at once (and back after ``duration_s``)."""
        if self._tick is None:
            self._tick = self.seed_tick_ms
        self._tick = max(MIN_TICK_MS, min(MAX_TICK_MS, self._tick / factor))
        self._arr_samples.clear()
        self._arr_samples.extend([self._tick] * 2)
        self._speed_revert = (now + duration_s, factor)

    def expect_freeze(self, now: float, duration_s: float) -> None:
        """A freeze item was taken: the snake stops; forget phase and pending keys until it moves again."""
        self._frozen_until = now + duration_s
        self.clear_pending()
        self._chain = None
        self._arrival = self._prev_arrival = None

    def frozen(self, now: float) -> bool:
        return getattr(self, "_frozen_until", -1.0) > now

    def _effects_tick(self, now: float) -> None:
        rv = getattr(self, "_speed_revert", None)
        if rv is not None and now >= rv[0]:
            self._speed_revert = None
            if self._tick is not None:
                self._tick = max(MIN_TICK_MS, min(MAX_TICK_MS, self._tick * rv[1]))
                self._arr_samples.clear()
                self._arr_samples.extend([self._tick] * 2)

    def note_lost(self) -> None:
        """A turn that was never acknowledged (dropped or not delivered): forget it, keep learning."""
        self.lost_turns += 1
        self.clear_pending()
        self._chain = None
        self._planned = self._planned_k = None

    # --------------------------------------------------------------- lead
    def prepare(self, now: float) -> int:
        """Compute ``horizon``/``last_slack_ms`` for a key sent at ``now``."""
        T = (self.tick_ms or self.seed_tick_ms) / 1000.0
        L = self.latency_ms / 1000.0
        if self._arrival is None or T <= 0:
            self.last_slack_ms = None
            self.last_horizon = max(0, min(self.max_horizon, math.floor((L + GLIDE_STRAIGHT * T) / T)))
            return self.last_horizon
        a0 = self._arrival
        j = max(1, math.ceil((now + L - a0) / T - 1e-9))
        slack = a0 + j * T - (now + L)
        if slack * 1000.0 < LATE_MARGIN_MS:
            j += 1
            slack += T
        self.last_slack_ms = slack * 1000.0
        self.last_horizon = max(0, min(self.max_horizon, j - 1))
        return self.last_horizon

    @property
    def horizon(self) -> int:
        return self.last_horizon

    def should_wait(self, now: float, wall_ahead: bool = False) -> bool:
        """True if sending one frame later lands on the same cell nearer the middle of its window.

        ``wall_ahead``: going straight past the turn cell is fatal, so a late landing kills while an
        early one (one cell before the corner) usually does not: aim at 3/4 of the window instead of
        its middle (send earlier)."""
        s = self.last_slack_ms
        if s is None:
            return False
        T = self.tick_ms or self.seed_tick_ms
        dt = self.frame_ms
        target = (WALL_TARGET if wall_ahead else 0.5) * T
        return s - dt >= LATE_MARGIN_MS and s > target + 0.5 * dt

    def command_sent(self, direction: Direction, state: GameState, now: float,
                     planned: Optional[Cell] = None) -> bool:
        ok = super().command_sent(direction, state, now)
        if ok:
            h = self.last_horizon
            self._planned_k = h
            self._planned = planned if planned is not None else _ahead(state, h)
        return ok

    def timed_out(self, now: float) -> bool:
        if self._pending_dir is None:
            return False
        T = (self.tick_ms or self.seed_tick_ms) / 1000.0
        limit = max(0.45, self.latency_ms / 1000.0 + (self.last_horizon + 3) * T)
        return now - self._pending_time > limit

    # -------------------------------------------------------------- chain
    def chain_ready(self, now: float, min_gap_s: float = 0.1) -> bool:
        """A second turn may be queued: one turn in flight, none chained, the first key released."""
        # The game sends the queued turn when the first is confirmed; it reaches the server in time for
        # the next tick only if the round trip is shorter than a tick.
        T = self.tick_ms or self.seed_tick_ms
        return (self._pending_dir is not None and self._chain is None and self._planned is not None
                and self.latency_ms < T and now - (self._pending_time or now) >= min_gap_s)

    def chain_forecast(self, state: GameState) -> Optional[GameState]:
        """State one cell after the pending turn's planned cell, heading the pending direction."""
        if self._pending_dir is None or self._planned is None or not state.snake:
            return None
        heading = _heading(state)
        cur = replace(state, direction=heading)
        pending = 0
        for _ in range(self.max_horizon + 1):
            if cur.snake[0] == self._planned:
                break
            res = advance(cur, heading, growth=self.growth, pending=pending)
            if res is None:
                return None
            body, pending, ate = res
            cur = replace(cur, snake=body, food=cur.food - {body[0]} if ate else cur.food)
        else:
            return None
        res = advance(cur, self._pending_dir, growth=self.growth, pending=pending)
        if res is None:
            return None
        body, pending, ate = res
        return replace(cur, snake=body, direction=self._pending_dir,
                       food=cur.food - {body[0]} if ate else cur.food)

    def chain_sent(self, direction: Direction, now: float, planned: Optional[Cell] = None) -> bool:
        if self._pending_dir is None or self._chain is not None:
            return False
        if direction in (self._pending_dir, self._pending_dir.opposite):
            return False
        self._chain = (direction, now)
        self._chained_planned = planned
        self.chains += 1
        return True

    @property
    def chained_direction(self) -> Optional[Direction]:
        return self._chain[0] if self._chain else None

    # -------------------------------------------------------------- persistence
    def snapshot(self) -> dict:
        return {"tick_ms": round(self.tick_ms or 0.0, 1), "latency_ms": round(self.latency_ms, 1),
                "slack_ms": None if self.last_slack_ms is None else round(self.last_slack_ms, 1),
                "horizon": self.last_horizon, "hits": self.hits, "early": self.early, "late": self.late,
                "lost": self.lost_turns, "chains": self.chains, "tick_changes": self.tick_changes,
                "seeded_from": self._seeded_from}

    def _maybe_save(self) -> None:
        if not self._dirty or self.store is None or self.board_key is None:
            return
        now = self.clock()
        if now - self._last_save < self.SAVE_INTERVAL_S:
            return
        self.flush(now)

    def flush(self, now: Optional[float] = None) -> None:
        if not self._dirty or self.store is None or self.board_key is None:
            return
        if self._tick is None and self._latency is None:
            return
        row = {"tick_ms": round(self.tick_ms or self.seed_tick_ms, 1),
               "latency_ms": round(self.latency_ms, 1),
               "turns": len(self._lat_hi), "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self.store.save(self.board_key, row)
        self._dirty = False
        self._last_save = self.clock() if now is None else now


def _ahead(state: GameState, n: int) -> Cell:
    head = state.snake[0]
    d = _heading(state)
    for _ in range(max(0, n)):
        nxt = state.neighbor(head, d)
        if nxt is None:
            break
        head = nxt
    return head


def _cells_along(state: GameState, start: Cell, d: Direction, target: Cell) -> Optional[int]:
    cur = start
    for k in range(0, 16):
        if cur == target:
            return k
        cur = state.neighbor(cur, d)
        if cur is None:
            return None
    return None
