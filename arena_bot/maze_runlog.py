"""Minimal automatic Maze run log: makes a poor run diagnosable afterwards.

Event based, append-only JSON lines, a few lines per minute of play (no per-frame records, no images):

  session     first observed board of this process (title/version, board size)
  level       board size or wall layout changed (new level / stage)
  life_lost?  HEURISTIC: the player cell jumped >= 3 walking-unrelated cells between two observed frames
              (respawn teleport); carries the last decisions and the last observed fire positions so the cause
              can be read afterwards. A tunnel wrap is excluded (wrap-aware distance).
  pickup      power icon consumed / board recolour (from the belief layer's own events)
  eat?        HEURISTIC: an edible fire cell next to / under the player vanished
  summary     every 30 s of observed play: decision modes, hunts, flee share, conversions, pellets left,
              tick estimate, planner CPU

Written only when enabled: the process main module is the product UI (``arena_bot.simple_ui`` /
``arena_bot.app``) or ``ARENA_MAZE_RUNLOG_DIR`` is set (instrumented runners). Tests and offline harnesses
write nothing. Location: ``$ARENA_MAZE_RUNLOG_DIR`` or the log dir (macOS ``~/Library/Logs/ArenaBot``, outside any build), one file
per UTC day ``maze-YYYYMMDD.jsonl``, hard cap 20 MB per file. Every error is swallowed: logging can never
break the controller.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, deque
from typing import Optional

__all__ = ["RunLog", "runlog_enabled"]

CAP_BYTES = 20 * 1024 * 1024
SUMMARY_S = 30.0
VERSION = "maze-v12-test"


def runlog_enabled() -> Optional[str]:
    """Directory to write to, or None (disabled)."""
    d = os.environ.get("ARENA_MAZE_RUNLOG_DIR")
    if d:
        return d
    main = sys.modules.get("__main__")
    spec = getattr(main, "__spec__", None)
    name = getattr(spec, "name", "") or ""
    if name in ("arena_bot.simple_ui", "arena_bot.app"):
        from .platform.paths import log_dir
        return str(log_dir())
    return None


def _wrap_dist(state, a, b) -> int:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    if getattr(state, "wrap", False):
        dx, dy = min(dx, state.width - dx), min(dy, state.height - dy)
    return dx + dy


class RunLog:
    def __init__(self, directory: Optional[str] = None, clock=time.time):
        self.dir = directory
        self.clock = clock
        self.reset()

    def reset(self) -> None:
        self._last = None               # (ts, player, dims)
        self._pellets = 0
        self._walls = None
        self._frames = deque(maxlen=10)  # compact fire summaries of the last observed frames
        self._modes = Counter()
        self._sum_t = None
        self._started = False
        self._edible_near = frozenset()
        self._ev_t = None
        self.counts = Counter()
        self.disabled = self.dir is None

    # ------------------------------------------------------------------ writing
    def _write(self, kind: str, **data) -> None:
        if self.disabled:
            return
        try:
            os.makedirs(self.dir, exist_ok=True)
            utc = time.gmtime(self.clock())
            path = os.path.join(self.dir, time.strftime("maze-%Y%m%d.jsonl", utc))
            if os.path.exists(path) and os.path.getsize(path) > CAP_BYTES:
                return
            rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", utc), "v": VERSION, "kind": kind}
            rec.update(data)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=_json_default, separators=(",", ":")) + "\n")
            self.counts[kind] += 1
        except Exception:
            self.disabled = True         # never retry a broken log path on the hot loop

    # ------------------------------------------------------------------ hooks
    def observe(self, state, ts: float, planner=None) -> None:
        """Once per OBSERVED frame (planner.sanitize hook)."""
        if self.disabled:
            return
        try:
            self._observe(state, ts, planner)
        except Exception:
            self.disabled = True

    def _observe(self, state, ts: float, planner) -> None:
        p = state.player
        dims = (state.width, state.height)
        walls = state.walls
        edible = frozenset(getattr(state, "edible_enemies", None) or ()) - state.enemies
        fires = sorted(state.enemies - state.hazards)
        self._frames.append((round(ts, 3), p, fires[:8], sorted(edible)[:8]))
        if not self._started:
            self._started = True
            self._sum_t = ts
            self._write("session", board=dims, wrap=bool(state.wrap), pellets=len(state.pellets))
        if self._last is not None:
            lts, lp, ldims = self._last
            refill = len(state.pellets) > self._pellets + 20       # board refilled = next level, same layout
            if dims != ldims or refill or (self._walls is not None and len(walls ^ self._walls) > 5):
                self._write("level", board=dims, pellets=len(state.pellets), gap_s=round(ts - lts, 2))
                self._summary(ts, planner, why="level")
            elif _wrap_dist(state, p, lp) >= 3 and ts - lts <= 30.0:
                self._write("life_lost?", at=p, before=lp, gap_s=round(ts - lts, 2), pellets=len(state.pellets),
                            frames=list(self._frames)[:-1], decisions=_decisions(planner, 24))
            # edible fire next to the player that vanished = probably eaten
            gone = self._edible_near - edible
            if gone and not (gone & state.enemies):
                self.counts["eat?"] += 1
                self._write("eat?", cells=sorted(gone), at=p)
        self._edible_near = frozenset(c for c in edible if _wrap_dist(state, c, p) <= 1)
        self._last = (ts, p, dims)
        self._walls = walls
        self._pellets = len(state.pellets)
        if planner is not None:
            ev = getattr(getattr(planner, "belief", None), "events", None)
            if ev:
                last = self._ev_t
                for t_ev, text in ev:
                    if (last is None or t_ev > last) and ("pickup" in text or "EXPIRING" in text):
                        self._write("pickup" if "pickup" in text else "flicker", text=text)
                self._ev_t = ev[-1][0]
        if self._sum_t is not None and ts - self._sum_t >= SUMMARY_S:
            self._summary(ts, planner)

    def decision(self, mode: str) -> None:
        if not self.disabled:
            self._modes[mode] += 1

    def _summary(self, ts: float, planner, why: str = "periodic") -> None:
        st = dict(getattr(planner, "stats", {}) or {})
        modes = dict(self._modes)
        tot = sum(modes.values()) or 1
        flee = sum(v for k, v in modes.items() if k in ("legacy-flee", "escape", "wait"))
        self._write("summary", why=why, span_s=round(ts - (self._sum_t or ts), 1), modes=modes,
                    flee_share=round(flee / tot, 3), hunts=st.get("hunt", 0), hunt_reject=st.get("hunt_reject", 0),
                    conversions=st.get("conversions", 0), errors=st.get("errors", 0),
                    tick_ms=round(1000 * planner.tick_s(), 1) if hasattr(planner, "tick_s") else None,
                    max_call_ms=round(1000 * st.get("max_call_s", 0.0), 1),
                    mean_call_ms=round(1000 * st.get("total_s", 0.0) / max(1, st.get("calls", 1)), 2),
                    eats=self.counts.get("eat?", 0))
        self._modes.clear()
        self._sum_t = ts


def _decisions(planner, n: int) -> list:
    log = getattr(planner, "decision_log", None)
    if not log:
        return []
    out = []
    for row in list(log)[-n:]:
        ts, cell, mode, d, reason = row[:5]
        out.append((round(ts, 2), cell, mode, d, reason[:60]))
    return out


def _json_default(o):
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return str(o)
