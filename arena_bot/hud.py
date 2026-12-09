"""Low-frequency HUD reader for IQOS Maze: lives ("Vieți N"), score ("Scor N") and level clock ("Timp N").

runtime (for the v16 planner): the planner reads ``planner.lives_hint`` (int, None = unknown) to set its
risk budget, and ``planner.time_left_hint`` (seconds left on the level clock, None = unknown). The HUD is a
row of text pills just above the board, inside the capture frame the worker already grabs (the capture ROI is
padded by >= 3 cells per side), so no extra capture is needed.

Hot-path cost: ``offer()`` only checks a clock and, at most once per ``interval_s`` (1 Hz), copies a small
strip of the frame and hands it to a background thread that runs the OS's OCR (macOS: Apple Vision
``MacTextReader``; see ``platform.ocr``), its own instance: never contends with the restart scanner's lock. ``offer()`` never waits: a strip arriving while the
previous OCR still runs is dropped. ``hints()`` returns the latest validated reading; anything older than
``stale_s`` or not confirmed is None. The level number is not shown in the in-game HUD ("Nivel" appears only on
the game-over dialog), so ``level_hint`` is never set from here.
"""
from __future__ import annotations

import re
import threading
import time
import unicodedata
from typing import Any

import numpy as np

_LIVES = re.compile(r"vie\w{0,3}\W{0,3}(\d{1,2})\b")
_SCORE = re.compile(r"scor\w?\W{0,3}(\d{1,7})\b")
_TIME = re.compile(r"timp\W{0,3}(\d{1,3})\b")


def _norm(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(stripped.casefold().split())


def parse_hud(boxes: Any) -> dict[str, int]:
    """{'lives', 'score', 'time_left'} found in OCR boxes (objects with ``.text`` and ``.rect``, or strings)."""
    items = []
    for b in boxes or ():
        text = getattr(b, "text", b)
        rect = getattr(b, "rect", None)
        if not isinstance(text, str):
            continue
        items.append(((rect[1] if rect else 0.0), (rect[0] if rect else 0.0), text))
    # One HUD row: left-to-right. (Rows differ by > 1 box height only for stray text; keep reading order.)
    items.sort(key=lambda it: (round(it[0] / 40.0), it[1]))
    line = _norm(" ".join(t for _, _, t in items))
    out: dict[str, int] = {}
    m = _LIVES.search(line)
    if m and 0 <= int(m.group(1)) <= 9:
        out["lives"] = int(m.group(1))
    m = _SCORE.search(line)
    if m:
        out["score"] = int(m.group(1))
    m = _TIME.search(line)
    if m and 0 <= int(m.group(1)) <= 600:
        out["time_left"] = int(m.group(1))
    return out


def hud_strip(frame: np.ndarray, geo: Any) -> np.ndarray | None:
    """The HUD row above the board (``geo``: BoardGeometry in frame pixels), or None if it is not in the frame.

    Live layout: the pills are centred ~1.9 cell
    pitches above the board's top edge, ~1.05 pitches tall, spanning the board width."""
    if frame is None or geo is None:
        return None
    try:
        px, py = float(geo.pitch_x), float(geo.pitch_y)
        x0, y0, w = float(geo.x), float(geo.y), float(geo.width)
    except (AttributeError, TypeError, ValueError):
        return None
    if px <= 0 or py <= 0:
        return None
    h, fw = frame.shape[:2]
    top, bottom = int(round(y0 - 3.1 * py)), int(round(y0 - 0.75 * py))
    left, right = int(round(x0 - 0.5 * px)), int(round(x0 + w + 0.5 * px))
    top, left, right = max(0, top), max(0, left), min(fw, right)
    if bottom - top < 0.9 * py or right - left < 0.5 * w:
        return None
    return np.ascontiguousarray(frame[top:bottom, left:right])


def board_geometry(ctrl: Any) -> Any:
    """BoardGeometry (frame pixels) of the controller's tracker, or None."""
    cur = getattr(ctrl, "current", ctrl)
    tracker = getattr(cur, "tracker", None)
    try:
        return getattr(tracker, "last_geometry", None)
    except Exception:
        return None


def planners(ctrl: Any) -> list[Any]:
    """Distinct maze planner objects reachable from a (Continuous)Controller."""
    out: list[Any] = []
    for c in (ctrl, getattr(ctrl, "active", None), getattr(ctrl, "probe", None)):
        p = getattr(c, "maze_planner", None) if c is not None else None
        if p is not None and all(p is not q for q in out):
            out.append(p)
    return out


def apply_hints(ctrl: Any, hints: dict[str, Any]) -> int:
    """Set ``lives_hint`` / ``time_left_hint`` on every planner that declares them (hasattr guard: older
    planners are untouched). Returns the number of planners updated."""
    n = 0
    for p in planners(ctrl):
        done = False
        for key, attr in (("lives", "lives_hint"), ("time_left", "time_left_hint")):
            if hasattr(p, attr):
                try:
                    setattr(p, attr, hints.get(key))
                    done = True
                except Exception:
                    pass
        n += done
    return n


class HudReader:
    """Background, rate-limited HUD OCR. ``reader``: object with ``read(rgb) -> [TextBox]`` (default: a lazily
    created ``platform.ocr.default_text_reader()`` on the worker thread). ``threaded=False`` runs OCR inline (tests)."""

    def __init__(self, reader: Any = None, *, interval_s: float = 1.0, stale_s: float = 3.0,
                 clock: Any = time.monotonic, threaded: bool = True) -> None:
        self.reader = reader
        self.interval_s = float(interval_s)
        self.stale_s = float(stale_s)
        self.clock = clock
        self.threaded = threaded
        self.next_due = -1e18
        self.reads = 0
        self.errors = 0
        self.dropped = 0
        self.last_raw: dict[str, int] = {}
        self._lives = None          # (value, ts) confirmed
        self._lives_cand = None     # (value, count)
        self._time = None           # (value, ts)
        self._score = None          # (value, ts)
        self._lock = threading.Lock()
        self._job = None
        self._wake = threading.Event()
        self._busy = False
        self._thread = None
        self.disabled = False

    # ---------------------------------------------------------------- hot path
    def offer(self, frame: Any, geo: Any, now: float | None = None) -> bool:
        """Maybe queue one HUD strip of ``frame``; never blocks on OCR. True if a strip was taken."""
        if self.disabled:
            return False
        now = self.clock() if now is None else now
        if now < self.next_due:
            return False
        strip = hud_strip(frame, geo)
        if strip is None:
            return False
        self.next_due = now + self.interval_s
        if not self.threaded:
            self._run_one(strip, now)
            return True
        with self._lock:
            if self._busy:
                self.dropped += 1
                return False
            self._job = (strip, now)
            self._busy = True
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="hud-ocr")
            self._thread.start()
        self._wake.set()
        return True

    def hints(self, now: float | None = None) -> dict[str, Any]:
        now = self.clock() if now is None else now
        with self._lock:
            lives = self._lives[0] if self._lives and now - self._lives[1] <= self.stale_s else None
            t = None
            if self._time and now - self._time[1] <= self.stale_s:
                t = max(0.0, self._time[0] - max(0.0, now - self._time[1]))
            score = self._score[0] if self._score and now - self._score[1] <= self.stale_s else None
        return {"lives": lives, "time_left": t, "score": score}

    # ---------------------------------------------------------------- OCR side
    def _loop(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                job, self._job = self._job, None
            if job is not None:
                try:
                    self._run_one(*job)
                finally:
                    with self._lock:
                        self._busy = False

    def _run_one(self, strip: np.ndarray, ts: float) -> None:
        try:
            if self.reader is None:
                from .platform.ocr import default_text_reader
                self.reader = default_text_reader()
            got = parse_hud(self.reader.read(strip))
        except Exception:
            self.errors += 1
            if self.errors >= 5 and self.reads == 0:
                self.disabled = True          # no OCR backend: stop trying (hints stay None)
            return
        self.reads += 1
        self.ingest(got, ts)

    def ingest(self, got: dict[str, int], ts: float) -> None:
        """Validate one parsed reading taken at ``ts``. Lives: a first value is taken at once; a change needs
        two consecutive equal readings (one OCR slip never flips the risk budget). Timer: must not run up
        by more than 2 s within a level (a jump up = new level, accepted on the second reading)."""
        with self._lock:
            self.last_raw = dict(got)
            if "lives" in got:
                v = got["lives"]
                if self._lives is None or self._lives[0] == v:
                    self._lives, self._lives_cand = (v, ts), None
                else:
                    cand = self._lives_cand
                    if cand is not None and cand[0] == v:
                        self._lives, self._lives_cand = (v, ts), None
                    else:
                        self._lives_cand = (v, 1)
            if "time_left" in got:
                v = got["time_left"]
                if self._time is not None:
                    expect = self._time[0] - max(0.0, ts - self._time[1])
                    if v > expect + 2.0 and getattr(self, "_time_up", None) != v:
                        self._time_up = v               # wait for confirmation
                    else:
                        self._time, self._time_up = (float(v), ts), None
                else:
                    self._time = (float(v), ts)
            if "score" in got:
                self._score = (got["score"], ts)
