"""IQOS Flow (Snake) bonus items: recognition features, values, effects and the target choice.

Items (game tutorial legend; effect names as the game sends them):

=================  ============================  ======================================================
kind               looks like                    effect
=================  ============================  ======================================================
``extra10``        purple hexagon, white "10"    +10 points
``extra50``        orange hexagon, white "50"    +50 points
``triple``         red hexagon, white "3x"       triple points for a while
``shield``         teal helmet, black visor      walls do not kill: the snake wraps to the other side
``shrink``         teal scissors, grey blades    length halved
``speed``          orange lightning bolt         +50 % speed  (game: ``speedBoost``)
``freeze``         orange-red snowflake          the snake stops (game: ``slowDown``; ~5 s measured)
``barrier``        dark grey tile                static obstacle
=================  ============================  ======================================================

Measured on recorded rounds: one bonus item on the board at a time, spawned
when food is eaten; an item nobody takes disappears after ~5.5 s; the freeze lasted ~5 s; +10/+50 add
exactly 10/50 to the HUD score. Recognition uses colour and shape statistics only (no game artwork is
needed at run time).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from .model import Cell, GameState

ITEM_LIFETIME_S = 5.5         # measured: two untaken helmets vanished after 5.48 / 5.47 s
EFFECT_S = {"freeze": 5.0, "speed": 5.0, "triple": 5.0, "shield": 5.0}   # freeze measured, others assumed
SHIELD_SAFE_S = 3.0           # wrap only this long after taking the helmet (its duration is unmeasured)
SPEED_FACTOR = 1.5

# Points per item (food = 1). ``triple`` ~ 2 extra points per food over its duration (~2 food).
VALUE = {"extra50": 50.0, "extra10": 10.0, "triple": 3.0, "shield": 0.5, "shrink": 0.5}
HARMLESS = frozenset(VALUE)                     # never treated as obstacles
AVOID = frozenset({"speed", "freeze", "barrier", "unknown"})


def classify_patch(rgb: np.ndarray, background) -> tuple[str, dict]:
    """Classify one cell-sized RGB patch (uint8, HxWx3) around an item.

    Returns ``(kind, features)``. Thresholds come from the game's own sprites blended on the board
    background and from the recorded live frames.
    """
    p = rgb.reshape(-1, 3).astype(np.int16)
    bg = np.asarray(background, dtype=np.int16)
    fg = np.abs(p - bg).max(1) > 18
    n = max(1, len(p))
    if fg.sum() < 0.04 * n:
        return "unknown", {"fg": float(fg.mean())}
    r, g, b = p[:, 0], p[:, 1], p[:, 2]
    mx, mn = p.max(1), p.min(1)
    cyan = fg & (b - r > 25) & (g - r > 25)
    dark = fg & (mx < 60)
    grey = fg & (mx - mn < 28) & (mx > bg.max() + 25)
    white = fg & (mn > 185)
    purple = fg & (b > r) & (r > g + 15) & (b - g > 45)
    orange = fg & (r > 170) & (g > 105) & (g < 175) & (b < 125) & (r - b > 80)
    red = fg & (r > 150) & (g < 105) & (r - g > 85)
    f = {k: float(v.sum()) / n for k, v in (("fg", fg), ("cyan", cyan), ("dark", dark), ("grey", grey),
                                            ("white", white), ("purple", purple), ("orange", orange),
                                            ("red", red))}
    h, w = rgb.shape[:2]
    ys, xs = np.nonzero(fg.reshape(h, w) & ~cyan.reshape(h, w)) if (fg & ~cyan).any() else (np.array([0]), np.array([0]))
    f["aspect"] = float((xs.max() - xs.min() + 1) / max(1, ys.max() - ys.min() + 1))
    if f["cyan"] >= 0.10 and f["dark"] >= 0.03:
        return "shield", f
    if f["cyan"] >= 0.06 and f["grey"] >= 0.03:
        return "shrink", f
    if f["purple"] >= 0.12:
        return "extra10", f
    # orange/red family: saturated pixels with red well above blue
    sat = fg & (mx - mn > 70) & (r > b + 60)
    f["sat"] = float(sat.sum()) / n
    if f["sat"] >= 0.12:
        q = p[sat]
        f["g_r"] = float((q[:, 1] / np.maximum(1, q[:, 0])).mean())
        f["b_r"] = float((q[:, 2] / np.maximum(1, q[:, 0])).mean())
        hexagon = f["white"] >= 0.02 or f["sat"] >= 0.5      # filled hexagon with white digits
        if hexagon:
            return ("extra50" if f["g_r"] >= 0.6 else "triple"), f
        if f["g_r"] >= 0.68:
            return "extra50", f
        # lightning: pure orange-red and narrower than tall; snowflake: square, a little blue
        return ("speed" if f["b_r"] < 0.12 or f["aspect"] < 0.9 else "freeze"), f
    if f["fg"] >= 0.7 and (mx[fg] < bg.max() - 20).mean() > 0.6 and (mx - mn)[fg].mean() < 25:
        return "barrier", f
    return "unknown", f


@dataclass
class ItemTracker:
    """Per-round item bookkeeping: first sighting (remaining lifetime), pickups and active effects."""

    first_seen: dict = field(default_factory=dict)      # cell -> (kind, t)
    effects: dict = field(default_factory=dict)         # kind -> until (monotonic)
    shield_since: Optional[float] = None
    taken: list = field(default_factory=list)           # (t, kind, cell)
    seen: list = field(default_factory=list)            # (t, kind, cell)
    new_events: list = field(default_factory=list)

    def update(self, state: GameState, items: dict, now: float) -> list:
        """``items``: cell -> kind seen this frame. Returns the kinds picked up by the head this frame."""
        picked = []
        head = state.snake[0] if state.snake else None
        for cell, kind in items.items():
            old = self.first_seen.get(cell)
            if old is None or old[0] != kind:
                self.first_seen[cell] = (kind, now)
                self.seen.append((now, kind, cell))
                self.new_events.append({"ev": "item_kind", "kind": kind, "cell": list(cell)})
        for cell in list(self.first_seen):
            if cell in items:
                continue
            kind, t0 = self.first_seen.pop(cell)
            if head is not None and abs(head[0] - cell[0]) + abs(head[1] - cell[1]) <= 1:
                picked.append(kind)
                self.taken.append((now, kind, cell))
                if kind in EFFECT_S:
                    self.effects[kind] = now + EFFECT_S[kind]
                if kind == "shield":
                    self.shield_since = now
                self.new_events.append({"ev": "item_taken", "kind": kind, "cell": list(cell),
                                        "visible_s": round(now - t0, 2)})
            else:
                self.new_events.append({"ev": "item_expired", "kind": kind, "cell": list(cell),
                                        "visible_s": round(now - t0, 2)})
        for k, until in list(self.effects.items()):
            if now >= until:
                del self.effects[k]
        return picked

    def active(self, kind: str, now: float) -> bool:
        return self.effects.get(kind, -1.0) > now

    def shield_wrap(self, now: float) -> bool:
        return self.shield_since is not None and now - self.shield_since < SHIELD_SAFE_S

    def remaining(self, cell: Cell, now: float) -> float:
        k = self.first_seen.get(cell)
        return ITEM_LIFETIME_S - (now - k[1]) if k else ITEM_LIFETIME_S


def planning_state(state: GameState, items: dict, tracker: Optional[ItemTracker], now: float,
                   wrap_ok: bool = True) -> GameState:
    """The state the planner sees: harmless items are not obstacles, walls wrap while the helmet is safe."""
    harmless = {c for c, k in items.items() if k in HARMLESS}
    obstacles = frozenset(c for c in state.obstacles if c not in harmless)
    wrap = state.wrap or bool(wrap_ok and tracker is not None and tracker.shield_wrap(now))
    if obstacles == state.obstacles and wrap == state.wrap:
        return state
    return replace(state, obstacles=obstacles, wrap=wrap)


def choose_target(state: GameState, items: dict, tracker: Optional[ItemTracker], now: float,
                  tick_s: float, dist) -> Optional[tuple]:
    """Best target by points per move: food (1 point) or a harmless item reachable before it expires.

    ``dist(cell)`` is the planner's BFS distance (moves) or None. Returns ``(cell, kind, value, moves)``
    or None to keep the plain food target.
    """
    best = None
    for f in state.food:
        d = dist(f)
        if d is not None:
            v = 3.0 if tracker is not None and tracker.active("triple", now) else 1.0
            cand = (v / (d + 1.0), f, "food", v, d)
            best = cand if best is None or cand[0] > best[0] else best
    fill = len(state.snake) / float(state.width * state.height)
    for cell, kind in items.items():
        if kind not in VALUE:
            continue
        v = VALUE[kind]
        if kind == "shrink" and fill > 0.3:
            v = 4.0                     # cramped: halving the length is worth a detour
        d = dist(cell)
        if d is None:
            continue
        left = tracker.remaining(cell, now) if tracker is not None else ITEM_LIFETIME_S
        if d * tick_s > left - 0.4:
            continue                    # gone before we get there
        cand = (v / (d + 1.0), cell, kind, v, d)
        if best is None or cand[0] > best[0]:
            best = cand
    if best is None or best[2] == "food":
        return None
    return best[1:]
