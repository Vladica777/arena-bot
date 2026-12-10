"""Turn Snake (IQOS Flow) recordings into a game-facts table.

Usage:
  python -m arena_bot.flow_facts [REC_DIR ...] [--root <log dir>/rec] [--json OUT.json]

Without REC_DIR it reads every game directory under --root whose meta.json has format "flow-rec-1".
Each fact is printed with its value, the evidence count and its status: "measured (recording)" when the
recordings contain direct evidence, "unknown" when they do not.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path


def _jsonl(path: Path):
    out = []
    if not path.exists():
        return out
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def flow_games(root: Path):
    if not root.is_dir():
        return []
    games = []
    for d in sorted(root.iterdir()):
        try:
            meta = json.loads((d / "meta.json").read_text())
        except (OSError, ValueError):
            continue
        if meta.get("format") == "flow-rec-1":
            games.append(d)
    return games


def _med(v):
    return round(statistics.median(v), 1) if v else None


def analyse(dirs):
    grids = Counter()
    ms_cell, tk = [], []
    speed_len = []                 # (len, ms_per_cell)
    grow_by = Counter()
    grow_dt, grow_cells = [], []
    max_food = 0
    spawns = 0
    spawn_on_snake = 0
    items = []
    gone = []
    turns = []
    wrap_jumps = 0
    deaths = Counter()
    restart_gaps = []
    hud_rows = []
    keys = 0
    start_len = []
    planner_ms = []
    modes = Counter()
    item_ev, item_vis = Counter(), {}
    level_moves = Counter()        # v8: "1->2" level changes
    bar_cells = {}                 # v8: level -> barrier cell counts
    games = 0
    for d in dirs:
        frames = _jsonl(d / "frames.jsonl")
        events = _jsonl(d / "events.jsonl")
        if not frames and not events:
            continue
        games += 1
        last_sn = None
        wh = None
        first = True
        for f in frames:
            if "wait" in f:
                continue
            if "wh" in f:
                wh = tuple(f["wh"])
                grids[wh] += 1 if first else 0
            if "sn" in f:
                sn = [tuple(c) for c in f["sn"]]
                if first:
                    start_len.append(len(sn))
                    first = False
                if last_sn and wh and sn and last_sn[0] != sn[0]:
                    dx = abs(sn[0][0] - last_sn[0][0])
                    dy = abs(sn[0][1] - last_sn[0][1])
                    if (dx == wh[0] - 1 and dy == 0) or (dy == wh[1] - 1 and dx == 0):
                        wrap_jumps += 1
                last_sn = sn
                fd = [tuple(c) for c in f.get("fd", [])]
                max_food = max(max_food, len(fd))
            if "tk" in f:
                tk.append(f["tk"])
            if "k" in f:
                keys += 1
            if "pms" in f:
                planner_ms.append(f["pms"])
            if f.get("m"):
                modes[f["m"]] += 1
        lost_at = None
        last_frame = {}
        for e in events:
            ev = e.get("ev")
            if ev == "speed":
                ms_cell.append(e["ms_per_cell"])
                speed_len.append((e.get("len"), e["ms_per_cell"]))
            elif ev == "grow":
                grow_by[e.get("by")] += 1
                if e.get("dt_s") is not None:
                    grow_dt.append(e["dt_s"])
                if e.get("cells") is not None:
                    grow_cells.append(e["cells"])
            elif ev == "food_spawn":
                spawns += 1
            elif ev == "item_seen":
                items.append(e)
            elif ev in ("item_kind", "item_taken", "item_expired"):
                item_ev[(ev, e.get("kind"))] += 1
                if ev != "item_kind" and e.get("visible_s") is not None:
                    item_vis.setdefault(e.get("kind"), []).append(e["visible_s"])
            elif ev == "item_gone":
                gone.append(e)
            elif ev == "turn":
                turns.append(e["latency_s"])
            elif ev == "board_lost":
                lost_at = e.get("t")
                last_frame = e
            elif ev == "board_back" and lost_at is not None:
                lost_at = None
            elif ev == "hud":
                hud_rows.append(e)
            elif ev == "level_change":
                level_moves[f"{e.get('frm')}->{e.get('to')}"] += 1
                if e.get("barriers") is not None:
                    bar_cells.setdefault(str(e.get("to")), []).append(len(e["barriers"]))
            elif ev == "barriers" and e.get("level") is not None and e.get("cells"):
                bar_cells.setdefault(str(e["level"]), []).append(len(e["cells"]))
            elif ev in ("new_round", "game_end") and lost_at is not None:
                restart_gaps.append(round((e.get("t") or lost_at) - lost_at, 2))
        # death classification from the last frames before the board was lost for good
        last = [f for f in frames if "sn" in f or "hd" in f]
        if last:
            tail = last[-1]
            sn = None
            for f in reversed(frames):
                if "sn" in f:
                    sn = [tuple(c) for c in f["sn"]]
                    break
            hd = tail.get("hd")
            if sn and hd and wh:
                dx, dy = {"u": (0, -1), "d": (0, 1), "l": (-1, 0), "r": (1, 0)}[hd]
                nx, ny = sn[0][0] + dx, sn[0][1] + dy
                if not (0 <= nx < wh[0] and 0 <= ny < wh[1]):
                    deaths["wall (heading out of the board)"] += 1
                elif (nx, ny) in sn[1:-1]:
                    deaths["self (heading into body)"] += 1
                else:
                    deaths["other/unknown (timer, item, or recording ended)"] += 1
    speed_trend = None
    if len(speed_len) >= 6:
        speed_len.sort()
        half = len(speed_len) // 2
        a = statistics.median(v for _, v in speed_len[:half])
        b = statistics.median(v for _, v in speed_len[half:])
        speed_trend = {"short_snake_ms": round(a, 1), "long_snake_ms": round(b, 1),
                       "change_pct": round((b - a) / a * 100, 1) if a else None}
    score_per_food = None
    scores = [h.get("score") for h in hud_rows if h.get("score") is not None]
    if len(scores) >= 2 and sum(grow_by.values()):
        score_per_food = round((max(scores) - min(scores)) / max(1, sum(grow_by.values())), 2)
    times = [h.get("time_left") for h in hud_rows if h.get("time_left") is not None]
    levels = sorted({h.get("level") for h in hud_rows if h.get("level") is not None})

    def fact(name, value, n):
        return {"fact": name, "value": value, "evidence": n,
                "status": "measured (recording)" if n else "unknown"}

    rows = [
        fact("games analysed", games, games),
        fact("grid sizes [cols, rows]", {f"{w}x{h}": c for (w, h), c in grids.items()}, sum(grids.values())),
        fact("ms per cell (median of speed events)", _med(ms_cell), len(ms_cell)),
        fact("ms per cell (timing estimate, median)", _med(tk), len(tk)),
        fact("speed vs length", speed_trend, len(speed_len) if speed_trend else 0),
        fact("growth per food (segments: count)", dict(grow_by), sum(grow_by.values())),
        fact("time per food s (median)", _med(grow_dt), len(grow_dt)),
        fact("cells per food (median)", _med(grow_cells), len(grow_cells)),
        fact("starting length", Counter(start_len).most_common(3), len(start_len)),
        fact("max food items at once", max_food, spawns),
        fact("wrap-around jumps seen", wrap_jumps, wrap_jumps),
        fact("special items seen (cell, rgb, area)", [[i.get("cell"), i.get("rgb"), i.get("area_cells")]
                                                       for i in items[:12]], len(items)),
        fact("items reached by the head", sum(1 for g in gone if g.get("head_reached")), len(gone)),
        fact("item visible time s (median)", _med([g.get("visible_s") for g in gone if g.get("visible_s")]),
             len(gone)),
        fact("key -> visible turn s (median)", _med(turns), len(turns)),
        fact("round ends by cause", dict(deaths), sum(deaths.values())),
        fact("board lost -> next round s", _med(restart_gaps), len(restart_gaps)),
        fact("HUD time left at start s (max read)", max(times) if times else None, len(times)),
        fact("HUD score per food", score_per_food, len(scores)),
        fact("HUD levels seen", levels, len(levels)),
        fact("level changes (from -> to: count)", dict(level_moves), sum(level_moves.values())),
        fact("barrier cells per level (median)", {k: _med(v) for k, v in sorted(bar_cells.items())},
             sum(len(v) for v in bar_cells.values())),
        fact("keys sent", keys, keys),
        fact("planner ms (median / max)", [_med(planner_ms), max(planner_ms) if planner_ms else None],
             len(planner_ms)),
        fact("planner modes", dict(modes), sum(modes.values())),
    ]
    rows += timing_facts(dirs)
    return rows


_OPP = {"u": "d", "d": "u", "l": "r", "r": "l"}


def timing_facts(dirs):
    """Timing section: cell interval from the head track, keys that turned the snake, v2 landing/latency
    estimates (``turn_landing``/``timing``/``tick_change`` events), and items seen."""
    cell_ms, keys_turn, keys_acted, lat_hi = [], 0, 0, []
    landing = Counter()
    lat_est, tick_est, tick_changes, items = [], [], 0, []
    item_ev, item_vis = Counter(), {}
    for d in dirs:
        frames = _jsonl(d / "frames.jsonl")
        last_head = last_t = hd = None
        hd_changes = []
        sent = []
        for f in frames:
            if "t" not in f:
                continue
            if f.get("sn"):
                h = tuple(f["sn"][0])
                if last_head is not None and h != last_head and last_t is not None:
                    dt = (f["t"] - last_t) * 1000.0
                    if 60 <= dt <= 600:
                        cell_ms.append(dt)
                if h != last_head:
                    last_head, last_t = h, f["t"]
            if f.get("hd"):
                if hd is not None and f["hd"] != hd:
                    hd_changes.append((f["t"], f["hd"]))
                hd = f["hd"]
            if f.get("k") in _OPP and hd and f["k"] not in (hd, _OPP[hd]):
                sent.append((f.get("kt", f["t"]), f["k"]))
        for t, k in sent:
            keys_turn += 1
            hit = [ht for ht, nh in hd_changes if t <= ht <= t + 0.6 and nh == k]
            if hit:
                keys_acted += 1
                lat_hi.append(round((hit[0] - t) * 1000.0))
        for e in _jsonl(d / "events.jsonl"):
            ev = e.get("ev")
            if ev == "turn_landing":
                landing[e.get("result")] += 1
            elif ev == "timing":
                lat_est.append(e.get("latency_ms"))
                tick_est.append(e.get("tick_ms"))
            elif ev == "tick_change":
                tick_changes += 1
            elif ev == "item_seen":
                items.append(e)
            elif ev in ("item_kind", "item_taken", "item_expired"):
                item_ev[(ev, e.get("kind"))] += 1
                if ev != "item_kind" and e.get("visible_s") is not None:
                    item_vis.setdefault(e.get("kind"), []).append(e["visible_s"])

    def fact(name, value, n):
        return {"fact": name, "value": value, "evidence": n,
                "status": "measured (recording)" if n else "unknown"}

    colours = Counter(tuple(int(c) // 32 * 32 for c in (i.get("rgb") or (0, 0, 0))) for i in items)
    return [
        fact("timing: cell interval ms (median, head track)", _med(cell_ms), len(cell_ms)),
        fact("timing: turn keys that turned the snake", f"{keys_acted}/{keys_turn}", keys_turn),
        fact("timing: key -> drawn head turns ms (median)", _med(lat_hi), len(lat_hi)),
        fact("timing: v2 turn landing (hit/early/late)", dict(landing), sum(landing.values())),
        fact("timing: v2 learned latency ms (median)", _med([x for x in lat_est if x is not None]), len(lat_est)),
        fact("timing: v2 learned tick ms (median)", _med([x for x in tick_est if x]), len(tick_est)),
        fact("timing: speed changes detected", tick_changes, tick_changes),
        fact("items: sightings by colour (rgb/32)", {str(list(k)): v for k, v in colours.most_common(8)}, len(items)),
        fact("items: seen by kind (v3)", {k: v for (e, k), v in item_ev.items() if e == "item_kind"},
             sum(v for (e, k), v in item_ev.items() if e == "item_kind")),
        fact("items: taken by kind (v3)", {k: v for (e, k), v in item_ev.items() if e == "item_taken"},
             sum(v for (e, k), v in item_ev.items() if e == "item_taken")),
        fact("items: expired by kind (v3)", {k: v for (e, k), v in item_ev.items() if e == "item_expired"},
             sum(v for (e, k), v in item_ev.items() if e == "item_expired")),
        fact("items: visible s by kind (median)", {k: _med(v) for k, v in item_vis.items()},
             sum(len(v) for v in item_vis.values())),
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="*")
    from .platform.paths import log_dir
    ap.add_argument("--root", default=os.path.join(str(log_dir()), "rec"))
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    dirs = [Path(d) for d in a.dirs] or flow_games(Path(a.root))
    rows = analyse(dirs)
    for r in rows:
        print(f"{r['fact']:<42} {r['status']:<22} n={r['evidence']:<5} {json.dumps(r['value'])[:110]}")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
