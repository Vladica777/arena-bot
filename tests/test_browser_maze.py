"""Contract tests for the local maze browser fixture (arena_bot/browser_maze.html).

Static checks always run. Behaviour checks execute the page's own script under
Node with a stub DOM, a recording canvas and fake timers (skipped when ``node``
is not installed). No real browser, UI or OS keys are involved.
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from arena_bot.lab import PALETTE
from arena_bot.maze import MAZE_PALETTE

HTML_PATH = Path(__file__).resolve().parents[1] / "arena_bot" / "browser_maze.html"
HTML = HTML_PATH.read_text("utf-8")


def _js_const(name: str) -> str:
    m = re.search(rf"const {name} = (.*?);\n", HTML, re.S)
    if not m:
        raise AssertionError(f"const {name} not found")
    return m.group(1)


MAZE = json.loads(_js_const("MAZE"))
PLAYER_SPAWN = tuple(json.loads(_js_const("PLAYER_SPAWN")))
ENEMY_SPAWNS = [tuple(c) for c in json.loads(_js_const("ENEMY_SPAWNS"))]
OPEN = {(x, y) for y, row in enumerate(MAZE) for x, ch in enumerate(row) if ch == "."}


def _neighbors(cell):
    x, y = cell
    for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
        n = ((x + dx) % 20, y + dy)  # horizontal wrap (tunnel), no vertical wrap
        if 0 <= n[1] < 20 and n in OPEN:
            yield n


def _bfs(src):
    dist = {src: 0}
    q = deque([src])
    while q:
        c = q.popleft()
        for n in _neighbors(c):
            if n not in dist:
                dist[n] = dist[c] + 1
                q.append(n)
    return dist


class StaticContract(unittest.TestCase):
    def test_dom_contract(self):
        self.assertIn("<title>Maze Vision Lab — local test fixture</title>", HTML)
        self.assertRegex(HTML, r'<canvas id="board" width="480" height="480"')
        self.assertIn("#board { display: block; width: 480px; height: 480px;", HTML)
        for bid in ("start", "pause", "reset"):
            self.assertEqual(HTML.count(f'id="{bid}"'), 1, bid)
        self.assertIn("COLS = 20, ROWS = 20, CELL = 24, TICK_MS = 180", HTML)

    def test_locator_frame_matches_browser_lab(self):
        lab = (HTML_PATH.parent / "browser_lab.html").read_text("utf-8")
        for pattern in (r"\.frame \{[^}]*\}", r"\.dot \{[^}]*\}", r"\.dot\.(?:tl|tr|bl|br) \{[^}]*\}"):
            self.assertEqual(re.findall(pattern, HTML), re.findall(pattern, lab), pattern)
        for corner in ("tl", "tr", "bl", "br"):
            self.assertEqual(HTML.count(f'class="dot {corner}"'), 1)
        self.assertEqual(HTML.lower().count("#ff00ff"), 1)  # magenta only on the dots

    def test_palette(self):
        palette = json.loads(_js_const("PALETTE"))
        self.assertEqual(palette, MAZE_PALETTE)
        self.assertEqual({k: palette[k] for k in PALETTE}, PALETTE)
        self.assertEqual(palette["enemy"], [222, 70, 90])

    def test_self_contained_and_passive(self):
        self.assertNotRegex(HTML, r"(?i)\b(?:https?:|wss?:)?//[a-z0-9]")
        self.assertNotRegex(HTML, r"(?i)<(?:link|img|iframe|object|embed)\b")
        self.assertNotRegex(HTML, r"(?i)<script[^>]*\bsrc=")
        self.assertNotRegex(HTML, r"(?i)iqos|pac-?man")
        # No synthetic input / autopilot: the page never fabricates key events.
        self.assertNotRegex(HTML, r"dispatchEvent|KeyboardEvent|\.click\(\)|requestAnimationFrame")
        self.assertEqual(re.findall(r'fetch\("([^"]+)"', HTML), ["/metrics"])
        self.assertIn('variant: "maze", steps: g.steps, score: g.score, alive: g.alive,', HTML)
        self.assertIn("running: g.running, lastKey: lastKey, keys: keys", HTML)

    def test_maze_layout(self):
        self.assertEqual(len(MAZE), 20)
        self.assertTrue(all(len(r) == 20 and set(r) <= {"#", "."} for r in MAZE))
        border = {(x, y) for x in range(20) for y in (0, 19)} | {(x, y) for x in (0, 19) for y in range(20)}
        open_border = sorted(border & OPEN)
        self.assertEqual(len(open_border), 2)
        (x0, y0), (x1, y1) = open_border
        self.assertEqual((x0, x1), (0, 19))
        self.assertEqual(y0, y1)  # one tunnel row, open at both horizontal edges
        self.assertTrue(all(c in OPEN for c in [(x, y0) for x in range(20)]))
        dist = _bfs(PLAYER_SPAWN)
        self.assertEqual(set(dist), OPEN, "maze must be connected")
        self.assertEqual([c for c in OPEN if len(list(_neighbors(c))) < 2], [], "no dead ends")
        self.assertGreaterEqual(len(ENEMY_SPAWNS), 1)
        for e in ENEMY_SPAWNS:
            self.assertIn(e, OPEN)
            self.assertGreaterEqual(dist[e], 6)


HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const PAL = JSON.parse(html.match(/const PALETTE = (\{.*?\});/)[1]);
const NAME = {};
for (const k in PAL) NAME["rgb(" + PAL[k].join(",") + ")"] = k;
const DIRS = {up: [0, -1], right: [1, 0], down: [0, 1], left: [-1, 0]};
const KEY = {up: "ArrowUp", right: "ArrowRight", down: "ArrowDown", left: "ArrowLeft"};

function page(search) {
  let now = 0, nextId = 1;
  const timers = new Map(), posts = [], keyListeners = [];
  let frame = [], path = [];
  const ctx = {
    fillStyle: "",
    fillRect(x, y, w, h) {
      if (x === 0 && y === 0 && w === 480 && h === 480) frame = [];
      frame.push({kind: NAME[this.fillStyle], cx: x + w / 2, cy: y + h / 2, size: w});
    },
    beginPath() { path = []; },
    moveTo(x, y) { path.push([x, y]); },
    lineTo(x, y) { path.push([x, y]); },
    arcTo(x1, y1, x2, y2) { path.push([x1, y1], [x2, y2]); },
    arc(x, y, r) { path.push([x - r, y - r], [x + r, y + r]); },
    closePath() {},
    fill() {
      const xs = path.map(p => p[0]), ys = path.map(p => p[1]);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
      frame.push({kind: NAME[this.fillStyle], cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, size: x1 - x0});
    },
  };
  const els = {};
  const el = id => els[id] || (els[id] = {
    id, disabled: false, textContent: "", listeners: [],
    addEventListener(t, f) { if (t === "click") this.listeners.push(f); },
    setAttribute() {}, blur() {}, getContext() { return ctx; },
  });
  const sandbox = {
    document: {getElementById: el},
    window: {addEventListener(t, f) { if (t === "keydown") keyListeners.push(f); }},
    location: {protocol: "http:", search: search},
    URLSearchParams, Math, JSON, Number, Set, Map, console,
    fetch(url, opts) { posts.push({url, body: JSON.parse(opts.body)}); return Promise.resolve({}); },
    setInterval(fn, ms) { const id = nextId++; timers.set(id, {fn, ms, at: now + ms, rep: true}); return id; },
    setTimeout(fn, ms) { const id = nextId++; timers.set(id, {fn, ms, at: now + ms, rep: false}); return id; },
    clearInterval(id) { timers.delete(id); },
    clearTimeout(id) { timers.delete(id); },
  };
  vm.runInNewContext(script, sandbox);
  const api = {
    posts,
    advance(ms) {
      const end = now + ms;
      for (;;) {
        let best = null;
        for (const [id, t] of timers) if (t.at <= end && (!best || t.at < best[1].at)) best = [id, t];
        if (!best) break;
        const [id, t] = best;
        now = t.at;
        if (t.rep) t.at += t.ms; else timers.delete(id);
        t.fn();
      }
      now = end;
    },
    ticks(n) { api.advance(180 * n); },
    key(k) { keyListeners.forEach(f => f({key: k, preventDefault() {}})); },
    click(id) { el(id).listeners.forEach(f => f()); },
    disabled(id) { return el(id).disabled; },
    status() { return el("status").textContent; },
    last() { return posts.length ? posts[posts.length - 1].body : null; },
    state() {
      const cell = o => [Math.floor(o.cx / 24), Math.floor(o.cy / 24)];
      const of = k => frame.filter(o => o.kind === k);
      return {
        player: of("head").map(cell), enemies: of("enemy").map(cell),
        pellets: of("food").map(cell), walls: of("wall").map(cell),
        sizes: {head: of("head").map(o => o.size), food: [...new Set(of("food").map(o => o.size))],
                wall: [...new Set(of("wall").map(o => o.size))]},
        centered: frame.every(o => o.cx % 24 === 12 && o.cy % 24 === 12 || o.size === 480),
      };
    },
  };
  return api;
}

function nextDir(st) {  // test-side BFS helper: only used to prove the maze is clearable
  const k = c => c[0] + "," + c[1];
  const walls = new Set(st.walls.map(k)), pellets = new Set(st.pellets.map(k));
  const start = st.player[0], seen = new Map([[k(start), null]]), q = [start];
  for (let i = 0; i < q.length; i++) {
    const c = q[i];
    if (pellets.has(k(c))) {
      let cur = c, first = null;
      while (seen.get(k(cur))) { first = seen.get(k(cur)).d; cur = seen.get(k(cur)).from; }
      return first;
    }
    for (const d in DIRS) {
      const n = [(c[0] + DIRS[d][0] + 20) % 20, c[1] + DIRS[d][1]];
      if (n[1] < 0 || n[1] > 19 || walls.has(k(n)) || seen.has(k(n))) continue;
      seen.set(k(n), {from: c, d});
      q.push(n);
    }
  }
  return null;
}

const out = {};

// 1. Defaults: rendering, paused start, enemies, Escape, eventual capture.
{
  const p = page("");
  const s0 = p.state();
  out.initial = {state: s0, posts: p.posts.length, startDisabled: p.disabled("start"),
                 pauseDisabled: p.disabled("pause"), status: p.status()};
  p.advance(2000);
  out.pausedAfterWait = p.state().player;
  p.click("start");
  out.afterStart = p.last();
  p.ticks(2);
  p.key("Escape");
  out.afterEscape = {metrics: p.last(), player: p.state().player};
  p.advance(2000);
  out.afterEscapeWait = p.state().player;
  p.click("start");
  let t = 0;
  while (t < 3000 && p.last().alive) { p.ticks(1); t++; }
  out.capture = {ticks: t, metrics: p.last(), startDisabled: p.disabled("start"), status: p.status()};
  const before = JSON.stringify(p.state());
  p.click("start"); p.ticks(20);
  out.captureFrozen = JSON.stringify(p.state()) === before && !p.last().running;
  p.click("reset");
  out.afterReset = {metrics: p.last(), state: p.state()};
}

// 2. No enemies: straight run to a wall, one waiting turn, reversal.
{
  const p = page("?ghosts=0");
  out.g0enemies = p.state().enemies.length;
  p.click("start");
  p.key("ArrowUp");                 // blocked at spawn; must wait for the junction
  p.ticks(1); out.turn1 = p.state().player[0];
  p.ticks(1); out.turn2 = p.state().player[0];
  p.ticks(1); out.turn3 = p.state().player[0];
  p.ticks(10); out.turnRest = {player: p.state().player[0], metrics: p.last()};
  p.key("ArrowDown");               // reversal is allowed
  p.ticks(1); out.reverse = p.state().player[0];
  p.ticks(5); out.reverseMetrics = p.last();
  const q = page("?ghosts=0");
  q.click("start"); q.ticks(30);
  q.key("ArrowLeft");               // only to flush metrics; same heading
  out.noInputRun = {player: q.state().player[0], metrics: q.last()};
}

// 3. Input delay and stale-input rejection across reset.
{
  const p = page("?ghosts=0&input_delay_ms=230");
  p.click("start");
  p.key("ArrowRight");              // reversal, but only handled 230 ms later
  p.ticks(1); out.delay1 = p.state().player[0];
  p.ticks(1); out.delay2 = p.state().player[0];
  p.click("reset");
  p.key("ArrowDown");               // pending when reset is clicked -> must be dropped
  p.advance(50);
  p.click("reset");
  p.click("start");
  p.ticks(4); out.stale = p.state().player[0];
  p.key("ArrowLeft"); out.staleMetrics = p.last();
}

// 4. Clear the maze (test-side helper steers), completion persists until reset.
{
  const p = page("?ghosts=0");
  const total = p.state().pellets.length;
  p.click("start");
  let t = 0;
  while (t < 5000 && p.last().running) {
    const d = nextDir(p.state());
    if (d) p.key(KEY[d]);
    p.ticks(1); t++;
  }
  const m = p.last();
  p.click("start"); p.ticks(10);
  out.clear = {total, ticks: t, metrics: m, after: p.last(), pellets: p.state().pellets.length,
               startDisabled: p.disabled("start"), status: p.status()};
  p.key("ArrowUp"); p.ticks(10);
  out.clearFrozen = p.last();
  p.click("reset");
  out.clearReset = {metrics: p.last(), pellets: p.state().pellets.length};
}

process.stdout.write(JSON.stringify(out));
"""


@unittest.skipUnless(shutil.which("node"), "node not installed")
class ScriptBehaviour(unittest.TestCase):
    out: dict

    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            harness = Path(tmp) / "harness.js"
            harness.write_text(HARNESS, "utf-8")
            proc = subprocess.run(["node", str(harness), str(HTML_PATH)], capture_output=True,
                                  text=True, timeout=60, cwd=tmp)
        if proc.returncode != 0:
            raise AssertionError(f"node harness failed:\n{proc.stderr}")
        cls.out = json.loads(proc.stdout)

    def test_initial_render_and_paused(self):
        init = self.out["initial"]
        st = init["state"]
        self.assertEqual(st["player"], [list(PLAYER_SPAWN)])
        self.assertEqual(sorted(map(tuple, st["enemies"])), sorted(ENEMY_SPAWNS[:3]))
        self.assertEqual(len(st["pellets"]), len(OPEN) - 1)
        self.assertEqual(len(st["walls"]), 400 - len(OPEN))
        self.assertTrue(st["centered"])
        self.assertEqual(st["sizes"], {"head": [18], "food": [8], "wall": [20]})
        self.assertEqual(init["posts"], 0)
        self.assertFalse(init["startDisabled"])
        self.assertTrue(init["pauseDisabled"])
        self.assertIn("Paused", init["status"])
        self.assertEqual(self.out["pausedAfterWait"], st["player"])

    def test_metrics_schema_and_start_pause(self):
        m = self.out["afterStart"]
        self.assertEqual(m, {"variant": "maze", "steps": 0, "score": 0, "alive": True,
                             "running": True, "lastKey": None, "keys": 0})
        esc = self.out["afterEscape"]
        self.assertFalse(esc["metrics"]["running"])
        self.assertEqual(esc["metrics"]["steps"], 2)
        self.assertEqual(self.out["afterEscapeWait"], esc["player"])

    def test_enemies_capture_and_freeze(self):
        cap = self.out["capture"]
        self.assertLess(cap["ticks"], 3000)
        self.assertFalse(cap["metrics"]["alive"])
        self.assertFalse(cap["metrics"]["running"])
        self.assertTrue(cap["startDisabled"])
        self.assertIn("Caught", cap["status"])
        self.assertTrue(self.out["captureFrozen"])
        reset = self.out["afterReset"]
        self.assertEqual((reset["metrics"]["alive"], reset["metrics"]["running"],
                          reset["metrics"]["steps"], reset["metrics"]["score"]), (True, False, 0, 0))
        self.assertEqual(reset["state"]["player"], [list(PLAYER_SPAWN)])

    def test_waiting_turn_wall_stop_and_reversal(self):
        self.assertEqual(self.out["g0enemies"], 0)
        # Spawn (9,15) heading left; Up is blocked until (8,15), then taken once.
        self.assertEqual(self.out["turn1"], [8, 15])
        self.assertEqual(self.out["turn2"], [8, 14])
        self.assertEqual(self.out["turn3"], [8, 13])
        rest = self.out["turnRest"]
        self.assertEqual(rest["player"], [8, 13])     # stopped against the wall, turn cleared
        self.assertEqual(rest["metrics"]["steps"], 3)
        self.assertEqual(self.out["reverse"], [8, 14])
        rm = self.out["reverseMetrics"]
        self.assertEqual((rm["lastKey"], rm["keys"]), ("ArrowDown", 2))
        # Without input the page never steers: left until the wall at (3,15), then rest.
        run = self.out["noInputRun"]
        self.assertEqual(run["player"], [4, 15])
        self.assertEqual((run["metrics"]["steps"], run["metrics"]["score"]), (5, 5))

    def test_input_delay_and_stale_rejection(self):
        self.assertEqual(self.out["delay1"], [8, 15])   # key not yet handled at 180 ms
        self.assertEqual(self.out["delay2"], [9, 15])   # handled at 230 ms -> reversed
        self.assertEqual(self.out["stale"], [5, 15])    # stale Down never applied
        sm = self.out["staleMetrics"]
        self.assertEqual((sm["steps"], sm["keys"], sm["running"]), (4, 3, True))

    def test_clear_persists_until_reset(self):
        c = self.out["clear"]
        self.assertEqual(c["metrics"]["score"], c["total"])
        self.assertEqual(c["metrics"]["score"], len(OPEN) - 1)
        self.assertTrue(c["metrics"]["alive"])
        self.assertFalse(c["metrics"]["running"])
        self.assertEqual(c["after"], c["metrics"])      # Start is ignored once cleared
        self.assertEqual(c["pellets"], 0)
        self.assertTrue(c["startDisabled"])
        self.assertIn("Cleared", c["status"])
        frozen = self.out["clearFrozen"]
        self.assertEqual((frozen["steps"], frozen["score"], frozen["running"]),
                         (c["metrics"]["steps"], c["total"], False))
        r = self.out["clearReset"]
        self.assertEqual((r["metrics"]["score"], r["metrics"]["steps"], r["pellets"]), (0, 0, c["total"]))


if __name__ == "__main__":
    unittest.main()
