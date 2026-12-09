"""Contract tests for the opt-in restart overlay (``?round_ticks=N``) in the local fixtures.

Covers arena_bot/browser_lab.html and arena_bot/browser_maze.html. Static checks always run;
behaviour checks execute each page's own script under Node with a stub DOM (which, unlike the
older harnesses, tracks ``.hidden``), a recording canvas and fake timers. They are skipped when
``node`` is not installed. No real browser, OS input or network is involved: buttons are driven
by invoking the page's own registered click listeners, keys by its keydown listeners.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1] / "arena_bot"
PAGES = {"lab": ROOT / "browser_lab.html", "maze": ROOT / "browser_maze.html"}
HTML = {name: path.read_text("utf-8") for name, path in PAGES.items()}

HEADING = "Ai rămas fără încercări..."
BUTTON = "Începe din nou"
OLD_KEYS = {"variant", "steps", "score", "alive", "running", "lastKey", "keys"}
NEW_KEYS = OLD_KEYS | {"restartCount", "totalSteps"}


def _css_rule(html: str, selector: str) -> str:
    m = re.search(re.escape(selector) + r" \{([^}]*)\}", html)
    if not m:
        raise AssertionError(f"CSS rule {selector!r} not found")
    return m.group(1)


class StaticContract(unittest.TestCase):
    def test_overlay_markup_inside_frame(self):
        for name, html in HTML.items():
            with self.subTest(page=name):
                frame = re.search(r'<div class="frame">(.*?)\n  </div>', html, re.S)
                self.assertIsNotNone(frame)
                body = frame.group(1)
                # Locator dots first, then canvas, then the overlay - all inside the frame.
                self.assertLess(body.index('class="dot br"'), body.index('<canvas id="board"'))
                self.assertLess(body.index('<canvas id="board"'), body.index('id="round-over"'))
                self.assertRegex(body, r'<div id="round-over" class="round-over"[^>]*\bhidden>')
                self.assertIn(f">{HEADING}</h2>", body)
                self.assertIn(f'<button type="button" id="restart" class="pill">{BUTTON}</button>', body)
                for eid in ("round-over", "restart"):
                    self.assertEqual(html.count(f'id="{eid}"'), 1, eid)
                for eid in ("start", "pause", "reset"):     # existing ids unchanged
                    self.assertEqual(html.count(f'id="{eid}"'), 1, eid)

    def test_overlay_css_geometry_and_legibility(self):
        for name, html in HTML.items():
            with self.subTest(page=name):
                ov = _css_rule(html, ".round-over")
                # Exactly over the 480x480 canvas (frame padding is 18px), so the dots stay visible.
                for decl in ("position: absolute", "left: 18px", "top: 18px", "width: 480px",
                             "height: 480px", "line-height: normal", "display: flex"):
                    self.assertIn(decl, ov)
                bg = re.search(r"background: (#[0-9a-f]{6});", ov).group(1)   # opaque hex, no alpha
                self.assertLess(sum(int(bg[i:i + 2], 16) for i in (1, 3, 5)), 3 * 40, "dark backdrop")
                self.assertIn("display: none", _css_rule(html, ".round-over[hidden]"))
                h2 = _css_rule(html, ".round-over h2")
                size = int(re.search(r"font-size: (\d+)px", h2).group(1))
                self.assertTrue(16 <= size <= 20, size)
                self.assertIn("line-height: normal", h2)
                pill = _css_rule(html, ".round-over .pill")
                for decl in ("width: 180px", "height: 44px", "border-radius: 30px"):
                    self.assertIn(decl, pill)
                pill_size = int(re.search(r"font: \d+ (\d+)px/normal", pill).group(1))
                self.assertTrue(16 <= pill_size <= 20, pill_size)
                fg = re.search(r"background: (#[0-9a-f]{6});", pill).group(1)
                self.assertGreater(min(int(fg[i:i + 2], 16) for i in (1, 3, 5)), 0xc0, "light pill")
                # The frame itself keeps line-height 0 (locator geometry unchanged).
                self.assertIn("line-height: 0;", _css_rule(html, ".frame"))

    def test_overlay_css_identical_across_fixtures(self):
        pat = r"  \.round-over[^{]*\{[^}]*\}"
        self.assertEqual(re.findall(pat, HTML["lab"]), re.findall(pat, HTML["maze"]))
        self.assertEqual(len(re.findall(pat, HTML["lab"])), 4)

    def test_passive_and_unbranded(self):
        for name, html in HTML.items():
            with self.subTest(page=name):
                self.assertNotRegex(html, r"dispatchEvent|KeyboardEvent|\.click\(\)|requestAnimationFrame")
                self.assertNotRegex(html, r"(?i)iqos|pac-?man|\.focus\(|new Event\b|MouseEvent")
                self.assertEqual(html.lower().count("#ff00ff"), 1)
                self.assertEqual(re.findall(r'fetch\("([^"]+)"', html), ["/metrics"])
                self.assertIn("click(btn.restart, restart);", html)
                self.assertIn('restart: document.getElementById("restart")', html)
                # Default metrics literal is unchanged; new fields only behind the opt-in.
                self.assertIn("steps: g.steps, score: g.score, alive: g.alive,", html)
                self.assertIn("running: g.running, lastKey: lastKey, keys: keys};", html)
                self.assertIn("if (ROUND_TICKS > 0) { m.restartCount = restartCount; m.totalSteps = totalSteps; }",
                              html)


HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const PAL = JSON.parse(html.match(/const PALETTE = (\{.*?\});/)[1]);
const NAME = {};
for (const k in PAL) NAME["rgb(" + PAL[k].join(",") + ")"] = k;

function page(search) {
  let now = 0, nextId = 1, frame = [], path = [];
  const timers = new Map(), posts = [], keyListeners = [], blurred = [];
  const ctx = {
    fillStyle: "",
    fillRect(x, y, w, h) {
      if (x === 0 && y === 0 && w === 480 && h === 480) frame = [];
      frame.push({kind: NAME[this.fillStyle], cx: x + w / 2, cy: y + h / 2});
    },
    beginPath() { path = []; }, moveTo(x, y) { path.push([x, y]); }, lineTo(x, y) { path.push([x, y]); },
    arcTo(x1, y1, x2, y2) { path.push([x1, y1], [x2, y2]); },
    arc(x, y, r) { path.push([x - r, y - r], [x + r, y + r]); }, closePath() {},
    fill() {
      const xs = path.map(p => p[0]), ys = path.map(p => p[1]);
      frame.push({kind: NAME[this.fillStyle], cx: (Math.min(...xs) + Math.max(...xs)) / 2,
                  cy: (Math.min(...ys) + Math.max(...ys)) / 2});
    },
  };
  const els = {};
  const el = id => els[id] || (els[id] = {
    id, disabled: false, textContent: "", hidden: "unset", listeners: [],
    addEventListener(t, f) { if (t === "click") this.listeners.push(f); },
    setAttribute() {}, blur() { blurred.push(id); }, getContext() { return ctx; },
  });
  const sandbox = {
    document: {getElementById: el},
    window: {addEventListener(t, f) { if (t === "keydown") keyListeners.push(f); }},
    location: {protocol: "http:", search: search},
    URLSearchParams, Math, JSON, Number, Set, Map, console, String,
    fetch(url, opts) { posts.push(JSON.parse(opts.body)); return Promise.resolve({}); },
    setInterval(fn, ms) { const id = nextId++; timers.set(id, {fn, ms, at: now + ms, rep: true}); return id; },
    setTimeout(fn, ms) { const id = nextId++; timers.set(id, {fn, ms, at: now + ms, rep: false}); return id; },
    clearInterval(id) { timers.delete(id); }, clearTimeout(id) { timers.delete(id); },
  };
  vm.runInNewContext(script, sandbox);
  const api = {
    posts, blurred,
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
    listeners(id) { return el(id).listeners.length; },
    overlay() { return el("round-over").hidden; },
    disabled(id) { return el(id).disabled; },
    status() { return el("status").textContent; },
    last() { return posts.length ? posts[posts.length - 1] : null; },
    head() {
      const h = frame.filter(o => o.kind === "head");
      return h.length ? [Math.floor(h[0].cx / 24), Math.floor(h[0].cy / 24)] : null;
    },
    snap() {
      return {overlay: api.overlay(), metrics: api.last(), head: api.head(), status: api.status(),
              startDisabled: api.disabled("start"), posts: posts.length};
    },
  };
  return api;
}

const kind = process.argv[3];          // "lab" or "maze"
// A layout where the player never collides during the test: Flow wraps; ghosts=0 has no enemies.
const SAFE = kind === "lab" ? "mode=flow" : "ghosts=0";
const out = {};

// 1. Default (no round_ticks): overlay stays hidden through a natural loss; metrics keep old shape.
{
  const p = page("");
  out.defInit = p.snap();
  out.defListeners = p.listeners("restart");
  p.click("start");
  let t = 0;
  while (t < 3000 && p.last().alive) { p.ticks(1); t++; }
  out.defLoss = Object.assign(p.snap(), {ticks: t});
  const before = p.posts.length;
  p.click("restart");                  // ignored: the restart test is not enabled
  out.defRestartIgnored = {posts: p.posts.length - before, overlay: p.overlay(), metrics: p.last()};
  p.click("reset");
  out.defReset = p.snap();
  // Default safe layout runs past 15 ticks without being forced to stop.
  const q = page("?" + SAFE);
  q.click("start"); q.ticks(40);
  out.defLong = q.snap();
}

// 2. Forced end after 15 ticks, restart click, cumulative counters, Reset is not a restart.
{
  const p = page("?" + SAFE + "&round_ticks=15");
  out.init = p.snap();
  p.advance(5000);
  out.initWait = p.snap();
  p.click("start");
  out.started = p.snap();
  p.key("ArrowUp"); p.key("ArrowDown");           // keys count toward the cumulative total
  p.ticks(14);
  out.tick14 = p.snap();
  p.ticks(1);
  out.tick15 = p.snap();
  p.ticks(20);
  out.frozen = p.snap();
  p.click("start");                               // Start does not revive a finished round
  p.ticks(5);
  out.startIgnored = p.snap();
  p.click("restart");
  out.restarted = p.snap();
  out.restartBlurred = p.blurred.includes("restart");
  p.ticks(5);                                     // metrics are posted every 5 ticks
  out.round2tick5 = p.snap();
  p.key("ArrowLeft");
  p.ticks(10);
  out.round2end = p.snap();
  p.click("restart");
  p.ticks(5);
  out.round3tick5 = p.snap();
  p.click("restart");                             // mid-round: not a finished round -> ignored
  out.midRoundRestart = p.snap();
  p.click("reset");                               // Reset: paused fresh round, no restart counted
  out.reset = p.snap();
  p.ticks(30);
  out.resetWait = p.snap();
  p.click("start"); p.ticks(15);
  out.afterResetEnd = p.snap();
}

// 3. Delayed keys pending at the forced end must not replay into the restarted round.
{
  const p = page("?" + SAFE + "&round_ticks=15&input_delay_ms=300");
  p.click("start");
  p.ticks(14);
  p.key(kind === "lab" ? "ArrowDown" : "ArrowUp"); // handled 300 ms later: after tick 15
  p.ticks(1);
  out.delayEnd = p.snap();
  p.click("restart");                             // at t=2700; stale key fires at t=2820
  p.ticks(2);
  out.delayRound2 = p.snap();
  // Control: the same key issued inside the new round is applied after its delay.
  const q = page("?" + SAFE + "&round_ticks=15&input_delay_ms=300");
  q.click("start");
  q.key(kind === "lab" ? "ArrowDown" : "ArrowUp");
  q.ticks(2);
  out.delayControl = q.snap();
  const r = page("?" + SAFE + "&round_ticks=15");
  r.click("start"); r.ticks(2);
  out.noKey2 = r.snap();
}

// 4. Natural loss / win with the opt-in also shows the overlay; restart works from it.
{
  const p = page("?round_ticks=1000");      // lab: bounded Snake hits a wall; maze: 3 enemies
  p.click("start");
  let t = 0;
  while (t < 1000 && p.last().running) { p.ticks(1); t++; }
  out.natural = Object.assign(p.snap(), {ticks: t});
  p.click("restart");
  out.naturalRestart = p.snap();
}

// 5. Parameter bounds.
{
  const runTo = (search, n) => { const p = page(search); p.click("start"); p.ticks(n); return p.snap(); };
  out.bounds = {
    low4: runTo("?" + SAFE + "&round_ticks=2", 4), low5: runTo("?" + SAFE + "&round_ticks=2", 5),
    zero: runTo("?" + SAFE + "&round_ticks=0", 40), neg: runTo("?" + SAFE + "&round_ticks=-3", 40),
    junk: runTo("?" + SAFE + "&round_ticks=abc", 40), empty: runTo("?" + SAFE + "&round_ticks=", 40),
    high999: runTo("?" + SAFE + "&round_ticks=99999", 999),
    high1000: runTo("?" + SAFE + "&round_ticks=99999", 1000),
    frac: runTo("?" + SAFE + "&round_ticks=7.9", 7),
  };
}

process.stdout.write(JSON.stringify(out));
"""


def _run(kind: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Path(tmp) / "harness.js"
        harness.write_text(HARNESS, "utf-8")
        proc = subprocess.run(["node", str(harness), str(PAGES[kind]), kind], capture_output=True,
                              text=True, timeout=120, cwd=tmp)
    if proc.returncode != 0:
        raise AssertionError(f"node harness failed for {kind}:\n{proc.stderr}")
    return json.loads(proc.stdout)


class _Behaviour:
    kind: str
    out: dict

    @classmethod
    def setUpClass(cls):
        cls.out = _run(cls.kind)

    def test_default_fixture_unchanged(self):
        o = self.out
        init = o["defInit"]
        self.assertIs(init["overlay"], True)          # set hidden by script, initially paused
        self.assertEqual(init["posts"], 0)
        self.assertFalse(init["startDisabled"])
        self.assertIn("Paused", init["status"])
        self.assertEqual(o["defListeners"], 1)         # an ordinary click listener is registered
        loss = o["defLoss"]
        self.assertLess(loss["ticks"], 3000)
        self.assertFalse(loss["metrics"]["alive"])
        self.assertIs(loss["overlay"], True)          # no overlay without the opt-in
        self.assertEqual(set(loss["metrics"]), OLD_KEYS)
        self.assertNotIn("Out of time", loss["status"])
        ign = o["defRestartIgnored"]
        self.assertEqual((ign["posts"], ign["overlay"]), (0, True))
        self.assertFalse(ign["metrics"]["alive"])
        reset = o["defReset"]
        self.assertEqual(set(reset["metrics"]), OLD_KEYS)
        self.assertEqual((reset["metrics"]["alive"], reset["metrics"]["running"], reset["metrics"]["steps"]),
                         (True, False, 0))
        long = o["defLong"]
        self.assertTrue(long["metrics"]["alive"] and long["metrics"]["running"])
        self.assertIs(long["overlay"], True)
        self.assertEqual(set(long["metrics"]), OLD_KEYS)

    def test_initially_paused_without_overlay(self):
        for snap in (self.out["init"], self.out["initWait"]):
            self.assertIs(snap["overlay"], True)
            self.assertEqual(snap["posts"], 0)
            self.assertIn("Paused", snap["status"])
        self.assertEqual(self.out["init"]["head"], self.out["initWait"]["head"])
        m = self.out["started"]["metrics"]
        self.assertEqual(set(m), NEW_KEYS)
        self.assertEqual((m["running"], m["steps"], m["restartCount"], m["totalSteps"], m["keys"]),
                         (True, 0, 0, 0, 0))

    def test_forced_end_after_round_ticks(self):
        t14, t15 = self.out["tick14"], self.out["tick15"]
        self.assertIs(t14["overlay"], True)
        if self.steps_in_15 == 15:
            self.assertNotEqual(t14["head"], t15["head"])   # tick 15 still moved before ending
        m = t15["metrics"]
        self.assertEqual((m["alive"], m["running"]), (False, False))
        self.assertIs(t15["overlay"], False)            # overlay shown
        self.assertTrue(t15["startDisabled"])
        self.assertIn("Out of time", t15["status"])
        self.assertEqual(m["steps"], m["totalSteps"])
        self.assertEqual(m["steps"], self.steps_in_15)
        self.assertEqual((m["keys"], m["lastKey"], m["restartCount"]), (2, "ArrowDown", 0))
        for name in ("frozen", "startIgnored"):
            snap = self.out[name]
            self.assertEqual(snap["metrics"], m, name)
            self.assertEqual(snap["head"], t15["head"], name)
            self.assertIs(snap["overlay"], False, name)

    def test_restart_click_starts_fresh_round(self):
        end = self.out["tick15"]["metrics"]
        r = self.out["restarted"]
        m = r["metrics"]
        self.assertIs(r["overlay"], True)
        self.assertEqual((m["alive"], m["running"], m["steps"], m["score"]), (True, True, 0, 0))
        self.assertEqual(m["restartCount"], 1)
        self.assertEqual((m["keys"], m["lastKey"]), (2, "ArrowDown"))       # cumulative keys kept
        self.assertEqual(m["totalSteps"], end["totalSteps"])
        self.assertEqual(r["head"], self.out["init"]["head"])                # fresh spawn
        self.assertTrue(self.out["restartBlurred"])
        r3 = self.out["round2tick5"]
        self.assertEqual((r3["metrics"]["steps"], r3["metrics"]["restartCount"]), (5, 1))
        self.assertIs(r3["overlay"], True)

    def test_cumulative_steps_and_keys_across_rounds(self):
        end1 = self.out["tick15"]["metrics"]
        end2 = self.out["round2end"]
        m2 = end2["metrics"]
        self.assertIs(end2["overlay"], False)
        self.assertEqual((m2["alive"], m2["restartCount"]), (False, 1))
        self.assertEqual((m2["keys"], m2["lastKey"]), (3, "ArrowLeft"))
        self.assertEqual(m2["totalSteps"], end1["totalSteps"] + m2["steps"])
        r3 = self.out["round3tick5"]["metrics"]
        self.assertEqual((r3["restartCount"], r3["running"], r3["steps"]), (2, True, 5))
        self.assertEqual(r3["totalSteps"], m2["totalSteps"] + 5)
        self.assertEqual(r3["keys"], 3)

    def test_restart_ignored_mid_round_and_reset_is_not_restart(self):
        mid = self.out["midRoundRestart"]["metrics"]
        self.assertEqual((mid["restartCount"], mid["steps"], mid["running"]), (2, 5, True))
        total = mid["totalSteps"]
        reset = self.out["reset"]
        m = reset["metrics"]
        self.assertIs(reset["overlay"], True)
        self.assertEqual((m["alive"], m["running"], m["steps"], m["restartCount"], m["totalSteps"]),
                         (True, False, 0, 2, total))
        self.assertEqual(self.out["resetWait"]["head"], reset["head"])      # paused after Reset
        after = self.out["afterResetEnd"]
        self.assertIs(after["overlay"], False)
        self.assertEqual(after["metrics"]["restartCount"], 2)
        self.assertEqual(after["metrics"]["totalSteps"], total + after["metrics"]["steps"])

    def test_stale_delayed_key_dropped_after_restart(self):
        end = self.out["delayEnd"]
        self.assertIs(end["overlay"], False)
        self.assertFalse(end["metrics"]["alive"])
        r2 = self.out["delayRound2"]
        self.assertEqual(r2["metrics"]["restartCount"], 1)
        self.assertEqual(r2["metrics"]["keys"], 1)
        self.assertEqual(r2["head"], self.out["noKey2"]["head"])             # stale key not applied
        self.assertNotEqual(self.out["delayControl"]["head"], self.out["noKey2"]["head"])  # key would turn
        self.assertEqual(self.out["delayControl"]["head"], self.turned_head)

    def test_natural_end_shows_overlay_when_enabled(self):
        nat = self.out["natural"]
        self.assertLess(nat["ticks"], 1000)
        self.assertIs(nat["overlay"], False)
        self.assertNotIn("Out of time", nat["status"])
        self.assertEqual(nat["metrics"]["restartCount"], 0)
        again = self.out["naturalRestart"]
        self.assertIs(again["overlay"], True)
        self.assertEqual((again["metrics"]["restartCount"], again["metrics"]["running"],
                          again["metrics"]["steps"]), (1, True, 0))

    def test_round_ticks_bounds(self):
        b = self.out["bounds"]
        self.assertTrue(b["low4"]["metrics"]["running"])                     # 2 -> clamped to 5
        self.assertIs(b["low4"]["overlay"], True)
        self.assertFalse(b["low5"]["metrics"]["alive"])
        self.assertIs(b["low5"]["overlay"], False)
        for name in ("zero", "neg", "junk", "empty"):                        # disabled
            self.assertTrue(b[name]["metrics"]["running"], name)
            self.assertIs(b[name]["overlay"], True, name)
            self.assertEqual(set(b[name]["metrics"]), OLD_KEYS, name)
        self.assertTrue(b["high999"]["metrics"]["running"])                  # 99999 -> clamped to 1000
        self.assertFalse(b["high1000"]["metrics"]["alive"])
        self.assertIs(b["high1000"]["overlay"], False)
        self.assertFalse(b["frac"]["metrics"]["alive"])                      # 7.9 -> 7


@unittest.skipUnless(shutil.which("node"), "node not installed")
class LabBehaviour(_Behaviour, unittest.TestCase):
    kind = "lab"
    steps_in_15 = 15            # flow wraps: every tick moves (Up queued first, Down ignored)
    turned_head = [5, 3]        # head (4,2) heading right: tick 1 -> (5,2), Down handled at 300 ms, tick 2 -> (5,3)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class MazeBehaviour(_Behaviour, unittest.TestCase):
    kind = "maze"
    steps_in_15 = 6             # ghosts=0: left from (9,15), Down taken at (6,15), rests at (6,18)
    turned_head = [8, 14]       # Up waits until (8,15), then taken on tick 2


if __name__ == "__main__":
    unittest.main()
