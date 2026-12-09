"""Contract tests for the opt-in two-stage restart (``?round_ticks=N&restart_intro=1``).

Covers arena_bot/browser_lab.html and arena_bot/browser_maze.html. With the flag on, the first
round still starts from the ordinary Start control; after a finished round, "Începe din nou"
counts a restart and shows an opaque intro screen ("Explorează local Maze/Flow") over a paused
fresh round, which only runs after a genuine click on its "Începe acum" button (``#beginround``).
Without the flag (or without ``round_ticks``) nothing changes.

Static checks always run; behaviour checks execute each page's own script under Node with a stub
DOM, a recording canvas and fake timers, and are skipped when ``node`` is missing. Buttons are
driven by invoking the page's own registered click listeners, keys by its keydown listeners; no
real browser, OS input or network is involved.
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

INTRO_BUTTON = "Începe acum"
OLD_KEYS = {"variant", "steps", "score", "alive", "running", "lastKey", "keys"}
ROUND_KEYS = OLD_KEYS | {"restartCount", "totalSteps"}
INTRO_KEYS = ROUND_KEYS | {"beginCount"}


class StaticContract(unittest.TestCase):
    def test_intro_markup_inside_frame_after_round_over(self):
        for name, html in HTML.items():
            with self.subTest(page=name):
                body = re.search(r'<div class="frame">(.*?)\n  </div>', html, re.S).group(1)
                self.assertLess(body.index('id="round-over"'), body.index('id="intro"'))
                # Reuses the opaque, canvas-sized round-over styling: no new CSS rules.
                self.assertRegex(body, r'<div id="intro" class="round-over" role="dialog" '
                                       r'aria-labelledby="intro-title" hidden>')
                self.assertIn('<h2 id="intro-title">Explorează local Maze</h2>', body)
                self.assertIn(f'<button type="button" id="beginround" class="pill">{INTRO_BUTTON}</button>',
                              body)
                for eid in ("intro", "intro-title", "beginround", "round-over", "restart"):
                    self.assertEqual(html.count(f'id="{eid}"'), 1, eid)

    def test_opt_in_gated_and_passive(self):
        for name, html in HTML.items():
            with self.subTest(page=name):
                self.assertIn('const RESTART_INTRO = ROUND_TICKS > 0 && params.get("restart_intro") === "1";',
                              html)
                self.assertIn("if (RESTART_INTRO) m.beginCount = beginCount;", html)
                self.assertIn("click(btn.begin, begin);", html)
                self.assertNotRegex(html, r"(?i)iqos|pac-?man|\.focus\(|new Event\b|MouseEvent")
                self.assertNotRegex(html, r"dispatchEvent|KeyboardEvent|\.click\(\)|requestAnimationFrame")
                self.assertEqual(re.findall(r'fetch\("([^"]+)"', html), ["/metrics"])


HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const PAL = JSON.parse(html.match(/const PALETTE = (\{.*?\});/)[1]);
const NAME = {};
for (const k in PAL) NAME["rgb(" + PAL[k].join(",") + ")"] = k;

function page(search) {
  let now = 0, nextId = 1, frame = [], path = [];
  const timers = new Map(), posts = [], keyListeners = [];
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
  // Seed static text from the markup, so headings the script never rewrites read as authored.
  const text = id => { const m = html.match(new RegExp('id="' + id + '"[^>]*>([^<]*)<')); return m ? m[1] : ""; };
  const el = id => els[id] || (els[id] = {
    id, disabled: false, textContent: text(id), hidden: "unset", listeners: [],
    addEventListener(t, f) { if (t === "click") this.listeners.push(f); },
    setAttribute() {}, blur() {}, getContext() { return ctx; },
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
    head() {
      const h = frame.filter(o => o.kind === "head");
      return h.length ? [Math.floor(h[0].cx / 24), Math.floor(h[0].cy / 24)] : null;
    },
    snap() {
      return {roundOver: el("round-over").hidden, intro: el("intro").hidden,
              title: el("intro-title").textContent, metrics: posts.length ? posts[posts.length - 1] : null,
              head: api.head(), status: el("status").textContent, startDisabled: el("start").disabled,
              posts: posts.length, timers: timers.size};
    },
  };
  return api;
}

const kind = process.argv[3];
const SAFE = kind === "lab" ? "mode=flow" : "ghosts=0";   // the player never collides
const out = {};

// 1. Flag without round_ticks, or round_ticks without (a valid) flag: unchanged behaviour.
{
  const p = page("?" + SAFE + "&restart_intro=1");
  p.click("start"); p.ticks(40);
  out.noRounds = p.snap();
  p.click("beginround");
  out.noRoundsBegin = p.snap();
  out.offRestart = {};
  for (const flag of ["", "&restart_intro=0", "&restart_intro=true", "&restart_intro="]) {
    const q = page("?" + SAFE + "&round_ticks=15" + flag);
    q.click("start"); q.ticks(15);
    q.click("restart");
    out.offRestart[flag || "none"] = q.snap();
  }
}

// 2. Flag on: first round via Start; then three gameover -> restart -> intro -> begin cycles.
{
  const p = page("?" + SAFE + "&round_ticks=15&restart_intro=1");
  out.init = p.snap();
  p.click("beginround");                    // no intro yet: ignored
  out.initBegin = p.snap();
  p.click("start");
  out.started = p.snap();
  p.ticks(15);
  out.rounds = [];
  for (let r = 1; r <= 3; r++) {
    const c = {end: p.snap()};
    p.click("restart");
    c.intro = p.snap();
    p.advance(5000);                         // waits: no autoplay behind the intro
    c.introWait = p.snap();
    p.click("start");                        // Start cannot bypass the intro
    p.click("restart");                      // not a finished round: ignored
    p.ticks(3);
    c.introIgnored = p.snap();
    p.click("beginround");
    c.begun = p.snap();
    p.click("beginround");                   // already running: ignored
    c.beginTwice = p.snap();
    p.ticks(5);
    c.tick5 = p.snap();
    p.ticks(10);
    out.rounds.push(c);
  }
  out.finalEnd = p.snap();
}

// 3. A delayed key pending at gameover is dropped even across the intro stage.
{
  const p = page("?" + SAFE + "&round_ticks=15&restart_intro=1&input_delay_ms=300");
  p.click("start"); p.ticks(14);
  p.key(kind === "lab" ? "ArrowDown" : "ArrowUp");
  p.ticks(1);
  p.click("restart"); p.click("beginround");
  p.ticks(2);
  out.delayRound2 = p.snap();
  const q = page("?" + SAFE + "&round_ticks=15&restart_intro=1");
  q.click("start"); q.ticks(2);
  out.noKey2 = q.snap();
}

// 4. Natural loss with the flag also routes through the intro; heading follows the lab variant.
{
  const p = page("?round_ticks=1000&restart_intro=1");
  p.click("start");
  let t = 0;
  while (t < 1000 && p.snap().metrics.running) { p.ticks(1); t++; }
  out.natural = Object.assign(p.snap(), {ticks: t});
  p.click("restart");
  out.naturalIntro = p.snap();
  p.click("beginround");
  out.naturalBegun = p.snap();
}

process.stdout.write(JSON.stringify(out));
"""


def _run(kind: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        harness = Path(tmp) / "harness.js"
        harness.write_text(HARNESS, "utf-8")
        proc = subprocess.run(["node", str(harness), str(PAGES[kind]), kind], capture_output=True,
                              text=True, encoding="utf-8", timeout=120, cwd=tmp)
    if proc.returncode != 0:
        raise AssertionError(f"node harness failed for {kind}:\n{proc.stderr}")
    return json.loads(proc.stdout)


class _Behaviour:
    kind: str
    title: str          # intro heading for the round-cycle layout (lab uses Flow there)
    natural_title = "Explorează local Maze"
    out: dict

    @classmethod
    def setUpClass(cls):
        cls.out = _run(cls.kind)

    def test_flag_requires_round_ticks_and_exact_value(self):
        nr = self.out["noRounds"]
        self.assertEqual(set(nr["metrics"]), OLD_KEYS)
        self.assertTrue(nr["metrics"]["running"])
        self.assertIs(nr["intro"], True)
        self.assertEqual(self.out["noRoundsBegin"]["posts"], nr["posts"])
        for flag, snap in self.out["offRestart"].items():
            with self.subTest(flag=flag):
                m = snap["metrics"]
                self.assertEqual(set(m), ROUND_KEYS)
                self.assertEqual((m["restartCount"], m["running"], m["alive"]), (1, True, True))
                self.assertIs(snap["intro"], True)
                self.assertIs(snap["roundOver"], True)

    def test_first_round_starts_via_start_button(self):
        init = self.out["init"]
        self.assertIs(init["intro"], True)
        self.assertIs(init["roundOver"], True)
        self.assertEqual(init["posts"], 0)
        self.assertFalse(init["startDisabled"])
        self.assertEqual(self.out["initBegin"]["posts"], 0)
        m = self.out["started"]["metrics"]
        self.assertEqual(set(m), INTRO_KEYS)
        self.assertEqual((m["running"], m["restartCount"], m["beginCount"]), (True, 0, 0))

    def test_three_round_two_stage_cycle(self):
        rounds = self.out["rounds"]
        self.assertEqual(len(rounds), 3)
        total = 0
        for r, c in enumerate(rounds, start=1):
            with self.subTest(round=r):
                end = c["end"]["metrics"]
                self.assertEqual((end["alive"], end["running"]), (False, False))
                self.assertIs(c["end"]["roundOver"], False)
                self.assertIs(c["end"]["intro"], True)
                self.assertEqual((end["restartCount"], end["beginCount"]), (r - 1, r - 1))
                total += end["steps"]
                self.assertEqual(end["totalSteps"], total)

                intro = c["intro"]
                m = intro["metrics"]
                self.assertIs(intro["roundOver"], True)
                self.assertIs(intro["intro"], False)
                self.assertEqual(intro["title"], self.title)
                self.assertTrue(intro["startDisabled"])
                self.assertEqual((m["alive"], m["running"], m["steps"]), (True, False, 0))
                self.assertEqual((m["restartCount"], m["beginCount"]), (r, r - 1))
                self.assertEqual(intro["head"], self.out["init"]["head"])      # fresh spawn
                self.assertEqual(intro["timers"], 0)                            # nothing scheduled

                for name in ("introWait", "introIgnored"):
                    snap = c[name]
                    self.assertEqual(snap["metrics"], m, name)
                    self.assertEqual(snap["posts"], intro["posts"], name)
                    self.assertEqual(snap["head"], intro["head"], name)
                    self.assertIs(snap["intro"], False, name)

                begun = c["begun"]
                bm = begun["metrics"]
                self.assertIs(begun["intro"], True)
                self.assertIs(begun["roundOver"], True)
                self.assertEqual((bm["running"], bm["steps"]), (True, 0))
                self.assertEqual((bm["restartCount"], bm["beginCount"]), (r, r))
                self.assertEqual(c["beginTwice"]["posts"], begun["posts"])
                tm = c["tick5"]["metrics"]
                self.assertEqual((tm["steps"], tm["running"], tm["beginCount"]), (5, True, r))
        fin = self.out["finalEnd"]["metrics"]
        self.assertEqual((fin["alive"], fin["restartCount"], fin["beginCount"]), (False, 3, 3))
        self.assertIs(self.out["finalEnd"]["roundOver"], False)

    def test_stale_delayed_key_dropped_across_intro(self):
        r2 = self.out["delayRound2"]
        self.assertEqual((r2["metrics"]["restartCount"], r2["metrics"]["beginCount"]), (1, 1))
        self.assertEqual(r2["head"], self.out["noKey2"]["head"])

    def test_natural_loss_routes_through_intro(self):
        nat = self.out["natural"]
        self.assertLess(nat["ticks"], 1000)
        self.assertIs(nat["roundOver"], False)
        intro = self.out["naturalIntro"]
        self.assertIs(intro["intro"], False)
        self.assertEqual(intro["title"], self.natural_title)
        self.assertEqual((intro["metrics"]["running"], intro["metrics"]["restartCount"]), (False, 1))
        begun = self.out["naturalBegun"]["metrics"]
        self.assertEqual((begun["running"], begun["beginCount"]), (True, 1))


@unittest.skipUnless(shutil.which("node"), "node not installed")
class LabBehaviour(_Behaviour, unittest.TestCase):
    kind = "lab"
    title = "Explorează local Flow"


@unittest.skipUnless(shutil.which("node"), "node not installed")
class MazeBehaviour(_Behaviour, unittest.TestCase):
    kind = "maze"
    title = "Explorează local Maze"


if __name__ == "__main__":
    unittest.main()
