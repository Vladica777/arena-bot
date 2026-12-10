"""Snake v9: wrapped bodies under the helmet, coiled bodies longer than tracked, turns that land one cell early,
per-game recording budgets. Each test fails with its change switched off."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from arena_bot import decision_rec, flow_timing
from arena_bot.controller import Controller
from arena_bot.flow_planner import FlowPlanner
from arena_bot.iqos_flow import IQOSFlowConfig, Sprite, cardinal_from_angle, rebuild_snake
from arena_bot.model import Direction, GameState
from arena_bot.planner import DIRECTIONS, _advance, _grid_of

D = Direction


def survives(state, d, ticks=12):
    """The true snake can live ``ticks`` moves starting with ``d`` (depth-first, no food)."""
    g = _grid_of(state)

    def rec(body, k):
        if k == 0:
            return True
        return any(r is not None and rec(r[0], k - 1)
                   for r in (_advance(g, body, 0, frozenset(), dd, 1) for dd in DIRECTIONS))

    r = _advance(g, tuple(state.snake), 0, frozenset(), d, 1)
    return r is not None and rec(r[0], ticks - 1)


class WrappedBodyTests(unittest.TestCase):
    """The helmet ends while the body still straddles an edge: v8b called that state invalid and sent nothing."""

    def tearDown(self):
        FlowPlanner.WRAP_BODY = True

    def state(self):
        return GameState(21, 14, ((1, 5), (0, 5), (20, 5), (19, 5), (18, 5)), frozenset([(6, 9)]), frozenset(),
                         D.RIGHT, False)

    def test_wrapped_body_gets_a_plan(self):
        p = FlowPlanner().choose(self.state())
        self.assertIsNotNone(p.direction, p.reason)
        self.assertNotEqual(p.direction, D.LEFT)

    def test_switch_off_restores_invalid_state(self):
        FlowPlanner.WRAP_BODY = False
        p = FlowPlanner().choose(self.state())
        self.assertIsNone(p.direction)
        self.assertIn("contiguous", p.reason)

    def test_body_with_a_real_gap_is_still_invalid(self):
        st = GameState(21, 14, ((1, 5), (0, 5), (19, 5), (18, 5)), frozenset(), frozenset(), D.RIGHT, False)
        self.assertIsNone(FlowPlanner().choose(st).direction)


# A coiled body of 17 on a 10x8 board; the tracker saw only the first 12 (the last 5 rings unplaced).
COIL = [(6, 3), (5, 3), (5, 2), (5, 1), (5, 0), (6, 0), (7, 0), (7, 1), (8, 1), (9, 1), (9, 2), (9, 3), (8, 3),
        (7, 3), (7, 4), (8, 4), (9, 4)]
COIL_K = 5


class HiddenTailTests(unittest.TestCase):
    def tearDown(self):
        FlowPlanner.HIDDEN_TAIL = True
        Controller.FLOW_HIDDEN = True

    def states(self):
        true = GameState(10, 8, tuple(COIL), frozenset(), frozenset(), D.RIGHT, False)
        n = len(COIL) - COIL_K
        tracked = GameState(10, 8, tuple(COIL[:n]), frozenset([(4, 1)]), frozenset(COIL[n:]), D.RIGHT, False)
        return true, tracked

    def test_hidden_segments_keep_the_tail_occupied(self):
        true, tracked = self.states()
        fp = FlowPlanner()
        fp.hidden_tail = COIL_K
        p = fp.choose(tracked)
        self.assertTrue(survives(true, p.direction), p)
        fp.hidden_tail = 0
        p0 = fp.choose(tracked)
        self.assertFalse(survives(true, p0.direction), p0)       # v8b: "food ... tail reachable", then trapped

    def test_switch_off_ignores_hidden_segments(self):
        true, tracked = self.states()
        FlowPlanner.HIDDEN_TAIL = False
        fp = FlowPlanner()
        fp.hidden_tail = COIL_K
        self.assertFalse(survives(true, fp.choose(tracked).direction))

    def ctrl(self, rings, snake, food=()):
        st = GameState(10, 8, tuple(snake), frozenset(food), frozenset(), D.RIGHT, False)
        det = SimpleNamespace(rings=[SimpleNamespace(u=float(x), v=float(y)) for x, y in rings])
        return SimpleNamespace(tracker=SimpleNamespace(last_detection=det), state=st)

    def test_hidden_count_takes_rings_connected_to_the_body(self):
        snake = [(3, 3), (2, 3), (1, 3)]
        rings = [(2, 3), (1, 3), (1, 4), (1, 5), (2, 5), (7, 7), (6, 1)]       # (7,7) apart, (6,1) is food
        self.assertEqual(Controller._flow_hidden(self.ctrl(rings, snake, food=[(6, 1)])), 3)

    def test_controller_passes_the_count_to_the_planner(self):
        seen = []

        class P:
            hidden_tail = 0

            def choose(self, st):
                seen.append(self.hidden_tail)
                return SimpleNamespace(direction=D.RIGHT, reason="x")

        c = Controller.__new__(Controller)
        c.flow_planner = P()
        c.FLOW_ITEMS = False
        c.tracker = self.ctrl([(2, 3), (1, 3), (1, 4)], [(3, 3), (2, 3), (1, 3)]).tracker
        c.state = self.ctrl([], [(3, 3), (2, 3), (1, 3)]).state
        c._choose_flow(c.state)
        Controller.FLOW_HIDDEN = False
        c._choose_flow(c.state)
        self.assertEqual(seen, [1, 0])
        self.assertEqual(c.flow_planner.hidden_tail, 0)       # reset after each plan


def _angle(direction):
    for a in range(0, 120):
        d, err = cardinal_from_angle(float(a))
        if d is direction and err < 3:
            return float(a)
    raise AssertionError(direction)


def ring(c, up=False):
    return Sprite("ring", 0.0, 0.0, float(c[0]), float(c[1]), 100, _angle(D.UP) if up else _angle(D.RIGHT),
                  strength=1.0)


class CoilFoodTests(unittest.TestCase):
    """In a coil an upright body ring looked like food: the tracked body then ended early and the planner ran
    through the rest of it."""

    def setUp(self):
        # the head reaches the food at (11,5) this frame; the new food spawns at (15,2); the ring at (11,6), boxed
        # in by the head and the body, points up
        self.last = GameState(21, 14, ((10, 5), (9, 5), (8, 5), (8, 6), (9, 6), (10, 6)), frozenset([(11, 5)]),
                              frozenset(), D.RIGHT, False)
        body = [(11, 5), (10, 5), (9, 5), (8, 5), (8, 6), (9, 6), (10, 6)]
        rings = [ring(c) for c in body[1:]] + [ring((11, 6), up=True), ring((15, 2), up=True)]
        self.det = SimpleNamespace(head=SimpleNamespace(u=11.0, v=5.0), rings=rings, items=())

    def test_upright_ring_in_the_coil_is_not_food(self):
        out = rebuild_snake(self.det, self.last, IQOSFlowConfig())
        self.assertIsNotNone(out)
        snake, food, obstacles, _d, _p = out
        self.assertEqual(food, [(15, 2)])
        self.assertIn((11, 6), obstacles)

    def test_switch_off_takes_it_for_food(self):
        from dataclasses import replace
        out = rebuild_snake(self.det, self.last, replace(IQOSFlowConfig(), coil_food=False))
        self.assertEqual(out[1], [(11, 6)])

    def test_new_food_in_the_open_still_counts(self):
        self.det.rings = [r for r in self.det.rings if (r.u, r.v) not in ((11.0, 6.0), (15.0, 2.0))]
        self.det.rings.append(ring((3, 10), up=True))
        last = GameState(21, 14, self.last.snake, frozenset([(11, 5)]), frozenset(), D.RIGHT, False)
        out = rebuild_snake(self.det, last, IQOSFlowConfig())
        self.assertEqual(out[1], [(3, 10)])


class EarlyLandingTests(unittest.TestCase):
    """Level 2 sim: every traced barrier death was a turn landing one cell before the planned cell."""

    def setUp(self):
        Controller.FLOW_EARLY_MARGIN = True

    def tearDown(self):
        Controller.FLOW_EARLY_MARGIN = False

    def test_turn_one_cell_early_into_a_bar_is_flagged(self):
        # heading left along row 6, turn up planned at (7,6); a bar at (8,3..5) sits above the cell before it
        st = GameState(21, 14, ((7, 6), (8, 6), (9, 6)), frozenset(), frozenset({(8, 3), (8, 4), (8, 5)}),
                       D.LEFT, False)
        self.assertTrue(Controller._flow_early_fatal(st, D.LEFT, D.UP))
        self.assertFalse(Controller._flow_early_fatal(st, D.LEFT, D.DOWN))

    def test_bar_two_cells_from_the_early_cell_is_flagged(self):
        st = GameState(21, 14, ((15, 5), (14, 5), (13, 5)), frozenset(), frozenset({(14, 7), (14, 8)}),
                       D.RIGHT, False)
        self.assertTrue(Controller._flow_early_fatal(st, D.RIGHT, D.DOWN))

    def test_timing_aims_later_when_early_is_fatal(self):
        t = flow_timing.FlowTiming(seed_tick_ms=180.0)        # frame interval 60 ms until measured
        t.last_slack_ms = 130.0
        self.assertFalse(t.should_wait(0.0))
        self.assertTrue(t.should_wait(0.0, early_fatal=True))
        self.assertFalse(t.should_wait(0.0, wall_ahead=True, early_fatal=True))     # a wall ahead wins

    def test_controller_flags_only_with_the_switch(self):
        c = Controller.__new__(Controller)
        st = GameState(21, 14, ((7, 12), (8, 12), (9, 12)), frozenset(), frozenset({(8, 11)}), D.LEFT, False)
        self.assertTrue(c.FLOW_EARLY_MARGIN and c._flow_early_fatal(st, D.LEFT, D.UP))
        Controller.FLOW_EARLY_MARGIN = False
        self.assertFalse(c.FLOW_EARLY_MARGIN and c._flow_early_fatal(st, D.LEFT, D.UP))


def make_game(root, name, game, mb):
    d = os.path.join(root, name)
    os.makedirs(d)
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump({"game": game}, fh)
    with open(os.path.join(d, "frames.jsonl"), "wb") as fh:
        fh.truncate(int(mb * 1024 * 1024))


class RetentionTests(unittest.TestCase):
    """A night of Snake must not delete Maze recordings."""

    def setUp(self):
        self.saved = (decision_rec.PER_GAME_PRUNE, dict(decision_rec.MAX_MB_BY_GAME), decision_rec.MAX_ROOT_MB,
                      decision_rec.OTHER_MB)
        decision_rec.MAX_MB_BY_GAME.update(flow=3, maze=3)
        decision_rec.MAX_ROOT_MB = 6
        decision_rec.OTHER_MB = 1
        self.root = tempfile.mkdtemp()
        make_game(self.root, "20261201T000000Z", "maze", 0.9)
        make_game(self.root, "20261201T010000Z", "maze", 0.9)
        for i in range(6):
            make_game(self.root, f"20261210T0{i}0000Z", "flow", 0.9)

    def tearDown(self):
        decision_rec.PER_GAME_PRUNE, by, decision_rec.MAX_ROOT_MB, decision_rec.OTHER_MB = self.saved
        decision_rec.MAX_MB_BY_GAME.clear()
        decision_rec.MAX_MB_BY_GAME.update(by)
        import shutil
        shutil.rmtree(self.root, ignore_errors=True)

    def left(self):
        return sorted(os.listdir(self.root))

    def test_snake_budget_prunes_only_snake(self):
        gone = decision_rec.prune_root(self.root)
        self.assertEqual(gone, ["20261210T000000Z", "20261210T010000Z", "20261210T020000Z"])
        self.assertIn("20261201T000000Z", self.left())
        self.assertIn("20261201T010000Z", self.left())

    def test_switch_off_single_cap_deletes_maze_first(self):
        decision_rec.PER_GAME_PRUNE = False
        rec = decision_rec.Recorder.__new__(decision_rec.Recorder)
        rec.root = self.root
        rec._prune()
        self.assertNotIn("20261201T000000Z", self.left())

    def test_current_game_is_never_deleted(self):
        cur = os.path.join(self.root, "20261210T000000Z")
        gone = decision_rec.prune_root(self.root, current=cur)
        self.assertNotIn("20261210T000000Z", gone)
        self.assertTrue(os.path.isdir(cur))

    def test_writer_thread_prunes_every_n_games(self):
        w = decision_rec._Writer(SimpleNamespace(errors=0))
        old = decision_rec.PRUNE_EVERY_GAMES
        decision_rec.PRUNE_EVERY_GAMES = 2
        try:
            w._handle_item(("dir", os.path.join(self.root, "20261210T100000Z")))
            self.assertEqual(len(self.left()), 9)
            w._handle_item(("dir", os.path.join(self.root, "20261210T110000Z")))
            self.assertEqual(len([g for g in self.left() if g.startswith("20261210")]), 5)    # 3 Snake + 2 new
            self.assertNotIn("20261210T020000Z", self.left())
        finally:
            decision_rec.PRUNE_EVERY_GAMES = old



class RetentionLogDirTests(unittest.TestCase):
    """The per-game budgets apply in each OS's log directory (``<log dir>/rec``)."""

    def setUp(self):
        self.saved = (decision_rec.PER_GAME_PRUNE, dict(decision_rec.MAX_MB_BY_GAME), decision_rec.OTHER_MB)
        decision_rec.PER_GAME_PRUNE = True
        decision_rec.MAX_MB_BY_GAME.update(flow=2, maze=2)
        self.home = tempfile.mkdtemp()

    def tearDown(self):
        decision_rec.PER_GAME_PRUNE, by, decision_rec.OTHER_MB = self.saved
        decision_rec.MAX_MB_BY_GAME.clear()
        decision_rec.MAX_MB_BY_GAME.update(by)
        import shutil
        shutil.rmtree(self.home, ignore_errors=True)

    def test_each_os_log_dir(self):
        from unittest import mock
        from arena_bot.platform import paths
        env = {"LOCALAPPDATA": os.path.join(self.home, "Local"), "XDG_STATE_HOME": os.path.join(self.home, "state")}
        with mock.patch.object(paths, "_home", lambda: Path(self.home)), mock.patch.dict(os.environ, env):
            for plat in ("darwin", "win32", "linux"):
                with self.subTest(plat=plat):
                    root = os.path.join(str(paths.log_dir(plat)), "rec")
                    self.assertTrue(root.startswith(self.home))
                    os.makedirs(root)
                    make_game(root, "20261201T000000Z", "maze", 0.9)
                    for i in range(4):
                        make_game(root, f"20261210T0{i}0000Z", "flow", 0.9)
                    gone = decision_rec.prune_root(root, current=os.path.join(root, "20261210T030000Z"))
                    self.assertEqual(gone, ["20261210T000000Z"])
                    self.assertIn("20261201T000000Z", os.listdir(root))

    def test_app_records_into_the_log_dir(self):
        from unittest import mock
        from arena_bot.platform import paths
        main = SimpleNamespace(ARENA_BOT_APP=True, __spec__=None)
        with mock.patch.dict(sys.modules, {"__main__": main}), \
                mock.patch.dict(os.environ, {"ARENA_REC": "1"}), \
                mock.patch.object(paths, "log_dir", lambda platform=None: Path(self.home) / "logs"):
            os.environ.pop("ARENA_REC_DIR", None)
            self.assertEqual(decision_rec._enabled_dir(), os.path.join(self.home, "logs", "rec"))


if __name__ == "__main__":
    unittest.main()
