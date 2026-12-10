"""Snake v6 changes (each test fails with its change switched off or absent)."""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ARENA_FLOW_TIMING_STORE", "0")

from arena_bot import iqos_flow, planner  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.flow_planner import FlowPlanner  # noqa: E402
from arena_bot.iqos_flow import FlowDetection, FlowError, IQOSFlowConfig, IQOSFlowTracker, Sprite  # noqa: E402
from arena_bot.model import Direction, GameState  # noqa: E402


def gs(snake, food=(), direction=Direction.RIGHT, obstacles=(), w=21, h=14):
    return GameState(w, h, tuple(snake), frozenset(food), frozenset(obstacles), direction, False)


class TailSolidTests(unittest.TestCase):
    """Live v5 rounds 200749 and 200811 died turning into the tail cell; the planner must not go there."""

    DEATHS = [
        ([(15, 10), (14, 10), (14, 11), (15, 11), (16, 11), (16, 10)], Direction.RIGHT, (18, 11), Direction.RIGHT),
        ([(19, 9), (19, 10), (20, 10), (20, 9), (20, 8), (19, 8)], Direction.UP, (8, 4), Direction.UP),
    ]

    def test_never_into_the_tail_cell(self):
        for snake, heading, food, fatal in self.DEATHS:
            plan = FlowPlanner().choose(gs(snake, food=[food], direction=heading))
            self.assertIsNotNone(plan.direction)
            self.assertNotEqual(plan.direction, fatal, snake)

    def test_v5_rule_goes_into_the_tail(self):
        fp = FlowPlanner()
        fp.TAIL_SOLID = False
        snake, heading, food, fatal = self.DEATHS[0]
        self.assertEqual(fp.choose(gs(snake, food=[food], direction=heading)).direction, fatal)

    def test_generic_rule_untouched(self):
        FlowPlanner().choose(gs(self.DEATHS[0][0], food=[(18, 11)]))
        self.assertFalse(planner.TAIL_SOLID)          # restored after planning (Maze / generic snake)
        res = planner.advance(gs([(5, 5), (5, 6), (6, 6), (6, 5)], direction=Direction.RIGHT), Direction.RIGHT)
        self.assertIsNotNone(res)                     # the generic snake may still follow its tail


def det_for(head, rings):
    h = Sprite("head", 0, 0, float(head[0]), float(head[1]), 1)
    rs = tuple(Sprite("ring", 0, 0, float(c[0]), float(c[1]), 1, angle=30.0, strength=0.1) for c in rings)
    return FlowDetection((0, 0, 1, 1), (1.0, 1.0), h, rs, ())


class ContinuityUnionTests(unittest.TestCase):
    """A rebuilt body keeps the cells the previous body left occupied for that frame."""

    def observe(self, union):
        tr = IQOSFlowTracker(IQOSFlowConfig(continuity_union=union))
        tr._last = gs([(10, 6), (9, 6), (8, 6), (7, 6)], food=[(15, 2)])
        tr._frame = tr._last_frame = 10
        tr._last_ts = 1.0
        det = det_for((11, 6), [(10, 6), (9, 6), (8, 6)])

        def boom(*_a, **_k):
            raise FlowError("snake_snap", det)
        old = iqos_flow.recognize
        iqos_flow.recognize = boom
        try:
            return tr.observe(np.zeros((4, 4, 3), np.uint8), timestamp=1.07)
        finally:
            iqos_flow.recognize = old

    def test_old_tail_stays_occupied(self):
        obs = self.observe(True)
        self.assertEqual(obs.reason, "ok:continuity")
        self.assertIn((7, 6), obs.state.obstacles)
        self.assertNotIn((7, 6), self.observe(False).state.obstacles)


class BlindUnionTests(unittest.TestCase):
    """Blind plans keep the cells of the last seen body occupied (the snake may have grown in the gap)."""

    def run_blind(self, union):
        from arena_bot.vision import Observation
        c = Controller(None, kind="flow", tracker=SimpleNamespace(observe=None, last_detection=None),
                       input_delay_ms=0, transient_grace_ms=90)
        c.timing.store = None
        c.FLOW_ITEMS = False
        c.FLOW_BLIND_UNION = union
        t = 1.0
        for x in range(5, 12):
            c.tracker.last_detection = SimpleNamespace(progress=0.0, items=())
            c._process_observation(Observation(gs([(x, 6), (x - 1, 6), (x - 2, 6), (x - 3, 6)], food=[(2, 2)]),
                                               "ok"), t)
            t += 0.19
        c._process_observation(Observation(None, "unexplained_sprite:0.40", None), t + 0.05)
        return c.flow_forecast

    def test_dropped_tail_cells_stay_occupied(self):
        fc = self.run_blind(True)
        self.assertIsNotNone(fc)
        dropped = {(8, 6), (9, 6), (10, 6), (11, 6)} - set(fc.snake)
        self.assertTrue(dropped)
        self.assertTrue(dropped <= set(fc.obstacles))
        fc = self.run_blind(False)
        self.assertFalse(({(8, 6), (9, 6), (10, 6), (11, 6)} - set(fc.snake)) & set(fc.obstacles))


if __name__ == "__main__":
    unittest.main()
