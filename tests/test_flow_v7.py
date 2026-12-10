"""Snake v7 changes (each test fails with its change switched off)."""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ARENA_FLOW_TIMING_STORE", "0")

from arena_bot import iqos_flow  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.flow_timing import FlowTiming  # noqa: E402
from arena_bot.iqos_flow import FlowDetection, IQOSFlowConfig, IQOSFlowTracker, Sprite  # noqa: E402
from arena_bot.model import Direction, GameState  # noqa: E402
from arena_bot.planner import advance  # noqa: E402


def gs(snake, food=(), direction=Direction.RIGHT, obstacles=(), w=21, h=14):
    return GameState(w, h, tuple(snake), frozenset(food), frozenset(obstacles), direction, False)


class WrapContinuityTests(unittest.TestCase):
    """Live v5 201730 / 201819: the head crossed an edge under the helmet and the tracker kept a 1-cell snake."""

    def observe(self, wrap):
        tr = IQOSFlowTracker(IQOSFlowConfig(continuity_wrap=wrap))
        tr._last = gs([(8, 0), (8, 1), (8, 2), (8, 3), (8, 4)], food=[(15, 2)], direction=Direction.UP)
        tr._frame = tr._last_frame = 10
        tr._last_ts = 1.0
        head = Sprite("head", 0, 0, 8.0, 13.0, 1)
        rings = tuple(Sprite("ring", 0, 0, 8.0, float(y), 1, angle=30.0, strength=0.1) for y in (0, 1, 2, 3))
        det = FlowDetection((0, 0, 1, 1), (1.0, 1.0), head, rings, (), snake=((8, 13),), direction=Direction.UP,
                            obstacles=((8, 0), (8, 1), (8, 2), (8, 3)))
        old = iqos_flow.recognize
        iqos_flow.recognize = lambda *_a, **_k: det
        try:
            return tr.observe(np.zeros((4, 4, 3), np.uint8), timestamp=1.07)
        finally:
            iqos_flow.recognize = old

    def test_body_kept_across_the_edge(self):
        obs = self.observe(True)
        self.assertEqual(obs.reason, "ok:continuity")
        self.assertEqual(obs.state.snake, ((8, 13), (8, 0), (8, 1), (8, 2), (8, 3)))
        self.assertEqual(obs.state.direction, Direction.UP)
        self.assertIsNone(self.observe(False).state)          # v6: rejected, then a 1-cell snake


class ItemGrowthForecastTests(unittest.TestCase):
    """An item eaten inside the forecast grows the snake: the tail stays (live v5 202835)."""

    @staticmethod
    def step(st):
        body, _p, _ate = advance(st, st.direction)
        return GameState(st.width, st.height, body, frozenset(st.food) - {body[0]}, st.obstacles, st.direction,
                         False)

    def run_forecast(self, on):
        c = Controller(None, kind="flow", tracker=SimpleNamespace(), input_delay_ms=0)
        c.FLOW_ITEM_GROWTH = on
        st = gs([(5, 5), (4, 5), (3, 5)], food=[(15, 9)])
        return c._flow_forecast(self.step, st, {(6, 5): "extra10"})

    def test_tail_stays_after_an_item(self):
        fc = self.run_forecast(True)
        self.assertEqual(fc.snake, ((6, 5), (5, 5), (4, 5), (3, 5)))
        self.assertEqual(fc.food, frozenset([(15, 9)]))
        self.assertEqual(self.run_forecast(False).snake, ((6, 5), (5, 5), (4, 5)))


class OpenAimTests(unittest.TestCase):
    """Open turns aim at 0.62 of a tick of send slack (live v5: late 15-18 % at the old 0.5 aim, ~10 % here)."""

    def wait(self, on):
        tm = FlowTiming(use_store=False, seed_tick_ms=200, seed_latency_ms=100)
        tm.AIM_V4 = False
        tm.OPEN_AIM = on
        tm._tick, tm._arrival = 200.0, 10.0
        tm._obs_times.extend([9.88, 9.94, 10.0])  # 60 ms frames
        tm.prepare(10.16)                         # slack 140 ms of 200
        return tm.should_wait(10.16)

    def test_sends_with_more_slack(self):
        self.assertFalse(self.wait(True))       # 140 ms slack is inside the new aim: send now
        self.assertTrue(self.wait(False))       # v6 waits a frame and sends with ~80 ms


if __name__ == "__main__":
    unittest.main()
