"""ROBUST WINDOW: send -> visible-turn samples spread wider than one tick (live Windows: p10/p50/p90 285/412/528 ms
on a 173 ms tick) must still give a latency window, so pipelining is not switched off for good."""
from __future__ import annotations

import random
import unittest

from arena_bot.maze_timing import MazeInputTiming


def _timing(samples, tick=173.0, robust=True):
    t = MazeInputTiming()
    t.ROBUST_WINDOW = robust
    t._tick_samples.append((tick, 1))
    for s in samples:
        t._delay_samples.append(s)
        t._sample_lo.append(None)
    return t


class RobustWindow(unittest.TestCase):
    def _live_like(self, n=12, L=330.0, tick=173.0, jitter=45.0, seed=3):
        rnd = random.Random(seed)
        return [L + rnd.uniform(0, tick) + rnd.gauss(0, jitter) for _ in range(n)]

    def test_jittery_samples_keep_a_window(self):
        samples = self._live_like()
        self.assertIsNone(_timing(samples, robust=False).latency_window_ms)      # strict window collapses
        win = _timing(samples).latency_window_ms
        self.assertIsNotNone(win)
        lo, hi = win
        self.assertLess(lo, hi)
        self.assertLess(abs(0.5 * (lo + hi) - 330.0), 90.0)                     # near the true latency

    def test_trimmed_window_is_flagged(self):
        t = _timing(self._live_like())
        self.assertIsNotNone(t.latency_window_ms)
        self.assertTrue(t._robust_used)                 # pipelining then keeps a margin and the corner guard
        t2 = _timing([300.0, 320.0, 340.0, 360.0, 380.0, 400.0])
        self.assertIsNotNone(t2.latency_window_ms)
        self.assertFalse(t2._robust_used)

    def test_consistent_samples_unchanged(self):
        samples = [300.0, 320.0, 340.0, 360.0, 380.0, 400.0]                       # spread < one tick
        self.assertEqual(_timing(samples).latency_window_ms, _timing(samples, robust=False).latency_window_ms)

    def test_too_few_samples_stay_strict(self):
        samples = self._live_like(n=4)
        self.assertEqual(_timing(samples).latency_window_ms, _timing(samples, robust=False).latency_window_ms)


if __name__ == "__main__":
    unittest.main()
