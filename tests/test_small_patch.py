"""SMALL PATCH: a few known walls reading as open next to a visible player no longer veto the whole frame (the bot
kept no key for 1-5 s live); a large obscured region still does."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from arena_bot.iqos_maze import IQOSMazeConfig, IQOSMazeTracker


def _boards(hole):
    rows, cols = 9, 11
    prev = np.zeros((rows, cols), bool)
    prev[0, :] = prev[-1, :] = prev[:, 0] = prev[:, -1] = True
    prev[2:7, 2:9] = True                      # a solid wall block in the middle (known)
    walls = prev.copy()
    for r, c in hole:
        walls[r, c] = False                    # known walls now read as open
    return prev, walls


def _run(tracker, hole, player=(1.0, 1.0)):
    prev, walls = _boards(hole)
    known = np.ones_like(prev)
    pix = (None,) * 7 + (None,)
    ev = {"visible": False, "content": 0, "diff": 56.0, "structure": 0.44}
    with mock.patch.object(IQOSMazeTracker, "_square_cells", staticmethod(lambda *a: walls.copy())), \
            mock.patch.object(IQOSMazeTracker, "_region_evidence", lambda self, *a, **k: ev):
        players = [SimpleNamespace(center=player)]
        return tracker._obscured(walls, prev, known, np.zeros_like(prev), set(), players, 1.0, pix)


class SmallPatch(unittest.TestCase):
    def setUp(self):
        self.t = IQOSMazeTracker(IQOSMazeConfig(cols=11, rows=9, wrap=False))

    def test_small_patch_is_played_around(self):
        why = _run(self.t, [(3, 4), (3, 5), (4, 4), (4, 5)])
        self.assertEqual(why, "")
        self.assertIsNotNone(self.t._patch)
        self.assertEqual(int(self.t._patch.sum()), 4)

    def test_player_inside_the_patch_keeps_the_veto(self):
        why = _run(self.t, [(3, 4), (3, 5), (4, 4), (4, 5)], player=(4.0, 3.0))
        self.assertIn("partly hidden", why)
        self.assertIsNone(self.t._patch)

    def test_large_region_keeps_the_veto(self):
        hole = [(r, c) for r in range(2, 7) for c in range(2, 9)]      # 35 cells
        why = _run(self.t, hole)
        self.assertIn("partly hidden", why)
        self.assertIsNone(self.t._patch)

    def test_kill_switch(self):
        self.t.SMALL_PATCH = False
        why = _run(self.t, [(3, 4), (3, 5), (4, 4), (4, 5)])
        self.assertIn("partly hidden", why)


if __name__ == "__main__":
    unittest.main()
