"""L4/L5 SAFETY: on the 23x17 / 25x17 boards the v14 planner runs with the latency margin, refuge territory, pocket
penalty and higher death-cost floor ON; the shared config is never modified and L1-L3 are unchanged."""
from __future__ import annotations

import unittest

from arena_bot.maze import MazeState
from arena_bot.model import Direction
from arena_bot.v14_planner import V14Config, V14MazePlanner


def _state(W, H, enemies=()):
    walls = frozenset({(x, y) for x in range(W) for y in range(H) if x in (0, W - 1) or y in (0, H - 1)}
                      | {(x, y) for x in range(2, W - 2, 2) for y in range(2, H - 2, 2)})
    pel = frozenset((x, y) for x in range(1, W - 1) for y in range(1, H - 1) if (x, y) not in walls) - {(11, 9)}
    return MazeState(W, H, (11, 9), pellets=pel, walls=walls, enemies=frozenset(enemies),
                     direction=Direction.RIGHT, timestamp=100.0)


class L45Safety(unittest.TestCase):
    def test_overrides_on_level_4_and_5_only(self):
        pl = V14MazePlanner()
        self.assertIsNone(pl._l45_cfg(_state(21, 15)))
        self.assertIsNone(pl._l45_cfg(_state(23, 15)))
        for wh in ((23, 17), (25, 17)):
            hot = pl._l45_cfg(_state(*wh))
            self.assertIsNotNone(hot)
            self.assertEqual(hot.margin_l45, pl.v14.l45_margin)
            self.assertEqual(hot.terr_w, pl.v14.l45_terr_w)
            self.assertEqual(hot.pocket_w, pl.v14.l45_pocket_w)
            self.assertEqual(hot.death_floor, pl.v14.l45_death_floor)
            self.assertEqual(hot.h_strict, pl.v14.l45_h_strict)
            self.assertEqual(hot.h_hard, pl.v14.l45_h_hard)
        # the shared config keeps its own values
        self.assertEqual(pl.v14.terr_w, V14Config.terr_w)
        self.assertEqual(pl.v14.margin_l45, V14Config.margin_l45)

    def test_kill_switch(self):
        cfg = V14Config()
        cfg.l45_safety = False
        self.assertIsNone(V14MazePlanner(v14=cfg)._l45_cfg(_state(23, 17)))

    def test_plans_on_a_level_4_board_with_three_flames(self):
        pl = V14MazePlanner()
        base = pl.v14
        plan = pl.choose(_state(23, 17, enemies={(3, 9), (19, 9), (11, 1)}))
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertEqual(pl.v14stats.get("l45"), 1)
        self.assertIsNotNone(plan.direction)
        self.assertIs(pl.v14, base)             # restored after the call


if __name__ == "__main__":
    unittest.main()
