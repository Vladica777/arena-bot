"""DIRECT HUNT (V14Config.direct_hunt): with blue (edible) flames on the board the v14 planner walks the shortest
worst-case-safe route to the nearest catchable one, and never routes through a lethal flame to get there."""
from __future__ import annotations

import unittest

from arena_bot.maze import MazeState
from arena_bot.model import Direction
from arena_bot.v14_planner import V14Config, V14MazePlanner, _Topo

W, H = 17, 9
# border walls + a grid of single-cell pillars (every corridor crossing is a junction)
WALLS = frozenset({(x, y) for x in range(W) for y in range(H) if x in (0, W - 1) or y in (0, H - 1)}
                  | {(x, y) for x in range(2, W - 2, 2) for y in range(2, H - 2, 2)})


def _planner(direct=True):
    cfg = V14Config()
    cfg.direct_hunt = direct
    return V14MazePlanner(v14=cfg)


def _state(player, edible=(), enemies=(), direction=Direction.RIGHT):
    pellets = frozenset((x, y) for x in range(10, W - 1) for y in range(1, H - 1)
                        if (x, y) not in WALLS and (x, y) != player)
    return MazeState(W, H, player, pellets=pellets, walls=WALLS, enemies=frozenset(enemies), direction=direction,
                     edible_enemies=frozenset(edible), timestamp=100.0)


class DirectHuntPlanner(unittest.TestCase):
    def test_goes_straight_for_the_blue_flame(self):
        pl = _planner()
        plan = pl.choose(_state((9, 1), edible={(3, 5)}))
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertEqual(pl.last_mode, "hunt")
        self.assertEqual(plan.path[-1], (3, 5))
        # shortest walking route: |9-3| + |1-5| = 10 cells
        self.assertEqual(len(plan.path), 10)
        self.assertTrue(plan.reason.startswith("eat"))

    def test_off_keeps_the_search_choice(self):
        pl = _planner(direct=False)
        pl.choose(_state((9, 1), edible={(3, 5)}))
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertNotIn("direct_hunt", pl.v14stats)

    def test_never_through_a_lethal_flame(self):
        pl = _planner()
        plan = pl.choose(_state((9, 1), edible={(3, 1)}, enemies={(5, 1), (5, 3)}))
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertNotIn("direct_hunt", pl.v14stats)
        self.assertNotIn((5, 1), plan.path)


class DirectHuntSearch(unittest.TestCase):
    def setUp(self):
        self.pl = _planner()
        self.st = _state((1, 1))
        self.T = _Topo(self.st)
        self.N = self.T.N
        self.Hh = self.pl.v14.h_hard
        self.Hs = self.pl.v14.h_soft

    def _run(self, target, rem, blocked=(), div=1.0):
        T, N = self.T, self.N
        occl = [[False] * (N + 1) for _ in range(self.Hh + 3)]
        for t, cell in blocked:
            occl[t][T.idx[cell]] = True
        Vl = [[True] * (N + 1) for _ in range(self.Hh + 1)]
        ql = [[0.0] * N for _ in range(self.Hs + 2)]
        return self.pl._direct_hunt(T, T.idx[(1, 1)], [(T.idx[target], rem, div)], occl, Vl, ql,
                                    self.Hh, self.Hs, T.nbr)

    def test_shortest_route(self):
        k, path, alive = self._run((5, 1), rem=10)
        self.assertEqual([self.T.cells[i] for i in path], [(2, 1), (3, 1), (4, 1), (5, 1)])
        self.assertEqual(alive, 1.0)

    def test_detour_around_an_occupied_cell(self):
        # (3, 1) is lethal at tick 2: the planner may not be on it then
        k, path, _ = self._run((5, 1), rem=20, blocked=[(2, (3, 1))])
        cells = [self.T.cells[i] for i in path]
        self.assertNotEqual(cells[1], (3, 1))
        self.assertEqual(cells[-1], (5, 1))

    def test_window_too_short(self):
        self.assertIsNone(self._run((5, 1), rem=3))
        # a moving flame closes slower: 4 cells at divisor 0.75 need 5.3 ticks
        self.assertIsNone(self._run((5, 1), rem=5, div=0.75))
        self.assertIsNotNone(self._run((5, 1), rem=6, div=0.75))


class HuntLead(unittest.TestCase):
    """The target of a moving blue flame is advanced along its heading by speed x observation lag."""

    def setUp(self):
        self.T = _Topo(_state((1, 1)))

    def _lead(self, start, direction, cells):
        from arena_bot.v14_planner import _DIRS
        k = _DIRS.index(direction)
        return self.T.cells[V14MazePlanner._hunt_lead(self.T, self.T.idx[start], k, cells)]

    def test_follows_the_corridor(self):
        # row 1 is a corridor; (3, 1) is a junction (pillar row 2 has a gap at x = 3)
        self.assertEqual(self._lead((1, 1), Direction.RIGHT, 1.0), (2, 1))
        self.assertEqual(self._lead((1, 1), Direction.RIGHT, 0.4), (1, 1))

    def test_stops_at_a_junction(self):
        self.assertEqual(self._lead((1, 1), Direction.RIGHT, 5.0), (3, 1))

    def test_stops_at_a_wall(self):
        self.assertEqual(self._lead((15, 1), Direction.RIGHT, 3.0), (15, 1))


class HudStrip(unittest.TestCase):
    def test_strip_reaches_past_the_board_edges(self):
        import numpy as np
        from types import SimpleNamespace
        from arena_bot.hud import HUD_SIDE_PITCHES, hud_strip
        frame = np.zeros((400, 800, 3), np.uint8)
        geo = SimpleNamespace(pitch_x=20.0, pitch_y=20.0, x=200.0, y=100.0, width=400.0)
        strip = hud_strip(frame, geo)
        self.assertIsNotNone(strip)
        self.assertEqual(strip.shape[1], int(400 + 2 * HUD_SIDE_PITCHES * 20))
        self.assertGreaterEqual(HUD_SIDE_PITCHES, 1.0)


if __name__ == "__main__":
    unittest.main()


class IconChase(unittest.TestCase):
    """A far icon the search does not route to is walked to on a worst-case-safe route (ICON CHASE)."""

    def _run(self, on, kind="utility", enemies=()):
        W, H = 23, 17
        walls = frozenset({(x, y) for x in range(W) for y in range(H) if x in (0, W - 1) or y in (0, H - 1)}
                          | {(x, y) for x in range(2, W - 2, 2) for y in range(2, H - 2, 2)})
        pel = frozenset((x, y) for x in range(1, 8) for y in range(1, H - 1) if (x, y) not in walls) - {(3, 1)}
        cfg = V14Config()
        cfg.icon_chase = on
        pl = V14MazePlanner(v14=cfg)
        st = MazeState(W, H, (3, 1), pellets=pel, walls=walls, direction=Direction.RIGHT, timestamp=100.0,
                       enemies=frozenset(enemies), powerups=frozenset({(21, 15)}),
                       powerup_kinds=frozenset({((21, 15), kind)}))
        return pl, pl.choose(st)

    def test_far_icon_is_chased(self):
        pl, plan = self._run(True)
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertEqual(pl.v14stats.get("icon_chase"), 1)
        self.assertEqual(plan.path[-1], (21, 15))
        self.assertTrue(plan.reason.startswith("power-up (chase"))

    def test_off(self):
        pl, plan = self._run(False)
        self.assertNotIn("icon_chase", pl.v14stats)
        self.assertNotEqual(plan.path[-1], (21, 15))

    def test_not_through_a_flame(self):
        pl, plan = self._run(True, enemies={(20, 15), (21, 14)})
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertNotIn((20, 15), plan.path)
        self.assertNotIn((21, 14), plan.path)


class BannerAvoid(unittest.TestCase):
    """Equal routes to a dot: the one that does not pass under the top banner is taken (BANNER AVOID)."""

    def _plan(self, on, banner):
        cfg = V14Config()
        cfg.banner_avoid = on
        pl = V14MazePlanner(v14=cfg)
        st = MazeState(W, H, (5, 1), pellets=frozenset({(13, 3)}), walls=WALLS, direction=Direction.DOWN,
                       timestamp=100.0, occluded=frozenset(banner))
        return pl, pl.choose(st)

    def test_route_avoids_the_banner(self):
        banner = {(c, r) for c in range(7, 12) for r in (0, 1)}
        pl, plan = self._plan(True, banner)
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertFalse(set(plan.path) & banner)
        self.assertEqual(plan.direction, Direction.DOWN)      # without the banner it goes right, through it

    def test_no_banner_no_change(self):
        pl, plan = self._plan(True, set())
        pl2, plan2 = self._plan(False, set())
        self.assertEqual(plan.direction, plan2.direction)


class NoFlameMagnet(unittest.TestCase):
    """With no flame on the board a magnet the economy would avoid is chased (NO-FLAME MAGNETS)."""

    def _run(self, on, flames=()):
        W2, H2 = 21, 15
        walls = frozenset({(x, y) for x in range(W2) for y in range(H2) if x in (0, W2 - 1) or y in (0, H2 - 1)}
                          | {(x, y) for x in range(2, W2 - 2, 2) for y in range(2, H2 - 2, 2)})
        pel = frozenset((x, y) for x in range(10, W2 - 1) for y in range(1, H2 - 1) if (x, y) not in walls) - {(15, 7)}
        cfg = V14Config()
        cfg.mag_no_flame = on
        pl = V14MazePlanner(v14=cfg)
        st = MazeState(W2, H2, (3, 1), pellets=pel, walls=walls, direction=Direction.RIGHT, timestamp=100.0,
                       enemies=frozenset(flames), powerups=frozenset({(15, 7)}),
                       powerup_kinds=frozenset({((15, 7), "magnet")}))
        return pl, pl.choose(st)

    def test_no_flame_magnet_is_chased(self):
        pl, plan = self._run(True)
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertIn((15, 7), plan.path)

    def test_economy_kept_with_a_flame(self):
        pl, plan = self._run(True, flames=((1, 13),))
        self.assertNotIn((15, 7), plan.path)

    def test_off(self):
        pl, plan = self._run(False)
        self.assertNotIn((15, 7), plan.path)
