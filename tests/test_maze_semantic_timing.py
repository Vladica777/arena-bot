"""MazeInputTiming.forecast with IQOS semantic fields (flames, freeze, hazards, pickups).

Pure, deterministic: synthetic MazeStates only, no vision, OS input or live game.
"""
import dataclasses
import unittest

from arena_bot.maze import MazeState
from arena_bot.maze_motion import MotionMazeState, MotionTrack, next_cells, threat_seeds
from arena_bot.maze_timing import MazeInputTiming
from arena_bot.model import Direction

R = Direction.RIGHT

ROOM = ["#" * 12] + ["#" + "." * 10 + "#" for _ in range(10)] + ["#" * 12]
CORRIDOR = ["#" * 10, "#........#", "#" * 10]


def parse(rows):
    walls = frozenset((x, y) for y, row in enumerate(rows) for x, ch in enumerate(row) if ch == "#")
    return len(rows[0]), len(rows), walls


def at(rows, player, t=1.0, **fields):
    w, h, walls = parse(rows)
    fields = {k: frozenset(v) for k, v in fields.items()}
    return MazeState(w, h, player, walls=walls, direction=R, timestamp=t, **fields)


def timed(rows, cells, delay_ms, **kw):
    """Timing that saw the player step through ``cells`` at 100 ms per cell."""
    timing = MazeInputTiming(initial_delay_ms=delay_ms, **kw)
    for i, c in enumerate(cells):
        timing.observe(at(rows, c, t=i * 0.1), i * 0.1)
    return timing


def runner(horizon, **kw):
    """Timing heading RIGHT along row 2 of ROOM, now at (1,2), with the given horizon."""
    timing = MazeInputTiming(initial_delay_ms=horizon * 100 + 50, **kw)
    # Measure tick and heading on a rightward run along row 3, then query states
    # at (1,2): the forecast only uses heading and tick, not the pose history.
    for i, x in enumerate((1, 2, 3)):
        timing.observe(at(ROOM, (x, 3), t=i * 0.1), i * 0.1)
    assert timing.heading is R and abs(timing.tick_ms - 100.0) < 1e-9
    assert timing.horizon == horizon
    return timing


class TestFrozenEnemies(unittest.TestCase):
    def test_frozen_adjacency_is_safe_and_not_inflated(self):
        timing = runner(3)                               # path (2,2) (3,2) (4,2)
        frozen = at(ROOM, (1, 2), enemies={(3, 3)}, frozen_enemies={(3, 3)})
        fc = timing.forecast(frozen)
        self.assertIsNotNone(fc, timing.last_forecast_reason)
        self.assertEqual(fc.player, (4, 2))
        self.assertEqual(fc.enemies, frozenset({(3, 3)}))      # no mobility blob
        self.assertEqual(fc.frozen_enemies, frozenset({(3, 3)}))
        # The same flame, not frozen, is one step from the path: fail closed.
        live = at(ROOM, (1, 2), enemies={(3, 3)})
        self.assertIsNone(timing.forecast(live))
        self.assertIn("enemy", timing.last_forecast_reason)

    def test_frozen_contact_fails_closed(self):
        timing = runner(3)
        on_path = at(ROOM, (1, 2), enemies={(4, 2)}, frozen_enemies={(4, 2)})
        self.assertIsNone(timing.forecast(on_path))
        self.assertIn("frozen enemy", timing.last_forecast_reason)
        # Beyond the horizon the frozen flame is just an obstacle for the planner.
        beyond = at(ROOM, (1, 2), enemies={(5, 2)}, frozen_enemies={(5, 2)})
        fc = timing.forecast(beyond)
        self.assertEqual(fc.player, (4, 2))
        self.assertIn((5, 2), fc.enemies)
        # Player already on a frozen flame.
        self.assertIsNone(timing.forecast(at(ROOM, (1, 2), enemies={(1, 2)}, frozen_enemies={(1, 2)})))

    def test_frozen_listed_without_enemy_is_still_lethal(self):
        # Defensive: vision violating frozen_enemies <= enemies must not hide contact.
        timing = runner(3)
        self.assertIsNone(timing.forecast(at(ROOM, (1, 2), frozen_enemies={(3, 2)})))
        fc = timing.forecast(at(ROOM, (1, 2), frozen_enemies={(3, 4)}))
        self.assertIn((3, 4), fc.enemies)                      # kept in contact set

    def test_thaw_is_dangerous_on_the_first_unfrozen_frame(self):
        timing = runner(3)
        frame1 = at(ROOM, (1, 2), t=1.0, enemies={(4, 3)}, frozen_enemies={(4, 3)})
        self.assertIsNotNone(timing.forecast(frame1))
        frame2 = at(ROOM, (1, 2), t=1.05, enemies={(4, 3)})    # vision: no longer frozen
        self.assertIsNone(timing.forecast(frame2))
        self.assertIn("enemy can reach", timing.last_forecast_reason)


class TestMovingFlames(unittest.TestCase):
    def test_flame_reachable_within_delay(self):
        timing = runner(3)                               # (4,2) is reached at tick 3
        self.assertIsNone(timing.forecast(at(ROOM, (1, 2), enemies={(4, 5)})))  # 3 steps away
        fc = timing.forecast(at(ROOM, (1, 2), enemies={(4, 6)}))                 # 4 steps away
        self.assertIsNotNone(fc, timing.last_forecast_reason)
        self.assertIn((4, 4), fc.enemies)                      # capped radius-2 blob
        self.assertNotIn((4, 3), fc.enemies)

    def test_frozen_neighbour_does_not_mask_moving_flame(self):
        timing = runner(3)
        st = at(ROOM, (1, 2), enemies={(4, 5), (9, 9)}, frozen_enemies={(9, 9)})
        self.assertIsNone(timing.forecast(st))

    def test_longer_delay_reaches_farther_flame(self):
        st = at(ROOM, (1, 2), enemies={(7, 5)})          # can meet the player at (6,2), tick 5
        self.assertIsNotNone(runner(4).forecast(st))
        self.assertIsNone(runner(5).forecast(st))


class TestStaticHazards(unittest.TestCase):
    def test_hazard_on_path_fails_closed(self):
        timing = runner(3)
        self.assertIsNone(timing.forecast(at(ROOM, (1, 2), hazards={(3, 2)})))
        self.assertIn("static hazard", timing.last_forecast_reason)
        self.assertIsNone(timing.forecast(at(ROOM, (1, 2), hazards={(1, 2)})))   # standing in it

    def test_adjacent_hazard_is_not_spread(self):
        timing = runner(3)
        st = at(ROOM, (1, 2), hazards={(3, 3), (5, 2)})  # beside the path and one past its end
        fc = timing.forecast(st)
        self.assertIsNotNone(fc, timing.last_forecast_reason)
        self.assertEqual(fc.player, (4, 2))
        self.assertEqual(fc.hazards, st.hazards)
        self.assertEqual(fc.enemies, frozenset())              # hazards are not movers

    def test_hazard_checked_at_horizon_zero(self):
        timing = MazeInputTiming()                       # tick unknown -> horizon 0
        self.assertIsNone(timing.forecast(at(ROOM, (2, 2), hazards={(2, 2)})))
        st = at(ROOM, (2, 2), hazards={(3, 2)})
        self.assertEqual(timing.forecast(st), st)


class TestPredictions(unittest.TestCase):
    def test_prediction_blocks_immediate_step(self):
        timing = runner(1)                               # path (2,2)
        self.assertIsNone(timing.forecast(at(ROOM, (1, 2), enemy_predictions={(2, 2)})))
        self.assertIn("predicted", timing.last_forecast_reason)

    def test_prediction_crossing_from_frozen_neighbour(self):
        # A flame at (4,2) still marked frozen but observed starting toward (3,2):
        # the frozen cell is never touched (horizon 2), only the predicted cell is.
        timing = runner(2)                               # path (2,2) (3,2)
        base = dict(enemies={(4, 2)}, frozen_enemies={(4, 2)})
        self.assertIsNotNone(timing.forecast(at(ROOM, (1, 2), **base)))
        self.assertIsNone(timing.forecast(at(ROOM, (1, 2), enemy_predictions={(3, 2)}, **base)))
        self.assertIn("predicted", timing.last_forecast_reason)

    def test_prediction_spreads_one_tick_late(self):
        # Threat predicted to step onto the cell the player is leaving: it chases
        # one tick behind, so the forecast survives; predicted cells join enemies.
        timing = runner(3)
        st = at(ROOM, (1, 2), enemy_predictions={(1, 2)})
        fc = timing.forecast(st)
        self.assertIsNotNone(fc, timing.last_forecast_reason)
        self.assertIn((1, 2), fc.enemies)
        self.assertIn((3, 2), fc.enemies)                      # spread radius min(2, cap)
        self.assertNotIn((4, 2), fc.enemies)
        self.assertEqual(fc.enemy_predictions, st.enemy_predictions)
        # With a 2x enemy the spread catches up with the player.
        fast = runner(3, enemy_speed=2.0)
        self.assertIsNone(fast.forecast(st))

    def test_prediction_retained_at_horizon_zero(self):
        timing = MazeInputTiming()
        st = at(ROOM, (2, 2), enemy_predictions={(3, 2)})
        fc = timing.forecast(st)
        self.assertEqual(fc, st)                               # planner owns the immediate step


class TestFieldsAndPickups(unittest.TestCase):
    def test_semantic_fields_survive_and_pickups_on_path_consumed(self):
        timing = runner(3)
        st = at(ROOM, (1, 2),
                pellets={(3, 2), (8, 8)}, bonuses={(3, 2), (8, 8)},
                powerups={(4, 2), (7, 7)},
                enemies={(6, 6), (9, 2)}, frozen_enemies={(6, 6)},
                hazards={(9, 9)}, enemy_predictions={(10, 9)})
        fc = timing.forecast(st)
        self.assertIsNotNone(fc, timing.last_forecast_reason)
        self.assertEqual(fc.player, (4, 2))
        self.assertEqual(fc.bonuses, frozenset({(8, 8)}))
        self.assertEqual(fc.pellets, frozenset({(8, 8)}))
        self.assertEqual(fc.powerups, frozenset({(7, 7)}))
        # Eating the powerup in the forecast does not freeze anything.
        self.assertEqual(fc.frozen_enemies, frozenset({(6, 6)}))
        self.assertEqual(fc.hazards, st.hazards)
        self.assertEqual(fc.enemy_predictions, st.enemy_predictions)
        self.assertIn((6, 6), fc.enemies)                      # frozen stays lethal
        self.assertNotIn((6, 7), fc.enemies)                   # ...and is not inflated
        self.assertIn((7, 2), fc.enemies)                      # the live flame still is
        self.assertIn((10, 9), fc.enemies)                     # predicted cell folded in

    def test_pickups_kept_when_no_step_is_projected(self):
        timing = timed(CORRIDOR, [(6, 1), (7, 1), (8, 1)], 350)   # stalled at the wall
        self.assertEqual(timing.horizon, 3)
        st = at(CORRIDOR, (8, 1), bonuses={(8, 1)}, powerups={(8, 1), (2, 1)})
        fc = timing.forecast(st)
        self.assertEqual(fc.player, (8, 1))
        self.assertEqual(fc.bonuses, st.bonuses)
        self.assertEqual(fc.powerups, st.powerups)

    def test_reset_behaviour_unchanged(self):
        timing = runner(3)
        timing.reset_tracking()
        self.assertIsNone(timing.heading)
        self.assertEqual(timing.horizon, 3)                    # measured tick retained
        timing.reset()
        self.assertEqual(timing.horizon, 0)
        st = at(ROOM, (1, 2), enemies={(3, 2)}, frozen_enemies={(3, 2)}, hazards={(5, 5)})
        self.assertEqual(timing.forecast(st), st)


def tracked(state, cells, lead, heading):
    """``state`` as a MotionMazeState with one verified track (as MotionTracker emits it)."""
    cells = frozenset(cells)
    nxt = next_cells(state, cells, heading)
    values = {f.name: getattr(state, f.name) for f in dataclasses.fields(state)}
    values["enemy_predictions"] = state.enemy_predictions | nxt
    return MotionMazeState(**values, tracked_enemies=cells,
                           motion_tracks=(MotionTrack(cells, lead, heading, nxt),))


class TestObservedMotion(unittest.TestCase):
    """Forecast with maze_motion tracks: predicted sources at t1, untracked at t0."""

    def test_flame_moving_away_no_longer_blocks(self):
        timing = runner(3)                               # path (2,2) (3,2) (4,2)
        plain = at(ROOM, (1, 2), enemies={(4, 4)})       # 2 steps from (4,2): fails at t0
        self.assertIsNone(timing.forecast(plain))
        self.assertIn("enemy can reach", timing.last_forecast_reason)
        away = tracked(plain, {(4, 4)}, (4, 4), Direction.DOWN)
        fc = timing.forecast(away)
        self.assertIsNotNone(fc, timing.last_forecast_reason)
        self.assertEqual(fc.player, (4, 2))
        self.assertIsInstance(fc, MotionMazeState)
        self.assertIn((4, 4), fc.enemies)                # still a contact cell

    def test_predictions_use_one_tick_offset(self):
        # Player reaches (4,2) at t3. A flame heading UP the column is a
        # head-on approach: its predicted cell (one closer) seeded at t1 must
        # fail exactly where the untracked t0 source fails, no later.
        timing = runner(3)
        for src, fails in (((4, 4), True), ((4, 5), True), ((4, 6), False)):
            plain = at(ROOM, (1, 2), enemies={src})
            up = tracked(plain, {src}, src, Direction.UP)
            self.assertEqual(timing.forecast(plain) is None, fails, src)
            self.assertEqual(timing.forecast(up) is None, fails, src)
            if fails:
                self.assertIn("predicted", timing.last_forecast_reason)

    def test_head_on_tracked_flame_still_blocks(self):
        timing = runner(3)
        st_ = tracked(at(ROOM, (1, 2), enemies={(6, 2)}), {(6, 2)}, (6, 2), Direction.LEFT)
        self.assertIsNone(timing.forecast(st_))
        self.assertIn("predicted", timing.last_forecast_reason)

    def test_tracked_source_contact_fails_closed(self):
        timing = runner(3)
        st_ = tracked(at(ROOM, (1, 2), enemies={(4, 2)}), {(4, 2)}, (4, 2), Direction.RIGHT)
        self.assertIsNone(timing.forecast(st_))          # a paused flame still occupies (4,2)
        self.assertIn("enemy", timing.last_forecast_reason)

    def test_untracked_sources_keep_t0_threat(self):
        timing = runner(3)
        base = at(ROOM, (1, 2), enemies={(4, 7), (4, 4)})
        mixed = tracked(base, {(4, 7)}, (4, 7), Direction.DOWN)   # (4,4) untracked
        self.assertIsNone(timing.forecast(mixed))
        self.assertIn("enemy can reach", timing.last_forecast_reason)

    def test_missing_or_inconsistent_metadata_is_conservative(self):
        timing = runner(3)
        plain = at(ROOM, (1, 2), enemies={(4, 4)})
        values = {f.name: getattr(plain, f.name) for f in dataclasses.fields(plain)}
        no_tracks = MotionMazeState(**values, tracked_enemies=frozenset({(4, 4)}))
        self.assertIsNone(timing.forecast(no_tracks))
        good = tracked(plain, {(4, 4)}, (4, 4), Direction.DOWN)
        straight = dataclasses.replace(good, enemy_predictions=frozenset({(4, 5)}))
        self.assertIsNone(timing.forecast(straight))     # sides missing -> not verified
        frozen = dataclasses.replace(good, frozen_enemies=frozenset({(4, 4)}))
        fc = timing.forecast(frozen)                     # frozen semantics win: contact only
        self.assertIsNotNone(fc)

    def test_metadata_survives_and_blob_overlap_drops_track(self):
        timing = runner(1)                               # path (2,2); blob radius 1
        far = tracked(at(ROOM, (1, 2), enemies={(8, 8), (5, 6)}), {(8, 8)}, (8, 8), Direction.DOWN)
        fc = timing.forecast(far)
        self.assertIsInstance(fc, MotionMazeState)
        self.assertEqual(fc.tracked_enemies, {(8, 8)})
        self.assertEqual(fc.motion_tracks, far.motion_tracks)
        self.assertEqual(fc.enemy_predictions, far.enemy_predictions)
        # An untracked flame whose 1-step blob covers the tracked cell: the
        # forecast state must not hide that blob cell from the planner.
        near = tracked(at(ROOM, (1, 2), enemies={(8, 8), (8, 7)}), {(8, 8)}, (8, 8), Direction.DOWN)
        fc = timing.forecast(near)
        self.assertEqual(fc.tracked_enemies, frozenset())
        self.assertEqual(fc.motion_tracks, ())
        self.assertEqual(threat_seeds(fc).get((8, 8)), 0)
        for c, v in threat_seeds(near).items():          # never weaker than the observed frame
            self.assertLessEqual(threat_seeds(fc).get(c, 99), v)

    def test_horizon_zero_returns_state_unchanged(self):
        timing = MazeInputTiming()
        st_ = tracked(at(ROOM, (2, 2), enemies={(6, 6)}), {(6, 6)}, (6, 6), Direction.DOWN)
        self.assertEqual(timing.forecast(st_), st_)


if __name__ == "__main__":
    unittest.main()
