"""Observed-motion flame tracking (arena_bot.maze_motion).

Pure and deterministic: synthetic MazeStates fed through a fake recogniser,
plus the local MazeGame fixture / MazeVision. No OS input, network or live game.
"""
import dataclasses
import unittest

from arena_bot.maze import MazeGame, MazeObservation, MazeState, MazeVision, _flood, _graph_for
from arena_bot.maze_motion import (MotionMazeState, MotionTrack, MotionTracker, legal_exits,
                                   threat_seeds, tracked_sources, verified_tracks)
from arena_bot.model import Direction

U, R, D, L = Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT

ROOM = ["#" * 12] + ["#" + "." * 10 + "#" for _ in range(10)] + ["#" * 12]
CROSS = [
    "###########",
    "#####.#####",
    "#.........#",
    "#####.#####",
    "###########",
]
CORRIDOR = ["#" * 12, "#" + "." * 10 + "#", "#" * 12]
# Open tunnel row 1 (x=0 and x=9 are open), used with wrap=True.
TUNNEL = ["##########", "..........", "##########"]


def parse(rows):
    walls = frozenset((x, y) for y, row in enumerate(rows) for x, ch in enumerate(row) if ch == "#")
    return len(rows[0]), len(rows), walls


def st(rows, enemies, t, player=None, wrap=False, **fields):
    w, h, walls = parse(rows)
    if player is None:
        player = next((x, y) for y in range(h) for x in range(w) if (x, y) not in walls
                      and (x, y) not in set(enemies))
    fields = {k: frozenset(v) for k, v in fields.items()}
    return MazeState(w, h, player, walls=walls, enemies=frozenset(enemies), wrap=wrap, timestamp=t, **fields)


class Feed:
    """Fake recogniser: the 'frame' is the MazeState (or None) to report."""

    def __init__(self):
        self.resets = 0
        self.calls = []
        self.extra = "delegated"

    def observe(self, frame, timestamp=None):
        self.calls.append(timestamp)
        return MazeObservation(frame, "ok" if frame is not None else "player not found")

    def reset(self):
        self.resets += 1


def run(frames, **kw):
    tracker = MotionTracker(Feed(), **kw)
    out = None
    for f in frames:
        out = tracker.observe(f, timestamp=None if f is None else f.timestamp).state
    return tracker, out


def walk(rows, cells, t0=0.0, dt=0.1, **kw):
    """One flame stepping through ``cells`` (each item a cell or a set of cells)."""
    frames = []
    for i, c in enumerate(cells):
        enemies = c if isinstance(c, (set, frozenset)) else {c}
        frames.append(st(rows, enemies, t0 + i * dt, **kw))
    return frames


def dist_map(state):
    return _flood(_graph_for(state).enemy_adj, threat_seeds(state))


class TestVerifiedMotion(unittest.TestCase):
    def test_flame_moving_away_frees_the_cell_behind(self):
        _, s = run(walk(ROOM, [(3, 5), (4, 5), (5, 5)], player=(1, 1)))
        self.assertIsInstance(s, MotionMazeState)
        self.assertEqual(s.tracked_enemies, {(5, 5)})
        (t,) = s.motion_tracks
        self.assertEqual((t.lead, t.heading), ((5, 5), R))
        self.assertEqual(t.next_cells, {(6, 5), (5, 4), (5, 6)})       # forward + both sides
        self.assertNotIn((4, 5), s.enemy_predictions)                   # never behind
        seeds = threat_seeds(s)
        self.assertNotIn((5, 5), seeds)
        self.assertEqual({c: v for c, v in seeds.items()}, {(6, 5): 1, (5, 4): 1, (5, 6): 1})
        d = dist_map(s)
        self.assertEqual(d[(4, 5)], 3)          # behind: only after a step then a turn back
        self.assertEqual(d[(3, 5)], 4)
        # The same scene without verified motion: behind is one step away.
        plain = st(ROOM, {(5, 5)}, 1.0, player=(1, 1))
        self.assertEqual(dist_map(plain)[(4, 5)], 1)

    def test_single_transition_is_not_enough(self):
        _, s = run(walk(ROOM, [(4, 5), (5, 5)], player=(1, 1)))
        self.assertEqual(s.tracked_enemies, frozenset())
        self.assertEqual(threat_seeds(s), {(5, 5): 0})
        _, one = run(walk(ROOM, [(4, 5), (5, 5)], player=(1, 1)), min_transitions=1)
        self.assertEqual(one.tracked_enemies, {(5, 5)})

    def test_head_on_and_crossing_stay_blocked(self):
        # Flame heading LEFT toward a player at (2,5): the cell in front is predicted.
        _, s = run(walk(ROOM, [(7, 5), (6, 5), (5, 5)], player=(2, 5)))
        self.assertEqual(s.tracked_enemies, {(5, 5)})
        self.assertIn((4, 5), s.enemy_predictions)
        self.assertEqual(dist_map(s)[(3, 5)], 2)
        # Crossing: flame heading DOWN past the player's row; side cells covered.
        _, s = run(walk(ROOM, [(5, 2), (5, 3), (5, 4)], player=(2, 5)))
        self.assertEqual(s.motion_tracks[0].next_cells, {(5, 5), (4, 4), (6, 4)})
        self.assertEqual(dist_map(s)[(4, 5)], 2)

    def test_junction_turn_covered_never_straight_only(self):
        _, s = run(walk(CROSS, [(3, 2), (4, 2), (5, 2)], player=(9, 2)))
        (t,) = s.motion_tracks
        self.assertEqual(t.next_cells, {(6, 2), (5, 1), (5, 3)})
        self.assertTrue(t.next_cells <= s.enemy_predictions)
        # Corner: forward is a wall, both legal side exits predicted.
        corner = ["#######", "#.....#", "#####.#", "#######"]
        _, s = run(walk(corner, [(3, 1), (4, 1), (5, 1)], player=(1, 1)))
        self.assertEqual(s.motion_tracks[0].next_cells, {(5, 2)})

    def test_dead_end_keeps_full_reach(self):
        dead = ["#######", "#.....#", "#######"]
        _, s = run(walk(dead, [(3, 1), (4, 1), (5, 1)], player=(1, 1)))
        self.assertEqual(s.tracked_enemies, frozenset())
        self.assertEqual(threat_seeds(s), {(5, 1): 0})

    def test_tweening_pair_tracks_lead_cell(self):
        cells = [(3, 5), {(3, 5), (4, 5)}, (4, 5), {(4, 5), (5, 5)}]
        _, s = run(walk(ROOM, cells, dt=0.05, player=(1, 1)))
        (t,) = s.motion_tracks
        self.assertEqual((t.cells, t.lead, t.heading), ({(4, 5), (5, 5)}, (5, 5), R))
        # Lead exits plus the rear cell's sides (could be two flames in convoy).
        self.assertEqual(t.next_cells, {(6, 5), (5, 4), (5, 6), (4, 4), (4, 6)})
        self.assertNotIn((3, 5), t.next_cells)
        self.assertNotIn((4, 5), threat_seeds(s))
        self.assertNotIn((5, 5), threat_seeds(s))
        self.assertEqual(dist_map(s)[(3, 5)], 3)
        self.assertEqual(dist_map(s)[(2, 5)], 4)

    def test_stationary_frames_hold_heading_briefly(self):
        base = [(3, 5), (4, 5), (5, 5)]
        frames = walk(ROOM, base + [(5, 5)], player=(1, 1))     # +0.1 s, same cell
        _, s = run(frames)
        self.assertEqual(s.tracked_enemies, {(5, 5)})
        frames = walk(ROOM, base + [(5, 5)] * 4, player=(1, 1))  # 0.4 s without a step
        _, s = run(frames)
        self.assertEqual(s.tracked_enemies, frozenset())


class TestNoRelaxation(unittest.TestCase):
    def test_reversal_needs_fresh_confirmation(self):
        _, s = run(walk(ROOM, [(3, 5), (4, 5), (5, 5), (4, 5)], player=(1, 1)))
        self.assertEqual(s.tracked_enemies, frozenset())
        _, s = run(walk(ROOM, [(3, 5), (4, 5), (5, 5), (4, 5), (3, 5)], player=(1, 1)))
        self.assertEqual(s.motion_tracks[0].heading, L)

    def test_turn_restarts_count(self):
        # Superseded in v7 fixes (QA F1, documented in maze-fixes-v7-report):
        # a VERIFIED track turning into one of its own predicted non-reverse
        # exits stays verified (see TestVerifiedCornerTurn in
        # test_maze_fixes_v7). An UNVERIFIED track (one transition) that turns
        # still restarts the count, and a reversal always does (above).
        _, s = run(walk(ROOM, [(3, 5), (4, 5), (4, 6)], player=(1, 1)))
        self.assertEqual(s.tracked_enemies, frozenset())
        _, s = run(walk(ROOM, [(3, 5), (4, 5), (4, 6), (4, 7)], player=(1, 1)))
        self.assertEqual(s.motion_tracks[0].heading, D)       # fresh 2 transitions after the turn

    def test_diagonal_or_long_jump_is_not_motion(self):
        _, s = run(walk(ROOM, [(3, 5), (4, 5), (5, 5), (6, 6), (7, 6)], player=(1, 1)))
        self.assertEqual(s.tracked_enemies, frozenset())
        _, s = run(walk(ROOM, [(2, 5), (4, 5), (6, 5)], player=(1, 1)))
        self.assertEqual(s.tracked_enemies, frozenset())

    def test_stale_gap_resets(self):
        frames = walk(ROOM, [(3, 5), (4, 5)], player=(1, 1)) + [st(ROOM, {(5, 5)}, 0.55, player=(1, 1))]
        tracker, s = run(frames)
        self.assertEqual(s.tracked_enemies, frozenset())
        self.assertEqual(tracker.last_motion_reason, "frame gap")
        frames = walk(ROOM, [(3, 5), (4, 5)], player=(1, 1)) + [st(ROOM, {(5, 5)}, 0.1, player=(1, 1))]
        _, s = run(frames)                                      # time did not advance
        self.assertEqual(s.tracked_enemies, frozenset())

    def test_invalid_observation_resets(self):
        frames = walk(ROOM, [(3, 5), (4, 5)], player=(1, 1))
        frames += [None, st(ROOM, {(5, 5)}, 0.25, player=(1, 1)), st(ROOM, {(6, 5)}, 0.3, player=(1, 1))]
        tracker, s = run(frames)
        self.assertEqual(s.tracked_enemies, frozenset())       # only one transition since the reset
        self.assertIsNone(tracker.observe(None).state)
        self.assertTrue(tracker.last_motion_reason.startswith("invalid observation"))

    def test_layout_change_resets(self):
        frames = walk(ROOM, [(3, 5), (4, 5)], player=(1, 1))
        w, h, walls = parse(ROOM)
        new_walls = walls | {(8, 8), (8, 9), (9, 8)}
        frames.append(MazeState(w, h, (1, 1), walls=new_walls, enemies=frozenset({(5, 5)}), timestamp=0.2))
        tracker, s = run(frames)
        self.assertEqual(s.tracked_enemies, frozenset())
        self.assertEqual(tracker.last_motion_reason, "layout changed")

    def test_nearby_other_flame_blocks_relaxation(self):
        a = [(3, 5), (4, 5), (5, 5)]
        b = [(3, 8), (4, 8), (5, 8)]                           # 3 cells away, same heading
        frames = [st(ROOM, {x, y}, i * 0.1, player=(1, 1)) for i, (x, y) in enumerate(zip(a, b))]
        _, s = run(frames)
        self.assertEqual(s.tracked_enemies, frozenset())
        self.assertEqual(threat_seeds(s), {(5, 5): 0, (5, 8): 0})
        b = [(3, 9), (4, 9), (5, 9)]                           # 4 cells away: both tracked
        frames = [st(ROOM, {x, y}, i * 0.1, player=(1, 1)) for i, (x, y) in enumerate(zip(a, b))]
        _, s = run(frames)
        self.assertEqual(s.tracked_enemies, {(5, 5), (5, 9)})

    def test_ambiguous_group_is_not_matched(self):
        # Two flames merge into one visible cell: which one it is is unknown,
        # so its history restarts there (one unique step later is not enough).
        frames = [st(ROOM, {(3, 5), (7, 5)}, 0.0, player=(1, 1)),
                  st(ROOM, {(4, 5), (6, 5)}, 0.1, player=(1, 1)),
                  st(ROOM, {(5, 5)}, 0.2, player=(1, 1)),
                  st(ROOM, {(6, 5)}, 0.3, player=(1, 1))]
        _, s = run(frames)
        self.assertEqual(s.tracked_enemies, frozenset())
        # One flame splitting into two candidate groups: neither inherits the heading.
        frames = walk(ROOM, [(3, 5), (4, 5), (5, 5)], player=(1, 1))
        frames.append(st(ROOM, {(6, 5), (5, 7)}, 0.3, player=(1, 1)))
        _, s = run(frames, isolation=0)
        self.assertEqual(s.tracked_enemies, frozenset())

    def test_frozen_and_hazard_never_tracked(self):
        cells = [(3, 5), (4, 5), (5, 5)]
        frozen = [st(ROOM, {c}, i * 0.1, player=(1, 1), frozen_enemies={c}) for i, c in enumerate(cells)]
        _, s = run(frozen)
        self.assertEqual(s.tracked_enemies, frozenset())
        hazard = [st(ROOM, {c}, i * 0.1, player=(1, 1), hazards={c}) for i, c in enumerate(cells)]
        _, s = run(hazard)
        self.assertEqual(s.tracked_enemies, frozenset())
        self.assertEqual(threat_seeds(s), {(5, 5): 0})
        # A frozen flame nearby also disqualifies the moving one (forced reversal risk).
        near = [st(ROOM, {c, (7, 6)}, i * 0.1, player=(1, 1), frozen_enemies={(7, 6)})
                for i, c in enumerate(cells)]
        _, s = run(near)
        self.assertEqual(s.tracked_enemies, frozenset())

    def test_sprite_on_wall_not_tracked(self):
        cells = [(3, 1), (4, 1), (5, 1)]
        frames = [st(CROSS, {c}, i * 0.1, player=(1, 2)) for i, c in enumerate(cells)]
        _, s = run(frames)
        self.assertEqual(s.tracked_enemies, frozenset())


class TestWrap(unittest.TestCase):
    def test_wrapped_tunnel_transition(self):
        _, s = run(walk(TUNNEL, [(1, 1), (0, 1), (9, 1)], wrap=True, player=(5, 1)))
        (t,) = s.motion_tracks
        self.assertEqual((t.lead, t.heading), ((9, 1), L))
        self.assertEqual(t.next_cells, {(8, 1)})                  # (0,1) is behind, across the seam
        self.assertNotIn((9, 1), threat_seeds(s))
        self.assertNotIn((0, 1), s.enemy_predictions)
        _, s = run(walk(TUNNEL, [(0, 1), (9, 1), (8, 1)], wrap=True, player=(5, 1)))
        self.assertEqual(s.motion_tracks[0].next_cells, {(7, 1)})

    def test_no_wrap_jump_is_not_motion(self):
        _, s = run(walk(TUNNEL, [(1, 1), (0, 1), (9, 1), (8, 1)], wrap=False, player=(5, 1)))
        self.assertEqual(s.tracked_enemies, frozenset())


class TestMetadata(unittest.TestCase):
    def tracked_state(self):
        _, s = run(walk(ROOM, [(3, 5), (4, 5), (5, 5)], player=(1, 1)))
        return s

    def test_replace_preserves_subclass_metadata(self):
        s = self.tracked_state()
        r = dataclasses.replace(s, player=(2, 1))
        self.assertIsInstance(r, MotionMazeState)
        self.assertEqual(r.tracked_enemies, s.tracked_enemies)
        self.assertEqual(r.motion_tracks, s.motion_tracks)
        self.assertEqual(tracked_sources(r), {(5, 5)})
        hash(r)

    def test_default_motion_state_is_conservative(self):
        plain = st(ROOM, {(5, 5), (8, 8)}, 1.0, player=(1, 1), frozen_enemies={(8, 8)},
                   enemy_predictions={(2, 2)})
        m = MotionMazeState(**{f.name: getattr(plain, f.name) for f in dataclasses.fields(plain)})
        self.assertEqual(threat_seeds(plain), {(5, 5): 0, (2, 2): 1})
        self.assertEqual(threat_seeds(m), threat_seeds(plain))
        # tracked_enemies without track evidence: still seeded at 0.
        self.assertIn((5, 5), threat_seeds(dataclasses.replace(m, tracked_enemies=frozenset({(5, 5)}))))

    def test_inconsistent_tracks_rejected(self):
        s = self.tracked_state()
        t = s.motion_tracks[0]
        straight = dataclasses.replace(t, next_cells=frozenset({(6, 5)}))
        bad = [
            dataclasses.replace(s, motion_tracks=(straight,),
                                enemy_predictions=frozenset({(6, 5)})),          # straight-only
            dataclasses.replace(s, enemy_predictions=frozenset({(6, 5), (5, 4)})),  # pred missing
            dataclasses.replace(s, tracked_enemies=frozenset()),
            dataclasses.replace(s, motion_tracks=()),
            dataclasses.replace(s, frozen_enemies=frozenset({(5, 5)})),
            dataclasses.replace(s, hazards=frozenset({(5, 5)})),
            dataclasses.replace(s, enemies=frozenset({(9, 9)})),                    # source gone
            dataclasses.replace(s, motion_tracks=(dataclasses.replace(t, heading=L),)),
        ]
        for b in bad:
            self.assertEqual(verified_tracks(b), ())
            self.assertEqual(tracked_sources(b), frozenset())
        self.assertEqual(threat_seeds(bad[1])[(5, 5)], 0)

    def test_wrapped_predictions_preserved_and_unattributed(self):
        frames = walk(ROOM, [(3, 5), (4, 5), (5, 5)], player=(1, 1), enemy_predictions={(9, 9)})
        _, s = run(frames)
        self.assertIn((9, 9), s.enemy_predictions)
        self.assertEqual(s.enemy_predictions, {(9, 9), (6, 5), (5, 4), (5, 6)})
        # Underlying predictions alone never make a source tracked.
        frames = walk(ROOM, [(3, 5), (5, 5)], player=(1, 1), enemy_predictions={(6, 5), (5, 4), (5, 6)})
        _, s = run(frames)
        self.assertEqual(s.tracked_enemies, frozenset())
        self.assertEqual(threat_seeds(s)[(5, 5)], 0)

    def test_delegation_reset_and_timestamp(self):
        feed = Feed()
        tracker = MotionTracker(feed)
        self.assertEqual(tracker.extra, "delegated")
        self.assertIs(tracker.wrapped, feed)
        for f in walk(ROOM, [(3, 5), (4, 5), (5, 5)], player=(1, 1)):
            tracker.observe(f, timestamp=f.timestamp)
        self.assertEqual(feed.calls, [0.0, 0.1, 0.2])
        self.assertTrue(tracker.last_tracks)
        tracker.reset()
        self.assertEqual(feed.resets, 1)
        self.assertEqual(tracker.last_tracks, ())
        with self.assertRaises(AttributeError):
            tracker.no_such_attribute

    def test_legal_exits(self):
        w, h, walls = parse(CROSS)
        s = MazeState(w, h, (1, 2), walls=walls)
        self.assertEqual(legal_exits(s, (5, 2), R), {(6, 2), (5, 1), (5, 3)})
        self.assertEqual(legal_exits(s, (5, 2), U), {(5, 1), (4, 2), (6, 2)})


class TestFixture(unittest.TestCase):
    def test_tracked_predictions_sound_on_maze_game(self):
        """Every tracked flame's next observed cell is its own cell or a predicted exit."""
        checked = 0
        for seed in range(1, 9):
            game = MazeGame(seed=seed, enemy_count=3, chase=0.3)
            tracker = MotionTracker(Feed())
            prev = None
            prev_positions = []
            for step in range(250):
                s = tracker.observe(dataclasses.replace(game.state(), timestamp=step * 0.1),
                                    timestamp=step * 0.1).state
                if prev is not None:
                    for t in prev.motion_tracks:
                        for i, src in enumerate(prev_positions):
                            if src in t.cells:
                                checked += 1
                                self.assertIn(game.enemies[i], t.next_cells | t.cells, (seed, step, t))
                prev, prev_positions = s, list(game.enemies)
                if not game.step(None if step % 7 else Direction.DOWN):
                    break
        self.assertGreater(checked, 50)

    def test_pixel_pipeline_through_maze_vision(self):
        game = MazeGame(seed=3, enemy_count=1)
        tracker = MotionTracker(MazeVision())
        seen = []
        for step in range(30):
            obs = tracker.observe(game.frame(12), timestamp=step * 0.1)
            self.assertIsInstance(obs.state, MotionMazeState)
            self.assertEqual(obs.state.enemies, frozenset(game.enemies))
            seen.append(bool(obs.state.tracked_enemies))
            if not game.step(None):
                break
        self.assertTrue(any(seen))
        self.assertEqual(tracker.cols, 20)                    # delegated attribute


if __name__ == "__main__":
    unittest.main()
