"""Conservative boundaries between motion metadata and production control."""
import unittest
from dataclasses import replace
from unittest.mock import patch
from arena_bot.controller import Controller
from arena_bot.maze import MazeObservation,MazeState
from arena_bot.maze_motion import MotionMazeState,MotionTracker,tracked_sources
from arena_bot.model import Direction,Plan


class Tracker:
    def observe(self,frame,timestamp=None):
        return MazeObservation(replace(frame,timestamp=timestamp),'ok')
    def reset(self): pass


class MotionIntegrationTests(unittest.TestCase):
    def test_two_adjacent_moving_flames_keep_side_exits_for_both(self):
        tracker=MotionTracker(Tracker())
        for i in range(3):
            state=MazeState(11,7,(1,1),enemies=frozenset({(3+i,3),(4+i,3)}))
            observed=tracker.observe(state,timestamp=i*.1).state
            if i<2:
                self.assertFalse(tracked_sources(observed))
        # A two-cell component may be two co-moving flames. Both flames' side
        # exits must be threatened, even when the shared heading is verified.
        self.assertEqual(tracked_sources(observed),observed.enemies)
        for x,y in observed.enemies:
            self.assertIn((x,y-1),observed.enemy_predictions)
            self.assertIn((x,y+1),observed.enemy_predictions)

    def test_unverified_tracked_cells_do_not_relax_retry_safety(self):
        state=MotionMazeState(7,7,(3,3),enemies=frozenset({(3,5)}),
                              tracked_enemies=frozenset({(3,5)}))
        bot=Controller(None,kind='maze',tracker=Tracker())
        with patch.object(bot,'_choose_maze',return_value=Plan(Direction.DOWN,((3,4),))):
            self.assertIn('enemy reach',bot._maze_plan(state)[1])
