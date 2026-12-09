"""Known utility pickups are deliberate goals, with contact safety intact."""
import unittest
from arena_bot.maze import MazePlanner,MazeState
from arena_bot.model import Direction

class PickupPriorityTests(unittest.TestCase):
    def test_seek_nearby_utility_before_there_is_a_flame_emergency(self):
        state=MazeState(7,7,(1,2),pellets=frozenset({(2,2),(3,2),(4,2)}),
                        powerups=frozenset({(1,1)}),direction=Direction.RIGHT)
        planner=MazePlanner();plan=planner.choose(state)
        self.assertEqual(planner.destination,(1,1))
        self.assertTrue(plan.reason.startswith('power-up'),plan.reason)

    def test_pickup_overlapped_by_a_flame_is_not_a_goal(self):
        state=MazeState(7,7,(1,2),pellets=frozenset({(3,2),(4,2)}),
                        powerups=frozenset({(1,1)}),enemies=frozenset({(1,1)}))
        planner=MazePlanner();plan=planner.choose(state)
        self.assertNotEqual(planner.destination,(1,1))
        if plan.path:self.assertNotIn((1,1),plan.path)

    def test_frozen_contact_is_blocked_even_if_a_pickup_is_reported_there(self):
        state=MazeState(7,7,(1,2),pellets=frozenset({(3,2),(4,2)}),
                        powerups=frozenset({(1,1)}),frozen_enemies=frozenset({(1,1)}))
        planner=MazePlanner();plan=planner.choose(state)
        self.assertNotEqual(planner.destination,(1,1))
        if plan.path:self.assertNotIn((1,1),plan.path)
