"""Independent reviewer test (hardening v8, REQ-CORE-1 follow-up). Owner: reviewer. Not an owner assertion.

Liveness: ContinuousController's wall-stop re-issue budget is per blocked CELL. After a successful re-issue the
player visibly moves away; a LATER, independent wall-stop park at the same cell (pocket strategies revisit the
same dead-end cells) must again be allowed a re-issue, otherwise the bot parks forever with no input
(IQOS players do not move without a key).
"""
import unittest
from dataclasses import dataclass, field

from arena_bot.controller import Decision
from arena_bot.planner import Direction
from arena_bot.runtime import ContinuousController

DELTA = {Direction.UP: (0, -1), Direction.DOWN: (0, 1), Direction.LEFT: (-1, 0), Direction.RIGHT: (1, 0)}


@dataclass
class StubState:
    player: tuple
    direction: Direction | None
    enemies: tuple
    width: int = 7
    height: int = 7
    walls: frozenset = field(default_factory=lambda: frozenset({(6, 1)}))
    confidence: float = 1.0
    wrap: bool = False
    geometry_epoch: int = 1

    @property
    def snake(self):
        return (self.player,)

    def neighbor(self, cell, d):
        dx, dy = DELTA[d]
        return (cell[0] + dx, cell[1] + dy)

    def passable(self, cell):
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height and cell not in self.walls


class StubMaze:
    """Minimal maze controller: each frame dict gives the state and an optional stop reason."""
    kind = "maze"
    timing = None
    period = None

    def __init__(self):
        self.state = None
        self.retry_budget = 1
        self.last_snake = None
        self.tracker = None
        self.last_grid = None
        self.last_maze_walls = None
        self.maze_planner = None

    def process(self, frame, now=None):
        self.state = frame["state"]
        if frame.get("stop"):
            return Decision(None, frame["stop"], stop=True)
        return Decision("PLAN", "moving")

    def replan_current(self, now=None):
        return Decision("PLAN", "fresh plan")

    def command_sent(self, direction, now=None):
        pass


PARK = "Player parked while enemies move; input stopped"
WALL_CELL = (5, 1)   # heading RIGHT, (6, 1) is a wall: no motion possible without a key


def at_wall(k, stop=None):
    # enemy keeps moving (never back at the parked snapshot position (1, 5))
    enemy = (1, 5) if stop else (2 + k % 3, 4)
    return {"state": StubState(WALL_CELL, Direction.RIGHT, (enemy,)), "stop": stop}


def away(k):
    return {"state": StubState((5, 2 + k % 3), Direction.DOWN, ((1, 5 + k % 2),))}


class WallReissueLivenessTests(unittest.TestCase):
    def episode(self, cc, t):
        """One park at WALL_CELL; returns (re-issued?, t)."""
        cc.process(at_wall(0, PARK), now=t)
        self.assertTrue(cc.recovering)
        for k in range(1, 60):
            t += 0.05
            r = cc.process(at_wall(k), now=t)
            if r.plan is not None:
                return True, t
        return False, t

    def test_same_cell_park_after_moving_away_is_reissued_again(self):
        if not hasattr(ContinuousController, "MAX_WALL_REISSUES"):
            self.skipTest("runtime has no wall-stop re-issue (pre-REQ-CORE-1 tree)")
        cc = ContinuousController(StubMaze, settle_seconds=0.2)
        t = 0.0
        outcomes = []
        for ep in range(cc.MAX_WALL_REISSUES + 1):
            ok, t = self.episode(cc, t)
            outcomes.append(ok)
            # visible movement away from the cell between independent parks
            for k in range(6):
                t += 0.05
                r = cc.process(away(k), now=t)
            self.assertFalse(cc.recovering)
        self.assertEqual(outcomes, [True] * (cc.MAX_WALL_REISSUES + 1),
                         f"re-issue per independent park episode at the same cell: {outcomes}")


if __name__ == "__main__":
    unittest.main()
