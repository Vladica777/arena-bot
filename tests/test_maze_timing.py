"""Deterministic simulated-lag tests for arena_bot.maze_timing (no OS input, no real game)."""
import unittest

from arena_bot.maze import MazeState
from arena_bot.maze_timing import MazeInputTiming
from arena_bot.model import Direction

R, D, L, U = Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP


def parse(rows):
    walls = frozenset((x, y) for y, row in enumerate(rows) for x, ch in enumerate(row) if ch == "#")
    return len(rows[0]), len(rows), walls


ROOM = ["#" * 12] + ["#" + "." * 10 + "#" for _ in range(10)] + ["#" * 12]
CORRIDOR = ["#" * 10, "#........#", "#" * 10]
LONG = ["#" * 42, "#" + "." * 40 + "#", "#" * 42]


class PacSim:
    """Pac-Man-like player on an integer-ms clock with a known input lag.

    Ticks at k*tick_ms. A key sent at t is received at tick t//tick+1 and
    becomes the desired direction ``lag`` ticks later; the desired direction
    is taken at the first tick where it is open (buffering). The player stops
    at walls. Frames show the state after the latest tick <= frame time.
    """

    def __init__(self, rows, player, heading, tick_ms=100, lag=0, enemies=(), pellets=()):
        self.w, self.h, self.walls = parse(rows)
        self.player, self.heading, self.tick, self.lag = player, heading, tick_ms, lag
        self.enemies, self.pellets = frozenset(enemies), frozenset(pellets)
        self.done, self.queue, self.desired = 0, [], None

    def send(self, d, t):
        self.queue.append((t // self.tick + 1 + self.lag, d))

    def _open(self, c):
        return c not in self.walls

    def state(self, t):
        while (self.done + 1) * self.tick <= t:
            self.done += 1
            for q in [q for q in self.queue if q[0] == self.done]:
                self.queue.remove(q)
                self.desired = q[1]
            if self.desired is not None:
                dx, dy = self.desired.delta
                if self._open((self.player[0] + dx, self.player[1] + dy)):
                    self.heading, self.desired = self.desired, None
            if self.heading is not None:
                dx, dy = self.heading.delta
                nxt = (self.player[0] + dx, self.player[1] + dy)
                if self._open(nxt):
                    self.player = nxt
        return MazeState(self.w, self.h, self.player, self.pellets, self.walls, self.enemies,
                         self.heading or R, False, t / 1000)


def drive(timing, sim, t0, t1, frame_ms=10):
    st = None
    for t in range(t0, t1 + 1, frame_ms):
        st = sim.state(t)
        timing.observe(st, t / 1000)
    return st


def moving(rows, cells, times, enemies=(), pellets=()):
    """MazeStates for a fixed sequence of player cells and timestamps."""
    w, h, walls = parse(rows)
    return [MazeState(w, h, c, frozenset(pellets), walls, frozenset(enemies), R, False, t)
            for c, t in zip(cells, times)]


class TestMazeTiming(unittest.TestCase):
    def test_first_frame_unknown(self):
        timing = MazeInputTiming()
        sim = PacSim(ROOM, (3, 5), None)   # stationary until the first key
        st = drive(timing, sim, 0, 0)
        self.assertIsNone(timing.tick_ms)
        self.assertEqual(timing.delay_ms, 230)
        self.assertEqual(timing.horizon, 0)
        self.assertEqual(timing.forecast(st), st)
        # Heading unknown: the first key is tracked even though state.direction == RIGHT.
        self.assertTrue(timing.command_sent(R, st, 0.0))
        sim.send(R, 0)
        drive(timing, sim, 10, 300)
        self.assertFalse(timing.pending)
        self.assertEqual(timing.acknowledged, 1)
        self.assertEqual(timing.delay_samples, ())
        self.assertAlmostEqual(timing.raw_delay_samples[0],100.0)
        self.assertEqual(timing.delay_ms,230) # initial heading was not observable
        self.assertEqual(timing.heading, R)

    def test_unknown_heading_coasting_ack_does_not_reduce_latency_seed(self):
        timing=MazeInputTiming(initial_delay_ms=230)
        states=moving(ROOM,[(2,3),(3,3)],[0,.05])
        timing.observe(states[0],0)
        self.assertTrue(timing.command_sent(R,states[0],0))
        timing.observe(states[1],.05)
        self.assertFalse(timing.pending)
        self.assertEqual(timing.acknowledged,1)
        self.assertFalse(timing.last_ack_clean)
        self.assertEqual(timing.delay_samples,())
        self.assertEqual(timing.delay_ms,230)

    def test_lag_0_1_2_ticks(self):
        for lag in (0, 1, 2):
            with self.subTest(lag=lag):
                timing = MazeInputTiming()
                sim = PacSim(ROOM, (1, 3), R, lag=lag)
                st = drive(timing, sim, 0, 310)
                self.assertAlmostEqual(timing.tick_ms, 100.0)
                self.assertTrue(timing.command_sent(D, st, 0.310))
                self.assertFalse(timing.command_sent(U, st, 0.320))   # no overlapping turns
                sim.send(D, 310)
                drive(timing, sim, 320, 900)
                self.assertFalse(timing.pending)
                self.assertTrue(timing.last_ack_clean)
                self.assertEqual(len(timing.delay_samples), 1)
                self.assertAlmostEqual(timing.delay_samples[0], 90.0 + 100 * lag)
                self.assertEqual(timing.horizon, lag)
                self.assertEqual(timing.heading, D)

    def test_noop_same_heading_not_pending(self):
        timing = MazeInputTiming()
        st = drive(timing, PacSim(ROOM, (1, 3), R), 0, 300)
        self.assertFalse(timing.command_sent(R, st, 0.3))
        self.assertFalse(timing.pending)

    def test_reverse_allowed(self):
        timing = MazeInputTiming()
        sim = PacSim(LONG, (2, 1), R, lag=1)
        st = drive(timing, sim, 0, 410)
        self.assertTrue(timing.command_sent(L, st, 0.410))
        sim.send(L, 410)
        drive(timing, sim, 420, 900)
        self.assertFalse(timing.pending)
        self.assertEqual(timing.heading, L)
        self.assertTrue(timing.last_ack_clean)
        self.assertEqual(len(timing.delay_samples), 1)   # reversal back onto the send cell
        self.assertAlmostEqual(timing.delay_samples[0], 190.0)

    def test_stop_at_wall_forecast_and_tick(self):
        timing = MazeInputTiming(initial_delay_ms=550)
        sim = PacSim(CORRIDOR, (1, 1), R, pellets={(6, 1), (7, 1)})
        st = drive(timing, sim, 0, 300)            # at (4,1), horizon 5
        self.assertEqual(timing.horizon, 5)
        fc = timing.forecast(st)
        self.assertEqual(fc.player, (8, 1))        # stops before the wall at (9,1)
        self.assertNotIn((7, 1), fc.pellets)       # eaten on the way
        self.assertIn("stopped at wall", timing.last_forecast_reason)
        # Run into the wall and stand there for ~1 s, then reverse.
        st = drive(timing, sim, 310, 1500)
        self.assertEqual(st.player, (8, 1))
        self.assertEqual(timing.forecast(st).player, (8, 1))
        self.assertTrue(timing.command_sent(L, st, 1.5))
        sim.send(L, 1500)
        drive(timing, sim, 1510, 2000)
        self.assertFalse(timing.pending)
        self.assertAlmostEqual(timing.tick_ms, 100.0)   # the stop did not count as a tick
        self.assertTrue(timing.last_ack_clean)

    def test_buffered_turn_not_used_as_delay(self):
        # Corridor turn down only at x=6; key sent at x=2 waits for the junction.
        rows = ["#" * 10, "#........#", "######.###", "######.###", "#" * 10]
        timing = MazeInputTiming()
        sim = PacSim(rows, (1, 1), R)
        st = drive(timing, sim, 0, 110)
        self.assertTrue(timing.command_sent(D, st, 0.110))
        sim.send(D, 110)
        drive(timing, sim, 120, 900)
        self.assertFalse(timing.pending)
        self.assertFalse(timing.last_ack_clean)
        self.assertEqual(timing.delay_samples, ())
        self.assertEqual(len(timing.raw_delay_samples), 1)
        self.assertEqual(timing.delay_ms, 230)

    def test_skipped_frames(self):
        timing = MazeInputTiming()
        sim = PacSim(LONG, (1, 1), R)
        drive(timing, sim, 0, 2750, frame_ms=250)
        self.assertLess(abs(timing.tick_ms - 100.0), 10.0)
        # Turn acknowledged across skipped frames, but not trusted as a delay sample.
        timing = MazeInputTiming()
        sim = PacSim(ROOM, (1, 2), R)
        st = drive(timing, sim, 0, 250, frame_ms=250)
        self.assertTrue(timing.command_sent(D, st, 0.25))
        sim.send(D, 250)
        drive(timing, sim, 500, 1000, frame_ms=250)
        self.assertFalse(timing.pending)
        self.assertEqual(timing.heading, D)
        self.assertEqual(timing.delay_samples, ())

    def test_enemy_forecast(self):
        timing = MazeInputTiming(initial_delay_ms=350)
        cells = [(1, 1), (2, 1), (3, 1)]
        for st in moving(LONG, cells, [0.0, 0.1, 0.2]):
            timing.observe(st, st.timestamp)
        self.assertEqual(timing.horizon, 3)
        near = moving(LONG, [(3, 1)], [0.2], enemies={(9, 1)})[0]
        self.assertIsNone(timing.forecast(near))           # meet at (6,1) after 3 ticks
        self.assertIn("enemy", timing.last_forecast_reason)
        far = moving(LONG, [(3, 1)], [0.2], enemies={(11, 1)})[0]
        fc = timing.forecast(far)
        self.assertEqual(fc.player, (6, 1))
        self.assertEqual(fc.enemies, frozenset((x, 1) for x in range(9, 14)))  # radius-2 blob only
        # Open room: blob stays a small diamond, not the whole maze.
        timing2 = MazeInputTiming(initial_delay_ms=350)
        for st in moving(ROOM, [(1, 1), (2, 1), (3, 1)], [0.0, 0.1, 0.2]):
            timing2.observe(st, st.timestamp)
        room = moving(ROOM, [(3, 1)], [0.2], enemies={(6, 7)})[0]
        self.assertLessEqual(len(timing2.forecast(room).enemies), 13)

    def test_timeout_and_clear(self):
        timing = MazeInputTiming()
        st = drive(timing, PacSim(ROOM, (1, 3), R), 0, 300)   # tick 100, delay 230
        self.assertTrue(timing.command_sent(D, st, 0.0))
        self.assertFalse(timing.timed_out(0.98))
        self.assertTrue(timing.timed_out(1.0))                # 3*230 + 3*100 = 990 ms
        with self.assertRaises(RuntimeError):
            timing.forecast(st)
        timing.clear_pending()
        self.assertFalse(timing.pending)
        self.assertFalse(timing.timed_out(5.0))

    def test_map_change_resets_pending_and_tick(self):
        timing = MazeInputTiming()
        st = drive(timing, PacSim(ROOM, (1, 3), R), 0, 300)
        timing.command_sent(D, st, 0.3)
        other = drive(timing, PacSim(LONG, (5, 1), R), 310, 310)
        self.assertFalse(timing.pending)
        self.assertIsNone(timing.tick_ms)
        self.assertIsNone(timing.heading)
        self.assertEqual(timing.map_resets, 1)
        self.assertEqual(timing.forecast(other), other)          # horizon 0 after reset


if __name__ == "__main__":
    unittest.main()
