"""Deterministic simulated-lag tests for arena_bot.timing (no OS input, no real game)."""
import math
import unittest

from arena_bot.model import Direction, GameState
from arena_bot.planner import choose_move
from arena_bot.timing import InputTiming

R, D, L, U = Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP


class LagSim:
    """Grid snake with integer-ms clock and a known input lag.

    Ticks happen at k*tick_ms (k >= 1). A key sent at time t is received at
    the first tick strictly after t + latency_ms and applied ``lag_ticks``
    ticks later. Frames show the state after the latest tick <= frame time.
    No collision handling: tests keep the snake on a safe course.
    """

    def __init__(self, tick_ms=100, lag_ticks=0, latency_ms=0, width=20, height=20,
                 snake=tuple((9 - i, 5) for i in range(8)), heading=R, wrap=True):
        self.tick_ms, self.lag, self.latency = tick_ms, lag_ticks, latency_ms
        self.width, self.height, self.wrap = width, height, wrap
        self.snake, self.heading = tuple(snake), heading
        self.ticks_done = 0
        self.queue = []          # (apply_tick, direction)
        self.turn_cells = []     # head cell where each applied turn started

    def send(self, direction, t_ms):
        received = (t_ms + self.latency) // self.tick_ms + 1
        self.queue.append((received + self.lag, direction))

    def run_to(self, t_ms):
        while (self.ticks_done + 1) * self.tick_ms <= t_ms:
            self.ticks_done += 1
            for k, d in [q for q in self.queue if q[0] == self.ticks_done]:
                self.queue.remove((k, d))
                if d not in (self.heading, self.heading.opposite):
                    self.turn_cells.append(self.snake[0])
                    self.heading = d
            dx, dy = self.heading.delta
            x, y = self.snake[0][0] + dx, self.snake[0][1] + dy
            if self.wrap:
                x, y = x % self.width, y % self.height
            self.snake = ((x, y),) + self.snake[:-1]
        return self.state(t_ms)

    def state(self, t_ms):
        return GameState(self.width, self.height, self.snake, direction=self.heading,
                         wrap=self.wrap, timestamp=t_ms / 1000)


def drive(sim, timing, duration_ms, frame_ms=17, cells_between_turns=3, drop=lambda i: False):
    """Bot loop: observe every (non-dropped) frame; when nothing is pending and the
    snake has moved a few cells, send one zigzag turn. Returns sent-turn records."""
    sent = []
    moved_since = 0
    last_head = None
    turn = D
    i = 0
    t = 0
    while t <= duration_ms:
        state = sim.run_to(t)
        if not drop(i):
            timing.observe(state, t / 1000)
            if last_head is not None and state.snake[0] != last_head:
                moved_since += 1
            last_head = state.snake[0]
            if not timing.pending and moved_since >= cells_between_turns:
                forecast = timing.forecast(state)
                if timing.command_sent(turn, state, t / 1000):
                    sim.send(turn, t)
                    sent.append({"t": t, "forecast": forecast, "horizon": timing.horizon})
                    turn = R if turn == D else D
                    moved_since = 0
        i += 1
        t += frame_ms
    return sent


def line(cells, direction=R, **kw):
    return GameState(kw.pop("width", 10), kw.pop("height", 10), tuple(cells), direction=direction, **kw)


class KnownLagTests(unittest.TestCase):
    def test_lag_0_to_3_ticks_recovered_and_forecast_hits_turn_cell(self):
        tick, frame = 100, 17
        for lag in range(4):
            with self.subTest(lag=lag):
                sim = LagSim(tick_ms=tick, lag_ticks=lag)
                timing = InputTiming()
                sent = drive(sim, timing, 12000, frame_ms=frame)
                self.assertGreaterEqual(timing.acknowledged, 8)
                self.assertAlmostEqual(timing.tick_ms, tick, delta=frame)
                for s in timing.delay_samples:
                    self.assertGreater(s, lag * tick)
                    self.assertLessEqual(s, (lag + 1) * tick + frame + 1e-6)
                self.assertEqual(set(timing.cell_lag_samples), {lag})
                self.assertEqual(timing.horizon, lag)
                # The bot sends right after seeing movement, i.e. early in the tick, so the
                # ms-based estimate floor(delay/tick) is biased up to one cell high.
                self.assertIn(math.floor(timing.delay_ms / timing.tick_ms), (lag, lag + 1))
                self.assertIn(timing.ms_horizon, (lag, lag + 1))
                # Once estimates settled, the forecast head is exactly where the turn happened.
                settled = [(s, c) for s, c in zip(sent, sim.turn_cells) if s["horizon"] == lag][-4:]
                self.assertTrue(settled)
                for s, cell in settled:
                    self.assertEqual(s["forecast"].snake[0], cell)

    def test_unknown_delay_is_zero_until_first_ack(self):
        sim = LagSim(lag_ticks=2)
        timing = InputTiming()
        self.assertEqual(timing.delay_ms, 0)
        self.assertIsNone(timing.tick_ms)
        st = sim.run_to(0)
        timing.observe(st, 0)
        self.assertIs(timing.forecast(st), st)  # no tick yet -> horizon 0
        for t in range(100, 501, 100):
            timing.observe(sim.run_to(t), t / 1000)
        self.assertEqual(timing.horizon, 0)  # tick known, delay still 0
        self.assertEqual(timing.delay_ms, 0)

    def test_initial_delay_used_only_until_measured(self):
        timing = InputTiming(initial_delay_ms=500)
        self.assertEqual(timing.delay_ms, 500)
        sim = LagSim(lag_ticks=0)
        drive(sim, timing, 3000)
        self.assertGreater(timing.acknowledged, 0)
        self.assertLess(timing.delay_ms, 150)

    def test_slow_and_fast_games_same_lag_in_ticks(self):
        for tick in (60, 250):
            with self.subTest(tick=tick):
                timing = InputTiming()
                drive(LagSim(tick_ms=tick, lag_ticks=2), timing, tick * 120, frame_ms=13)
                self.assertAlmostEqual(timing.tick_ms, tick, delta=13)
                self.assertEqual(timing.horizon, 2)
                self.assertGreater(timing.delay_ms, 2 * tick)

    def test_short_snake_falls_back_to_ms_horizon(self):
        # A 3-cell snake cannot show a 3-cell lag in its body: no cell-lag samples,
        # so the horizon comes from floor(delay/tick), which may read one high.
        sim = LagSim(tick_ms=100, lag_ticks=3, snake=((5, 5), (4, 5), (3, 5)))
        timing = InputTiming()
        drive(sim, timing, 8000)
        self.assertGreater(timing.acknowledged, 3)
        self.assertEqual(timing.cell_lag_samples, ())
        self.assertEqual(timing.horizon, timing.ms_horizon)
        self.assertIn(timing.horizon, (3, 4))

    def test_sub_tick_latency_phase_error_is_at_most_one_cell(self):
        # 40 ms of extra latency on a 100 ms tick: depending on phase, the turn
        # lands after L or L+1 cells. Forecast cannot know which: documented limit.
        sim = LagSim(tick_ms=100, lag_ticks=1, latency_ms=40)
        timing = InputTiming()
        sent = drive(sim, timing, 15000, frame_ms=17)
        self.assertEqual(set(timing.cell_lag_samples) - {1, 2}, set())
        errors = []
        for s, cell in zip(sent, sim.turn_cells):
            if not timing.cell_lag_samples or s["forecast"] is None:
                continue
            fx, fy = s["forecast"].snake[0]
            dx, dy = abs(fx - cell[0]), abs(fy - cell[1])
            errors.append(min(dx, 20 - dx) + min(dy, 20 - dy))
        self.assertTrue(errors)
        self.assertLessEqual(max(errors), 1)


class AcknowledgementTests(unittest.TestCase):
    def test_ack_requires_actual_head_movement_in_new_direction(self):
        timing = InputTiming()
        s0 = line([(5, 5), (4, 5), (3, 5)])
        timing.observe(s0, 0.0)
        self.assertTrue(timing.command_sent(D, s0, 0.0))
        self.assertTrue(timing.pending)
        # Vision claims DOWN but head has not moved: not an acknowledgement.
        timing.observe(line([(5, 5), (4, 5), (3, 5)], direction=D), 0.05)
        self.assertTrue(timing.pending)
        # Moved, but still in the old direction (lag).
        timing.observe(line([(6, 5), (5, 5), (4, 5)]), 0.10)
        self.assertTrue(timing.pending)
        timing.observe(line([(6, 6), (6, 5), (5, 5)], direction=D), 0.20)
        self.assertFalse(timing.pending)
        self.assertAlmostEqual(timing.delay_ms, 200)
        self.assertEqual(timing.last_ack_window_ms, (100.0, 200.0))

    def test_noop_reverse_and_while_pending_are_not_tracked(self):
        timing = InputTiming()
        s0 = line([(5, 5), (4, 5), (3, 5)])
        timing.observe(s0, 0)
        self.assertFalse(timing.command_sent(R, s0, 0))  # same heading
        self.assertFalse(timing.command_sent(L, s0, 0))  # reversal
        self.assertFalse(timing.pending)
        self.assertTrue(timing.command_sent(U, s0, 0))
        self.assertFalse(timing.command_sent(D, s0, 0.01))  # pending: not replaced
        self.assertEqual(timing.pending_direction, U)

    def test_heading_comes_from_neck_not_stale_direction_field(self):
        timing = InputTiming()
        s0 = line([(5, 5), (5, 4), (5, 3)], direction=R)  # body says moving DOWN
        self.assertFalse(timing.command_sent(D, s0, 0))
        self.assertTrue(timing.command_sent(R, s0, 0))

    def test_ack_across_missing_frames(self):
        timing = InputTiming()
        s0 = line([(5, 5), (4, 5), (3, 5)])
        timing.observe(s0, 0.0)
        timing.observe(line([(6, 5), (5, 5), (4, 5)]), 0.1)
        timing.command_sent(D, line([(6, 5), (5, 5), (4, 5)]), 0.12)
        # Three ticks later in one jump: right, down, down.
        timing.observe(line([(7, 7), (7, 6), (7, 5)], direction=D), 0.4)
        self.assertFalse(timing.pending)
        self.assertAlmostEqual(timing.tick_ms, 100, places=6)

    def test_ack_across_wrap_edge(self):
        timing = InputTiming()
        s0 = line([(9, 5), (8, 5), (7, 5)], wrap=True)
        timing.observe(s0, 0.0)
        timing.command_sent(U, s0, 0.0)
        timing.observe(line([(0, 5), (9, 5), (8, 5)], wrap=True), 0.1)
        self.assertTrue(timing.pending)
        timing.observe(line([(0, 4), (0, 5), (9, 5)], direction=U, wrap=True), 0.2)
        self.assertFalse(timing.pending)
        self.assertAlmostEqual(timing.tick_ms, 100, places=6)

    def test_heavy_frame_drops_keep_estimates(self):
        timing = InputTiming()
        snake = tuple((9 - i, 5) for i in range(8))  # long enough to locate the old head
        sim = LagSim(tick_ms=100, lag_ticks=2, snake=snake)
        drive(sim, timing, 20000, frame_ms=17, drop=lambda i: i % 4 != 0)  # keep 1 of 4
        self.assertGreaterEqual(timing.acknowledged, 5)
        self.assertAlmostEqual(timing.tick_ms, 100, delta=20)
        self.assertEqual(timing.horizon, 2)

    def test_tick_estimate_adapts_slow_to_fast(self):
        timing = InputTiming(window=5)
        x, t = 0, 0.0
        for _ in range(10):
            timing.observe(line([(x % 10, 5)], wrap=True), t)
            x, t = x + 1, t + 0.2
        self.assertAlmostEqual(timing.tick_ms, 200, places=6)
        for _ in range(5):  # first of these closes a 200 ms interval
            timing.observe(line([(x % 10, 5)], wrap=True), t)
            x, t = x + 1, t + 0.08
        self.assertAlmostEqual(timing.tick_ms, (200 + 4 * 80) / 5, places=6)
        timing.observe(line([(x % 10, 5)], wrap=True), t)
        self.assertAlmostEqual(timing.tick_ms, 80, places=6)  # window of 5 fully turned over

    def test_pause_interval_is_ignored(self):
        timing = InputTiming()
        timing.observe(line([(1, 5)]), 0.0)
        timing.observe(line([(2, 5)]), 0.1)  # first movement: no interval yet
        timing.observe(line([(3, 5)]), 0.2)
        timing.observe(line([(4, 5)]), 5.2)  # 5 s pause: discarded
        self.assertAlmostEqual(timing.tick_ms, 100, places=6)


class TimeoutTests(unittest.TestCase):
    def test_floor_of_point_eight_seconds_without_estimates(self):
        timing = InputTiming()
        s0 = line([(5, 5), (4, 5)])
        timing.observe(s0, 10.0)
        timing.command_sent(D, s0, 10.0)
        self.assertFalse(timing.timed_out(10.79))
        self.assertTrue(timing.timed_out(10.81))
        timing.clear_pending()
        self.assertFalse(timing.timed_out(99))

    def test_scaled_timeout_with_estimates(self):
        timing = InputTiming(initial_delay_ms=300)
        x = 0
        for i in range(5):
            timing.observe(line([(x + i, 5), (x + i - 1, 5)], width=20), i * 0.1)
        self.assertAlmostEqual(timing.tick_ms, 100, places=6)
        s = line([(4, 5), (3, 5)], width=20)
        timing.command_sent(D, s, 1.0)
        # max(0.8, 3*0.3 + 3*0.1) = 1.2 s
        self.assertFalse(timing.timed_out(2.19))
        self.assertTrue(timing.timed_out(2.21))

    def test_no_pending_never_times_out(self):
        self.assertFalse(InputTiming().timed_out(1e9))


class ForecastTests(unittest.TestCase):
    def timing_with(self, delay_ms, tick_ms=100, **kw):
        timing = InputTiming(initial_delay_ms=delay_ms, **kw)
        for i in range(4):
            timing.observe(line([(i, 0)], width=50, height=50), i * tick_ms / 1000)
        self.assertAlmostEqual(timing.tick_ms, tick_ms, places=6)
        return timing

    def test_horizon_is_floor_and_capped_at_eight(self):
        self.assertEqual(self.timing_with(250).horizon, 2)
        self.assertEqual(self.timing_with(99).horizon, 0)
        self.assertEqual(self.timing_with(5000).horizon, 8)
        self.assertEqual(self.timing_with(5000, max_horizon=3).horizon, 3)

    def test_straight_advance_moves_tail(self):
        timing = self.timing_with(300)
        s = line([(3, 5), (2, 5), (1, 5)], timestamp=1.0)
        f = timing.forecast(s)
        self.assertEqual(f.snake, ((6, 5), (5, 5), (4, 5)))
        self.assertEqual(f.direction, R)
        self.assertAlmostEqual(f.timestamp, 1.3)

    def test_wall_inside_horizon_returns_none(self):
        timing = self.timing_with(300)
        self.assertIsNone(timing.forecast(line([(7, 5), (6, 5)])))   # needs x=10: wall
        self.assertIsNotNone(timing.forecast(line([(6, 5), (5, 5)])))  # reaches x=9

    def test_wrap_instead_of_wall(self):
        timing = self.timing_with(300)
        f = timing.forecast(line([(8, 5), (7, 5)], wrap=True))
        self.assertEqual(f.snake, ((1, 5), (0, 5)))

    def test_obstacle_and_self_collision(self):
        timing = self.timing_with(300)
        self.assertIsNone(timing.forecast(line([(3, 5), (2, 5)], obstacles=frozenset({(5, 5)}))))
        # Body loop ahead of the head: (5,5) is still occupied two ticks later.
        body = [(3, 5), (2, 5), (2, 4), (3, 4), (4, 4), (5, 4), (5, 5), (5, 6), (4, 6), (3, 6)]
        self.assertIsNone(timing.forecast(line(body)))
        # A shorter horizon stops before the body segment.
        self.assertEqual(self.timing_with(100).forecast(line(body)).snake[0], (4, 5))

    def test_moving_into_vacating_tail_is_allowed(self):
        timing = self.timing_with(100)  # horizon 1
        body = ((1, 0), (0, 0), (0, 1), (1, 1), (2, 1), (2, 0))  # heading RIGHT into own tail
        f = timing.forecast(GameState(10, 10, body, direction=R))
        self.assertIsNotNone(f)
        self.assertEqual(f.snake, ((2, 0), (1, 0), (0, 0), (0, 1), (1, 1), (2, 1)))

    def test_growth_inside_horizon(self):
        timing = self.timing_with(300)
        s = line([(2, 5), (1, 5), (0, 5)], food=frozenset({(3, 5), (8, 8)}))
        f = timing.forecast(s)
        self.assertEqual(f.snake, ((5, 5), (4, 5), (3, 5), (2, 5)))
        self.assertEqual(f.food, frozenset({(8, 8)}))
        self.assertEqual(timing.forecast_pending_growth, 0)
        timing2 = self.timing_with(100, growth=3)  # horizon 1, growth still pending afterwards
        f2 = timing2.forecast(s)
        self.assertEqual(f2.snake, ((3, 5), (2, 5), (1, 5), (0, 5)))
        self.assertEqual(timing2.forecast_pending_growth, 2)

    def test_forecast_while_pending_raises(self):
        timing = self.timing_with(300)
        s = line([(3, 5), (2, 5)])
        timing.command_sent(D, s, 1.0)
        with self.assertRaises(RuntimeError):
            timing.forecast(s)

    def test_forecast_feeds_real_planner_without_reversal(self):
        # Root plans on the forecast; the real planner keeps forbidding reversal.
        timing = self.timing_with(200)
        s = line([(3, 5), (2, 5), (1, 5)], food=frozenset({(0, 0)}))
        f = timing.forecast(s)
        plan = choose_move(f)
        self.assertIsNotNone(plan.direction)
        self.assertNotEqual(plan.direction, f.direction.opposite)


class ResetTests(unittest.TestCase):
    def test_reset_clears_everything(self):
        timing = InputTiming(initial_delay_ms=120)
        drive(LagSim(lag_ticks=1), timing, 3000)
        s = line([(5, 5), (4, 5)])
        timing.command_sent(D, s, 99)
        timing.reset()
        self.assertFalse(timing.pending)
        self.assertIsNone(timing.tick_ms)
        self.assertEqual(timing.delay_ms, 120)
        self.assertEqual(timing.delay_samples, ())
        self.assertEqual(timing.acknowledged, 0)


if __name__ == "__main__":
    unittest.main()
