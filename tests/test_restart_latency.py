"""Restart latency: after the end-screen gate re-arms, steering resumes on the
next captured frame without a second round reset or settle wait.

Pure test: real RestartAutomation, ContinuousController and Maze Controller,
with a fake button detector and a fake tracker. No Qt, OCR or native input.
"""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from arena_bot.controller import Controller
from arena_bot.dispatch import should_send
from arena_bot.maze import MazeObservation, MazeState
from arena_bot.native import Rect
from arena_bot.restart import RestartAutomation
from arena_bot.runtime import ContinuousController

ROI = (100, 100, 300, 300)
# A parked player beside a pellet; one distant flame alternates so the board is
# alive (no "Board stopped moving") but the player never moves on its own.
BOARD = [MazeState(9, 9, (1, 1), pellets=frozenset({(2, 1), (3, 1)}), enemies=frozenset({enemy}))
         for enemy in ((7, 7), (7, 6))]


class Tracker:
    """Returns the frame's state; records every observation timestamp."""
    def __init__(self, log):self.log = log
    def observe(self, frame, timestamp=None):
        self.log.append(timestamp)
        if frame == 'dialog':
            return MazeObservation(None, 'board covered by a dialog')
        return MazeObservation(frame, 'ok' if frame is not None else 'player not found')
    def reset(self):pass


class IO:
    def __init__(self):self.clicks = [];self.taps = []
    def displays(self):return [Rect(0, 0, 800, 600)]
    def capture(self, bounds, native=False):return np.zeros((bounds[3], bounds[2], 3), np.uint8)
    def frontmost(self):return True
    def emergency_pressed(self):return False
    def release_all(self):pass
    def click(self, x, y):self.clicks.append((x, y));return True


class Harness:
    """Mirrors app.py's loop order: process(frame), restart.tick, then dispatch."""
    def __init__(self, button_until):
        self.observed = []
        self.trackers = []
        def factory():
            tracker = Tracker(self.observed);self.trackers.append(tracker)
            return Controller(None, kind='maze', tracker=tracker, input_delay_ms=120,
                              transient_grace_ms=200, max_missed_steps=2)
        self.ctrl = ContinuousController(factory)
        self.ctrl.suspend('Finding a clear board', now=0)
        self.io = IO()
        self.button_until = button_until
        self.restart = RestartAutomation(detector=self._detect, poll_seconds=.3)
        self.now = 0.
        self.log = []
        self.frames = 0

    def _detect(self, frame, **kw):
        return NS(center=(50, 50), text='Începe din nou') if self.now < self.button_until else None

    def step(self, frame=None, dt=.05):
        self.now = round(self.now + dt, 3)
        self.frames += 1
        frame = BOARD[self.frames % 2] if frame is None else frame
        result = self.ctrl.process(frame, now=self.now)
        update = self.restart.tick(self.io, self.ctrl, ROI, now=self.now)
        gate = self.restart.gate
        dialog = gate.awaiting or gate.visible
        sent = None
        if not update.block_inputs and should_send(self.ctrl, result):
            sent = result.plan.direction
            self.io.taps.append((self.now, sent))
            self.ctrl.command_sent(sent, now=self.now)
        self.log.append(NS(now=self.now, result=result, update=update, dialog=dialog, sent=sent,
                           recovering=self.ctrl.recovering, active=self.ctrl.active))
        return self.log[-1]

    def run_until_ready(self, limit=200):
        for _ in range(limit):
            entry = self.step()
            if 'New round' in entry.update.message:
                return entry
        raise AssertionError('gate never re-armed')


class RestartLatencyRegression(unittest.TestCase):
    def test_parked_maze_steers_on_next_frame_after_ready_without_reset(self):
        h = Harness(button_until=.4)
        ready = h.run_until_ready()
        self.assertEqual(len(h.io.clicks), 1)
        # The board was reacquired (and its first plan withheld) before ready.
        self.assertFalse(ready.recovering)
        self.assertTrue(any(e.result.plan is not None and e.dialog for e in h.log))
        active, tracker = h.ctrl.active, h.ctrl.active.tracker
        trackers_before = len(h.trackers)

        nxt = h.step()
        self.assertIsNotNone(nxt.sent, nxt.result.reason)
        self.assertTrue(nxt.result.reason.startswith('Fresh round plan'), nxt.result.reason)
        self.assertLess(nxt.now - ready.now, .75)
        # Same controller, same tracker: no second new_round, no settle wait.
        self.assertIs(h.ctrl.active, active)
        self.assertIs(h.ctrl.active.tracker, tracker)
        self.assertEqual(len(h.trackers), trackers_before)
        self.assertFalse(nxt.recovering)
        self.assertEqual(h.ctrl.recoveries, 2)   # initial search + the click's new_round only
        # Never an arrow while a button is visible or a new round is awaited.
        for entry in h.log:
            if entry.dialog:
                self.assertIsNone(entry.sent, entry)
        self.assertEqual([t for t, _ in h.io.taps], [nxt.now])
        # Every captured timestamp reached the tracker exactly once.
        self.assertEqual(len(h.observed), len(set(h.observed)))
        # The request is one-shot: the parked board does not repeat the key.
        later = h.step()
        self.assertIsNone(later.sent)

    def test_without_fresh_plan_request_parked_maze_stays_silent(self):
        # Documents why the request is needed: withheld decisions mean a parked
        # player whose plan is unchanged never yields another one by itself.
        h = Harness(button_until=.4)
        h.ctrl.request_fresh_plan = lambda: None
        h.run_until_ready()
        for _ in range(10):
            self.assertIsNone(h.step().sent)

    def test_dialog_covering_board_after_ready_cancels_request_and_blocks(self):
        h = Harness(button_until=.4)
        h.run_until_ready()
        self.assertTrue(h.ctrl.fresh_plan_requested)
        h.button_until = 99.
        h.restart.next_scan = 0              # scan on the very next tick
        entry = h.step(frame='dialog')
        self.assertTrue(h.ctrl.recovering)
        self.assertFalse(h.ctrl.fresh_plan_requested)
        self.assertTrue(entry.update.block_inputs)
        self.assertIsNone(entry.sent)
        # Board visible behind the button: recovery may resume, arrows may not.
        for _ in range(20):
            entry = h.step()
            self.assertTrue(entry.dialog)
            self.assertIsNone(entry.sent)
        self.assertFalse(h.ctrl.fresh_plan_requested)

    def test_request_waits_for_recognized_frame_and_never_observes_twice(self):
        h = Harness(button_until=.4)
        h.run_until_ready()
        with patch.object(h.ctrl.active, 'replan_current', wraps=h.ctrl.active.replan_current) as replan:
            # An unrecognized frame within the sprite grace keeps the request.
            h.now = round(h.now + .05, 3)
            result = h.ctrl.process(None, now=h.now)
            self.assertFalse(result.stop);self.assertIsNone(result.plan)
            self.assertTrue(h.ctrl.fresh_plan_requested)
            replan.assert_not_called()
            entry = h.step()
            replan.assert_called_once()
        self.assertIsNotNone(entry.sent)
        self.assertFalse(h.ctrl.fresh_plan_requested)
        self.assertEqual(len(h.observed), len(set(h.observed)))

    def test_moving_player_plan_is_used_directly_without_replan(self):
        h = Harness(button_until=.4)
        h.run_until_ready()
        moved = MazeState(9, 9, (2, 1), pellets=frozenset({(3, 1)}), enemies=frozenset({(7, 7)}))
        with patch.object(h.ctrl.active, 'replan_current', wraps=h.ctrl.active.replan_current) as replan:
            entry = h.step(frame=moved)
        replan.assert_not_called()
        self.assertIsNotNone(entry.result.plan)
        self.assertFalse(h.ctrl.fresh_plan_requested)


if __name__ == '__main__':
    unittest.main()
