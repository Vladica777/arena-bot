import unittest
from types import SimpleNamespace as NS
from arena_bot.dispatch import should_send
from arena_bot.model import Direction,Plan

class DispatchTests(unittest.TestCase):
    def controller(self,tick=180):
        return NS(state=NS(direction=Direction.RIGHT),timing=NS(tick_ms=tick))
    def decision(self,d=Direction.RIGHT,stop=False,retry=False):
        return NS(plan=Plan(d),stop=stop,retry=retry)
    def test_same_heading_is_not_queued_after_timing_is_known(self):
        self.assertFalse(should_send(self.controller(),self.decision()))
    def test_initial_forward_input_is_sent(self):
        self.assertTrue(should_send(self.controller(None),self.decision()))
    def test_turn_and_explicit_recovery_are_sent(self):
        self.assertTrue(should_send(self.controller(),self.decision(Direction.UP)))
        self.assertTrue(should_send(self.controller(),self.decision(retry=True)))
    def test_stopped_or_unknown_state_never_dispatches(self):
        self.assertFalse(should_send(self.controller(),self.decision(Direction.UP,stop=True)))
        ctrl=self.controller();ctrl.state=None
        self.assertFalse(should_send(ctrl,self.decision(Direction.UP)))
