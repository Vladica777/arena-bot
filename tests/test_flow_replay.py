import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from arena_bot.iqos_flow import IQOSFlowTracker
from arena_bot.vision import VisionConfig
from arena_bot.controller import Controller
from arena_bot.planner import legal_moves

FIXTURE=Path(__file__).resolve().parents[1]/'artifacts'
FRAMES=sorted(FIXTURE.glob('live-flow-board-*.png'))

@unittest.skipUnless(len(FRAMES)>=24,'Private read-only IQOS frame recording not present')
class AuthenticFlowReplay(unittest.TestCase):
    def test_authentic_head_body_food_and_grid(self):
        obs=IQOSFlowTracker().observe(np.array(Image.open(FRAMES[0])))
        self.assertIsNotNone(obs.state,obs.reason)
        state=obs.state
        self.assertEqual((state.width,state.height),(21,14))
        self.assertEqual(state.snake,((13,5),(13,4),(13,3)))
        self.assertEqual(state.food,frozenset({(5,3)}))
        self.assertFalse(state.wrap)

    def test_corner_transition_produces_no_stale_input(self):
        controller=Controller(VisionConfig(),tracker=IQOSFlowTracker(),transient_grace_ms=90,max_missed_steps=2)
        plans=0;waits=0
        for path in FRAMES:
            decision=controller.process(np.array(Image.open(path)),now=path.stat().st_mtime)
            self.assertFalse(decision.stop,decision.reason)
            if decision.plan:
                self.assertIn(decision.plan.direction,legal_moves(controller.state))
                plans+=1
            else:
                waits+=1
        self.assertGreater(plans,10)
        self.assertGreater(waits,0)

    def test_missing_board_never_produces_state(self):
        self.assertIsNone(IQOSFlowTracker().observe(np.zeros((608,912,3),np.uint8)).state)

if __name__=='__main__':
    unittest.main()
