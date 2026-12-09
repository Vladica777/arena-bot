import unittest
from arena_bot.lab import LocalGame
from arena_bot.vision import VisionConfig
from arena_bot.controller import Controller
from arena_bot.profile import Profile

class ControllerTests(unittest.TestCase):
    def test_pixel_closed_loop(self):
        game=LocalGame('flow')
        bot=Controller(VisionConfig(wrap=True))
        for tick in range(80):
            decision=bot.process(game.frame(),now=tick*.15)
            self.assertFalse(decision.stop,decision.reason)
            self.assertIsNotNone(decision.plan)
            self.assertTrue(game.step(decision.plan.direction))
        self.assertGreater(game.score,0)

    def test_never_repeat_on_unchanged_frame(self):
        game=LocalGame('flow')
        bot=Controller(VisionConfig(wrap=True))
        self.assertIsNotNone(bot.process(game.frame(),now=0).plan)
        self.assertIsNone(bot.process(game.frame(),now=.1).plan)
        self.assertTrue(bot.process(game.frame(),now=2).stop)

    def test_unknown_stops(self):
        import numpy as np
        bot=Controller(VisionConfig())
        self.assertTrue(bot.process(np.zeros((480,480,3),dtype=np.uint8)).stop)

    def test_reject_identical_colors(self):
        p=Profile();p.palette['head']=p.palette['body']
        with self.assertRaises(ValueError):
            p.validate()

if __name__=='__main__':
    unittest.main()
