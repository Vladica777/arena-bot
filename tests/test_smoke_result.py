import copy,unittest
from arena_bot.smoke_result import evaluate

class SmokeResultTests(unittest.TestCase):
    def good(self):
        return {'reason':'time limit','inputs':9,'fixture_metrics':{'latest':{'variant':'flow','steps':100,'score':6,'alive':True,'running':True,'keys':9}}}
    def test_completed_native_run_passes(self):
        self.assertTrue(evaluate(self.good(),game='flow')['passed'])
    def test_early_failure_never_passes_even_after_progress(self):
        for reason in ('test focus lost or Escape','temporal_jump:2','test interrupted'):
            r=self.good();r['reason']=reason
            self.assertFalse(evaluate(r,game='flow')['passed'])
    def test_dead_paused_stale_or_wrong_fixture_fails(self):
        for key,value in [('alive',False),('running',False),('variant','maze'),('steps',2),('score',0),('keys',8)]:
            r=self.good();r['fixture_metrics']['latest'][key]=value
            self.assertFalse(evaluate(r,game='flow')['passed'],key)
    def test_missing_telemetry_and_zero_input_fail(self):
        self.assertFalse(evaluate({'reason':'time limit','inputs':0},game='flow')['passed'])
    def test_maze_uses_same_assertions(self):
        r=self.good();r['fixture_metrics']['latest']['variant']='maze'
        self.assertTrue(evaluate(r,game='maze')['passed'])
