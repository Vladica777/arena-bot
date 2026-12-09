import unittest
from copy import deepcopy
from arena_bot.smoke_result import evaluate_restart
from arena_bot.server import validate_metrics

class RestartResultTests(unittest.TestCase):
    def good(self):
        return {'reason':'time limit','restart_clicks':3,'inputs_after_restart':5,'inputs':12,
                'fixture_metrics':{'latest':{'variant':'maze','totalSteps':65,'restartCount':3,'keys':12,
                                              'steps':5,'score':3,'alive':False,'running':False}}}
    def test_multiple_completed_rounds_can_end_on_gameover(self):
        self.assertTrue(evaluate_restart(self.good(),game='maze')['passed'])
    def test_requires_received_clicks_and_resumed_keyboard(self):
        for field,value in [('restart_clicks',1),('inputs_after_restart',0),('reason','focus lost')]:
            x=self.good();x[field]=value
            self.assertFalse(evaluate_restart(x,game='maze')['passed'])
    def test_two_stage_validation_requires_actual_received_start_clicks(self):
        x=self.good()
        self.assertFalse(evaluate_restart(x,game='maze',require_start=True)['passed'])
        x['begin_clicks']=3;x['fixture_metrics']['latest']['beginCount']=3
        self.assertTrue(evaluate_restart(x,game='maze',require_start=True)['passed'])
        x['fixture_metrics']['latest']['beginCount']=2
        self.assertFalse(evaluate_restart(x,game='maze',require_start=True)['passed'])
        for field,value in [('restartCount',0),('keys',13),('totalSteps',10)]:
            x=self.good();x['fixture_metrics']['latest'][field]=value
            self.assertFalse(evaluate_restart(x,game='maze')['passed'])
    def test_optional_fixture_metrics_are_strict_nonnegative_ints(self):
        payload={'variant':'maze','steps':2,'score':1,'alive':True,'running':True,'lastKey':None,'keys':1,
                 'restartCount':2,'totalSteps':32}
        self.assertEqual(validate_metrics(payload)['restartCount'],2)
        for field in ('restartCount','totalSteps'):
            for value in (True,-1,'2',None):
                bad={**payload,field:value}
                with self.assertRaises(ValueError):validate_metrics(bad)
