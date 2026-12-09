import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
from arena_bot.restart import RestartGate,RestartAutomation,logical_target
from arena_bot.native import Rect


class GateTests(unittest.TestCase):
    def test_requires_stable_sightings_and_time(self):
        g=RestartGate()
        self.assertIsNone(g.observe((100,200),0))
        self.assertIsNone(g.observe((101,200),.1))
        self.assertEqual(g.observe((100,201),.3),'click')

    def test_button_movement_or_missed_read_breaks_confirmation(self):
        g=RestartGate();g.observe((100,200),0)
        self.assertIsNone(g.observe((130,200),.3))
        g.observe(None,.4)
        self.assertIsNone(g.observe((130,200),.5))

    def test_cooldown_and_bounded_attempts(self):
        g=RestartGate();g.observe((100,200),0);g.observe((100,200),.3);g.clicked(.3)
        self.assertIsNone(g.observe((100,200),.7))
        self.assertIsNone(g.observe((100,200),4.2))
        self.assertEqual(g.observe((100,200),4.4),'click');g.clicked(4.4)
        self.assertIsNone(g.observe((100,200),9))
        self.assertEqual(g.observe((100,200),9.3),'exhausted')
        self.assertEqual(g.total_clicks,2)

    def test_missing_ocr_does_not_rearm_until_new_board(self):
        g=RestartGate();g.clicked(0)
        for t in (1,2,3):g.observe(None,t,board_ready=False)
        self.assertTrue(g.awaiting);self.assertEqual(g.attempts,1)
        self.assertEqual(g.observe(None,4,board_ready=True),'ready')
        self.assertFalse(g.awaiting);self.assertEqual(g.attempts,0)

    def test_restart_then_start_has_separate_budgets_and_confirmation(self):
        g=RestartGate();g.observe((100,200),0);g.observe((100,200),.3);g.clicked(.3)
        self.assertIsNone(g.observe((100,200),.8,stage='start'))
        self.assertEqual(g.observe((100,200),1.1,stage='start'),'click');g.clicked(1.1)
        self.assertEqual(g.stage_attempts,{'restart':1,'start':1})
        self.assertTrue(g.awaiting)
        self.assertIsNone(g.observe(None,1.5,board_ready=True))
        self.assertEqual(g.observe(None,2,board_ready=True),'ready')
        self.assertEqual(g.stage_attempts,{})

    def test_retina_and_negative_desktop_coordinates(self):
        b=NS(center=(200,100))
        self.assertEqual(logical_target(b,(400,800,3),(-800,100,400,200)),(-700,150))
        with self.assertRaises(ValueError):logical_target(NS(center=(-1,0)),(100,100,3),(0,0,100,100))


class IO:
    def __init__(self):self.clicks=[];self.front=True;self.escape=False
    def displays(self):return [Rect(0,0,800,600)]
    def capture(self,bounds,native=False):return np.zeros((bounds[3]*2,bounds[2]*2,3),np.uint8)
    def frontmost(self):return self.front
    def emergency_pressed(self):return self.escape
    def release_all(self):pass
    def click(self,x,y):self.clicks.append((x,y));return self.front and not self.escape


class ScaledIO(IO):
    def __init__(self,scale):super().__init__();self.scale=scale;self.bounds=[]
    def displays(self):return [Rect(0,0,3000,2000)]
    def css_scale(self,roi=None):return self.scale
    def capture(self,bounds,native=False):self.bounds.append(bounds);return super().capture(bounds,native)


class ScanMarginTests(unittest.TestCase):
    def scan(self,io):
        a=RestartAutomation(detector=lambda frame,**kw:None,poll_seconds=.3)
        a._find(io,(1000,800,600,400),now=0)
        return io.bounds[0]

    def test_margins_in_css_pixels(self):
        self.assertEqual(self.scan(ScaledIO(1.0)),(980,765,640,505))
        self.assertEqual(self.scan(ScaledIO(2.0)),(960,730,680,610))

    def test_without_css_scale_margins_are_unchanged(self):
        from arena_bot.restart import css_scale
        self.assertEqual(css_scale(IO()),1.0)
        self.assertEqual(css_scale(NS(css_scale=lambda roi:9.0)),1.0)       # implausible: ignored


class AutomationTests(unittest.TestCase):
    def bot(self):return NS(state=None,recovering=True,invalidate_view=Mock(),new_round=Mock(),
                            request_fresh_plan=Mock())
    def test_transient_ocr_failure_pauses_and_requires_fresh_confirmation(self):
        from arena_bot.restart_vision import TextRecognitionError
        io=IO();bot=self.bot()
        detector=Mock(side_effect=[TextRecognitionError('temporary request failure'),
                                   NS(center=(100,100)),NS(center=(100,100))])
        a=RestartAutomation(detector=detector,poll_seconds=.3)
        self.assertIn('retrying',a.tick(io,bot,(100,100,300,300),now=0).message)
        self.assertFalse(a.tick(io,bot,(100,100,300,300),now=.4).clicked)
        self.assertTrue(a.tick(io,bot,(100,100,300,300),now=.8).clicked)
    def test_click_then_wait_for_absence_and_recognized_board(self):
        io=IO();bot=self.bot()
        a=RestartAutomation(detector=lambda frame,**kw:NS(center=(100,100)),poll_seconds=.3)
        self.assertTrue(a.tick(io,bot,(100,100,300,300),now=0).block_inputs)
        update=a.tick(io,bot,(100,100,300,300),now=.31)
        self.assertTrue(update.clicked);self.assertEqual(len(io.clicks),1)
        bot.new_round.assert_called_once()
        a.detector=lambda *args,**kw:None
        a.tick(io,bot,(100,100,300,300),now=.7)
        a.tick(io,bot,(100,100,300,300),now=1.1)
        self.assertTrue(a.gate.awaiting)
        bot.request_fresh_plan.assert_not_called()
        bot.state=object();bot.recovering=False
        update=a.tick(io,bot,(100,100,300,300),now=1.5)
        self.assertFalse(a.gate.awaiting)
        # Contract: only the actual click resets the round. Re-arming after
        # the board is back asks for a fresh plan, never a second reset.
        self.assertEqual(bot.new_round.call_count,1)
        bot.request_fresh_plan.assert_called_once_with()
        self.assertTrue(update.block_inputs);self.assertIn('New round',update.message)
        self.assertFalse(a.tick(io,bot,(100,100,300,300),now=1.9).block_inputs)

    def test_legacy_controller_without_fresh_plan_request_still_resets(self):
        io=IO();bot=NS(state=None,recovering=True,invalidate_view=Mock(),new_round=Mock())
        a=RestartAutomation(detector=lambda frame,**kw:NS(center=(100,100)),poll_seconds=.3)
        a.tick(io,bot,(100,100,300,300),now=0)
        self.assertTrue(a.tick(io,bot,(100,100,300,300),now=.31).clicked)
        a.detector=lambda *args,**kw:None
        a.tick(io,bot,(100,100,300,300),now=.7)
        bot.state=object();bot.recovering=False
        self.assertIn('New round',a.tick(io,bot,(100,100,300,300),now=1.1).message)
        self.assertEqual(bot.new_round.call_count,2)

    def test_button_stage_uses_recognized_label_and_defaults_without_text(self):
        frame=np.zeros((200,200,3),np.uint8);bounds=(0,0,100,100)
        stage=lambda button:RestartAutomation._target(button,frame,bounds).stage
        self.assertEqual(stage(NS(center=(10,10))),'restart')
        self.assertEqual(stage(NS(center=(10,10),text='Începe din nou')),'restart')
        self.assertEqual(stage(NS(center=(10,10),text='  INCEPE   ACUM ')),'start')
        self.assertEqual(stage(NS(center=(10,10),text='Începe acum')),'start')

    def test_preview_never_clicks(self):
        io=IO();bot=self.bot()
        a=RestartAutomation(enabled=False,detector=lambda *args,**kw:NS(center=(100,100)),poll_seconds=.3)
        a.tick(io,bot,(100,100,300,300),now=0)
        result=a.tick(io,bot,(100,100,300,300),now=.4)
        self.assertIn('preview only',result.message);self.assertEqual(io.clicks,[])

    def test_stop_during_ocr_prevents_click(self):
        io=IO();bot=self.bot();cancelled=False
        def detector(*args,**kw):
            nonlocal cancelled
            cancelled=True
            return NS(center=(100,100))
        a=RestartAutomation(detector=detector,poll_seconds=.3)
        a.tick(io,bot,(100,100,300,300),now=0)
        cancelled=False
        a.tick(io,bot,(100,100,300,300),now=.4,cancelled=lambda:cancelled)
        self.assertEqual(io.clicks,[])

    def test_lost_focus_never_scans_or_clicks(self):
        io=IO();io.front=False;bot=self.bot();detector=Mock()
        a=RestartAutomation(detector=detector)
        self.assertTrue(a.tick(io,bot,(100,100,300,300),now=0).block_inputs)
        detector.assert_not_called();self.assertEqual(io.clicks,[])

    def test_full_screen_fallback_is_reconfirmed_despite_scan_throttle(self):
        io=IO();bot=self.bot()
        def detector(frame,*,require_context,**kw):
            return NS(center=(100,100)) if require_context else None
        a=RestartAutomation(detector=detector,poll_seconds=.3)
        a.tick(io,bot,(100,100,300,300),now=0)
        self.assertTrue(a.tick(io,bot,(100,100,300,300),now=.4).clicked)
