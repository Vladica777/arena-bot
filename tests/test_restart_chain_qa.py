"""QA: restart -> intro start -> board chain through RestartAutomation with the
real find_game_button, a fake OCR reader and Retina (2x) captures on a display
with negative global coordinates. No native input, no live site."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2
import numpy as np

from arena_bot.native import Rect
from arena_bot.restart import RestartAutomation
from arena_bot.restart_vision import TextBox

DISPLAY = Rect(-800, 0, 800, 600)
# Expanded ROI (x-20, y-35, w+40, h+105) equals the whole display exactly.
ROI = (-780, 35, 760, 495)
SCALE = 2
BUTTON_PX = (800, 800)                       # pixel centre in the 1600x1200 capture
BUTTON_PT = (-800 + 800 / SCALE, 0 + 800 / SCALE)


def _pill(img, center, label, text_h=32):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = max(1, text_h // 8)
    (tw, th), base = cv2.getTextSize(label, font, 1.0, thick)
    scale = text_h / (th + base)
    tw = int(round(tw * scale))
    pw, ph = tw + 2 * text_h, int(round(text_h * 2.4))
    cx, cy = center
    x, y, r = int(cx - pw / 2), int(cy - ph / 2), ph // 2
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.rectangle(m, (x + r, y), (x + pw - 1 - r, y + ph - 1), 1, cv2.FILLED)
    for ccx in (x + r, x + pw - 1 - r):
        cv2.circle(m, (ccx, y + r), r, 1, cv2.FILLED)
    img[m.astype(bool)] = (246, 246, 246)
    text_rect = (int(cx - tw / 2), int(cy - text_h / 2), tw, text_h)
    tx, ty, _, _ = text_rect
    cv2.putText(img, label, (tx, ty + int(round(th * scale))), font, scale, (28, 28, 32), thick, cv2.LINE_AA)
    return text_rect


def _screen(label, ocr_label, heading=None):
    img = np.full((600 * SCALE, 800 * SCALE, 3), (34, 34, 40), np.uint8)
    rect = _pill(img, BUTTON_PX, label)
    boxes = [TextBox(ocr_label, rect, 1.0)]
    if heading:
        boxes.append(TextBox(heading, (BUTTON_PX[0] - 250, BUTTON_PX[1] - 260, 500, 60), 1.0))
    return img, boxes


class Reader:
    def __init__(self):self.boxes=[];self.calls=0
    def read(self, rgb):self.calls+=1;return list(self.boxes)


class IO:
    def __init__(self):self.clicks=[];self.front=True;self.escape=False;self.img=None;self.released=0
    def displays(self):return [DISPLAY]
    def capture(self, bounds, native=False):
        assert native and tuple(bounds)==(-800,0,800,600), bounds
        return self.img if self.img is not None else np.zeros((1200,1600,3),np.uint8)
    def frontmost(self):return self.front
    def emergency_pressed(self):return self.escape
    def release_all(self):self.released+=1
    def click(self, x, y):self.clicks.append((x,y));return self.front and not self.escape


def bot():
    return NS(state=None,recovering=True,invalidate_view=Mock(),new_round=Mock())


class RestartChainQA(unittest.TestCase):
    def setUp(self):
        self.io=IO();self.reader=Reader();self.bot=bot()
        self.a=RestartAutomation(reader=self.reader,poll_seconds=.5)
        self.t=0.

    def assertClicks(self, want):
        self.assertEqual(len(self.io.clicks),len(want),self.io.clicks)
        for got,exp in zip(self.io.clicks,want):
            self.assertLessEqual(max(abs(g-e) for g,e in zip(got,exp)),1.0,(got,exp))

    def show(self, screen):
        if screen is None:self.io.img=None;self.reader.boxes=[]
        else:self.io.img,self.reader.boxes=screen

    def tick(self, dt=.5, **kw):
        self.t+=dt
        return self.a.tick(self.io,self.bot,ROI,now=self.t,**kw)

    def test_intro_start_without_iqos_heading_is_never_clicked(self):
        for heading in (None,'Explorează local Maze','IQOS Maze','Explorează'):
            self.setUp()
            self.show(_screen('Incepe acum','Începe acum',heading))
            for _ in range(10):
                u=self.tick()
                self.assertFalse(u.clicked)
            self.assertEqual(self.io.clicks,[],heading)
            self.assertEqual(self.a.gate.click_counts,{'restart':0,'start':0})

    def test_restart_then_start_then_board_chain(self):
        self.show(_screen('Incepe din nou','Începe din nou','Ai rămas fără încercări'))
        self.assertTrue(self.tick().block_inputs)
        u=self.tick()
        self.assertTrue(u.clicked);self.assertTrue(u.block_inputs)
        self.assertClicks([BUTTON_PT])
        self.assertEqual(self.a.gate.click_counts,{'restart':1,'start':0})
        # Intro appears; the board behind it may already be recognised: inputs stay blocked.
        self.show(_screen('Incepe acum','Începe acum','Explorează IQOS Maze'))
        self.bot.state=object();self.bot.recovering=False
        clicks=[]
        for _ in range(4):
            u=self.tick();self.assertTrue(u.block_inputs);clicks.append(u.clicked)
            if u.clicked:break
        self.assertEqual(clicks.count(True),1)
        self.assertClicks([BUTTON_PT,BUTTON_PT])
        self.assertEqual(self.a.gate.click_counts,{'restart':1,'start':1})
        self.assertEqual(self.a.gate.last_click_stage,'start')
        # Board without any button: re-arm only after two absences and a ready board.
        self.show(None);self.bot.recovering=True;self.bot.state=None
        for _ in range(3):self.assertTrue(self.tick().block_inputs)
        self.assertTrue(self.a.gate.awaiting)
        self.bot.state=object();self.bot.recovering=False
        u=self.tick()
        self.assertIn('New round',u.message)
        self.assertFalse(self.a.gate.awaiting)
        self.assertEqual(self.a.gate.stage_attempts,{})
        self.assertFalse(self.tick().block_inputs)
        self.assertEqual(len(self.io.clicks),2)

    def test_stop_or_focus_loss_before_start_click_blocks_it(self):
        self.show(_screen('Incepe acum','Începe acum','Explorează IQOS Flow'))
        self.tick()
        self.io.front=False
        self.assertTrue(self.tick().block_inputs)
        self.io.front=True
        self.tick()                               # fresh confirmation needed after interrupt
        self.assertEqual(self.io.clicks,[])
        self.assertTrue(self.tick().clicked)
        self.assertClicks([BUTTON_PT])

    def test_preview_recognises_start_but_never_clicks(self):
        self.a=RestartAutomation(enabled=False,reader=self.reader,poll_seconds=.5)
        self.show(_screen('Incepe acum','Începe acum','Explorează IQOS Maze'))
        msgs=[self.tick().message for _ in range(6)]
        self.assertIn('Start button recognized · preview only',msgs)
        self.assertEqual(self.io.clicks,[])

    def test_start_budget_exhausts_after_two_clicks(self):
        self.show(_screen('Incepe acum','Începe acum','Exploreăză IQOS Maze'))
        results=[self.tick(dt=1.) for _ in range(12)]
        self.assertEqual(sum(u.clicked for u in results),2)
        self.assertIn('did not respond',results[-1].message)
        self.assertTrue(all(u.block_inputs for u in results))


if __name__=='__main__':
    unittest.main()
