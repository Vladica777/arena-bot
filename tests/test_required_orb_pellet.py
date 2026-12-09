"""F2 required power orb: the second pellet shape (fb066ae3 FINAL CV CLOSEOUT, P1/N1 as tests).

Source geometry (no real capture of an icon-less power orb exists): the client draws the
required power orb as a turquoise 0x00D1D2 circle r = 0.2 pitch that tweens scale
.75 -> 1.15, i.e. r = .15-.23 pitch. Discs are rendered antialiased (4x + INTER_AREA) on
the REAL frame-400 board, downscaled to pitch ~50/45/36/30/25.

P1 every size/offset/pulse phase is a required pellet (in pellets AND bonuses), never an
   enemy, hazard, powerup or edible cell.
N1 larger cyan discs (r .30/.38/.45) stay hazards; the REAL cyan flame (frame 700) and its
   halves / centre crop never become a pellet or powerup (and are never dropped) at
   pitch 45/36/25.
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import cv2
import numpy as np
from PIL import Image

from arena_bot.iqos_maze import (COLOR_S_MIN, COLOR_V_MIN, CYAN_H_MAX, CYAN_H_MIN, IQOSMazeConfig,
                                 IQOSMazeTracker)

LAT = Path(__file__).resolve().parent.parent / "artifacts" / "live-latency-maze"
SCALES = {50: 1.1, 45: 1.0, 36: 0.8, 30: 0.66, 25: 0.56}
TURQ = (0, 209, 210)


def _recording():
    try:
        rec = json.loads((LAT / "recording.json").read_text())["frames"]
    except (OSError, ValueError, KeyError):
        return None
    return rec if len(rec) > 700 and all((LAT / rec[i]["file"]).exists() for i in (400, 699, 700)) else None


REC = _recording()


def _img(i, s=1.0):
    a = np.ascontiguousarray(np.asarray(Image.open(LAT / REC[i]["file"]).convert("RGB")))
    return a if s == 1.0 else cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def _tracker():
    return IQOSMazeTracker(IQOSMazeConfig(cols=23, rows=15, wrap=True))


def _free_cells(st, n=3):
    danger = set(st.enemies) | set(st.hazards) | {st.player} | set(st.bonuses)
    out = []
    for r in range(1, st.height - 1):
        for c in range(2, st.width - 2):
            if (c, r) not in st.walls and all(abs(a - c) + abs(b - r) >= 3 for a, b in danger) \
                    and all(abs(a - c) + abs(b - r) >= 3 for a, b in out):
                out.append((c, r))
                if len(out) == n:
                    return out
    return out


def _draw_orb(im, cx, cy, rad):
    k = 4
    R = int(np.ceil(rad)) + 3
    x0, y0 = int(np.floor(cx)) - R, int(np.floor(cy)) - R
    big = np.zeros(((2 * R) * k, (2 * R) * k), np.uint8)
    cv2.circle(big, (int(round((cx - x0) * k)), int(round((cy - y0) * k))), int(round(rad * k)), 255, -1, cv2.LINE_AA)
    a = cv2.resize(big, (2 * R, 2 * R), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0
    reg = im[y0:y0 + 2 * R, x0:x0 + 2 * R].astype(np.float32)
    im[y0:y0 + 2 * R, x0:x0 + 2 * R] = (reg * (1 - a) + np.array(TURQ, np.float32) * a).astype(np.uint8)


@unittest.skipUnless(REC is not None, "live latency maze recording not present")
class RequiredOrbPellet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.boards = {}
        for p, s in SCALES.items():
            bg = _img(400, s)
            t = _tracker(); t.observe(bg, 0.0); st = t.observe(bg, 0.05).state
            assert st is not None, p
            cls.boards[p] = (bg, t.last_geometry, st, _free_cells(st))

    def _assert_required_pellet(self, st, cell):
        self.assertIsNotNone(st)
        self.assertIn(cell, st.pellets)
        self.assertIn(cell, st.bonuses)
        self.assertNotIn(cell, st.enemies)
        self.assertNotIn(cell, st.hazards)
        self.assertNotIn(cell, st.powerups)
        self.assertNotIn(cell, st.edible_enemies)

    def test_p1_orb_grid_sizes_offsets_pitches(self):
        for p, (bg, g, _st, cells) in self.boards.items():
            for cell in cells:
                for off in (0.0, 0.1, -0.1, 0.2, -0.2):
                    for sc in (0.75, 0.85, 1.0, 1.15):          # r = .15/.17/.20/.23 pitch
                        im = bg.copy()
                        _draw_orb(im, g.x + (cell[0] + 0.5 + off) * g.pitch_x,
                                  g.y + (cell[1] + 0.5 + off / 2) * g.pitch_y, 0.2 * sc * g.pitch_x)
                        t = _tracker(); t.observe(im, 0.0); st = t.observe(im, 0.05).state
                        with self.subTest(pitch=p, cell=cell, off=off, r=0.2 * sc):
                            self._assert_required_pellet(st, cell)

    def test_p1_orb_pulse_every_phase(self):
        for p, (bg, g, _st, cells) in self.boards.items():
            cell = cells[0]
            for n in ((21, 41) if p == 25 else (21,)):
                t = _tracker(); half = (n - 1) // 2
                for k in range(n):
                    sc = 0.75 + 0.4 * (1 - abs(half - k) / half)
                    im = bg.copy()
                    _draw_orb(im, g.x + (cell[0] + 0.5) * g.pitch_x, g.y + (cell[1] + 0.5) * g.pitch_y,
                              0.2 * sc * g.pitch_x)
                    st = t.observe(im, k / 30).state
                    with self.subTest(pitch=p, frames=n, k=k, r=0.2 * sc):
                        self._assert_required_pellet(st, cell)

    def test_n1_larger_cyan_discs_stay_hazards(self):
        for p, (bg, g, _st, cells) in self.boards.items():
            cell = cells[0]
            for r in (0.30, 0.38, 0.45):
                im = bg.copy()
                _draw_orb(im, g.x + (cell[0] + 0.5) * g.pitch_x, g.y + (cell[1] + 0.5) * g.pitch_y, r * g.pitch_x)
                t = _tracker(); t.observe(im, 0.0); st = t.observe(im, 0.05).state
                with self.subTest(pitch=p, r=r):
                    self.assertIsNotNone(st)
                    self.assertIn(cell, st.hazards)
                    self.assertNotIn(cell, st.bonuses)
                    self.assertNotIn(cell, st.powerups)
                    self.assertNotIn(cell, st.edible_enemies)

    def test_n1_real_cyan_flame_parts_never_pellets(self):
        for p in (45, 36, 25):
            s = SCALES[p]
            t = _tracker(); t.observe(_img(699, s), 0.0); t.observe(_img(700, s), 0.05); g = t.last_geometry
            src = _img(700, s); px = g.pitch_x
            x0 = int(round(g.x + 13.5 * px - 0.6 * px)); y0 = int(round(g.y + 2.5 * px - 0.6 * px))
            w = int(round(1.2 * px))
            patch = src[y0:y0 + w, x0:x0 + w].copy()
            hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
            m = ((hsv[..., 1] >= COLOR_S_MIN) & (hsv[..., 2] >= COLOR_V_MIN)
                 & (hsv[..., 0] >= CYAN_H_MIN) & (hsv[..., 0] <= CYAN_H_MAX))
            bg, gb, st0, cells = self.boards[p]
            cell = cells[0]
            near = {(cell[0] + dc, cell[1] + dr) for dc in (-1, 0, 1) for dr in (-1, 0, 1)}
            for name, sl in (("full", np.s_[:, :]), ("left", np.s_[:, : w // 2]), ("right", np.s_[:, w // 2:]),
                             ("top", np.s_[: w // 2, :]), ("bottom", np.s_[w // 2:, :]),
                             ("centre50", np.s_[w // 4: 3 * w // 4, w // 4: 3 * w // 4])):
                mm = np.zeros_like(m); mm[sl] = m[sl]
                im = bg.copy()
                X0 = int(round(gb.x + (cell[0] + 0.5) * gb.pitch_x - w / 2))
                Y0 = int(round(gb.y + (cell[1] + 0.5) * gb.pitch_x - w / 2))
                im[Y0:Y0 + w, X0:X0 + w][mm] = patch[mm]
                tt = _tracker(); tt.observe(im, 0.0); st = tt.observe(im, 0.05).state
                with self.subTest(pitch=p, crop=name):
                    self.assertIsNotNone(st)
                    self.assertFalse((st.bonuses - st0.bonuses) & near, "real cyan flame part read as a pellet")
                    self.assertFalse(st.powerups & near)
                    # a static real cyan flame confirms as a (correctly edible) blue flame on the
                    # 2nd frame; the orb band must only never turn it into a pellet or drop it
                    self.assertTrue((st.enemies | st.hazards | st.edible_enemies) & near,
                                    "real cyan flame part dropped")


if __name__ == "__main__":
    unittest.main()
