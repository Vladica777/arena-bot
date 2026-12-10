#!/usr/bin/env python3
"""Render the Arena Bot icon set and README banners from assets/src/*.svg.

Outputs (in assets/):
  icon-<size>.png             16 .. 1024 px (icon-256 / icon-512 are the Linux icons)
  ArenaBot.iconset/           @1x/@2x PNGs in the layout iconutil expects
  ArenaBot.icns               macOS, built with `iconutil` (skipped where iconutil is missing)
  ArenaBot.ico                Windows, 16 .. 256 px
  icon-preview-512.png, icon-preview-64.png
  banner-light.png            README banner for GitHub's light theme (2560 x 640, shown at 1280 x 320)
  banner-dark.png             the same for the dark theme

Sizes up to 32 px use icon-small.svg, the same mark snapped to whole pixels.

Needs: resvg-py and Pillow (install them in release/.venv-build, not in the app venv).
The banner text is set in Helvetica Neue (bundled with macOS); other systems fall back to
another installed sans-serif, so render the committed banners on macOS.
"""
from __future__ import annotations

import io
import shutil
import subprocess
import sys
from pathlib import Path

import resvg_py
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'assets' / 'src'
OUT = ROOT / 'assets'
SMALL_MAX = 32          # sizes <= this use the pixel-snapped artwork

INK = (24, 25, 28)
PAPER = (244, 241, 234)
CREAM = (242, 237, 227)
ACCENT = (255, 90, 46)


def render(svg: Path, size: int) -> Image.Image:
    png = resvg_py.svg_to_bytes(svg_path=str(svg), width=size, height=size)
    return Image.open(io.BytesIO(bytes(png))).convert('RGBA')


def icon(size: int) -> Image.Image:
    return render(SRC / ('icon-small.svg' if size <= SMALL_MAX else 'icon.svg'), size)


def font(size: int, face: str) -> ImageFont.FreeTypeFont:
    """face: 'bold' or 'regular'."""
    candidates = [
        ('/System/Library/Fonts/HelveticaNeue.ttc', {'bold': 1, 'regular': 0}),
        ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if face == 'bold'
         else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', {'bold': 0, 'regular': 0}),
        ('C:/Windows/Fonts/arialbd.ttf' if face == 'bold' else 'C:/Windows/Fonts/arial.ttf',
         {'bold': 0, 'regular': 0}),
    ]
    for path, index in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size, index=index[face])
    return ImageFont.load_default(size)


def tracked(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str,
            fnt: ImageFont.FreeTypeFont, fill, tracking: float) -> None:
    """Draw text on a baseline with extra letter spacing (tracking, in px), keeping the kerning."""
    x, y = xy
    for i, ch in enumerate(text):
        draw.text((x + fnt.getlength(text[:i]) + i * tracking, y), ch, font=fnt, fill=fill, anchor='ls')


def banner(dark: bool, scale: int = 2) -> Image.Image:
    """1280 x 320 layout (drawn at `scale`): the mark, the wordmark, one line, a small dot grid."""
    s = scale
    w, h = 1280 * s, 320 * s
    card = (31, 32, 35) if dark else PAPER
    title_c = CREAM if dark else INK
    text_c = (160, 156, 148) if dark else (102, 99, 92)
    dot_c = (255, 255, 255, 34) if dark else (24, 25, 28, 40)

    img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    mask = Image.new('L', (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), radius=20 * s, fill=255)
    img.paste(Image.new('RGBA', (w, h), card + (255,)), (0, 0), mask)

    # the mark: the 1024 artwork has a 100 px margin, so a 160 px render shows a 129 px tile
    mark = icon(160 * s)
    img.alpha_composite(mark, (80 * s, 80 * s))
    if dark:   # the ink tile on a charcoal card: a hairline keeps its edge
        ring = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        t0, t1 = round((80 + 160 * 100 / 1024) * s), round((80 + 160 * 924 / 1024) * s)
        ImageDraw.Draw(ring).rounded_rectangle((t0, t0, t1, t1), radius=round(160 * 186 / 1024 * s),
                                               outline=(255, 255, 255, 30), width=s)
        img.alpha_composite(ring)

    d = ImageDraw.Draw(img)
    title = font(88 * s, 'bold')
    sub = font(22 * s, 'regular')
    # the wordmark's cap height and the line's baseline are centred on the tile (y = 160)
    cap = -title.getbbox('B', anchor='ls')[1]
    gap, line_cap = 34 * s, -sub.getbbox('P', anchor='ls')[1]
    top = 160 * s - (cap + gap + line_cap) // 2
    x0 = 272 * s
    tracked(d, (x0, top + cap), 'Arena Bot', title, title_c, tracking=-2.2 * s)
    d.text((x0 + 3 * s, top + cap + gap + line_cap),
           'Plays the maze and snake mini-games for you on macOS, Windows and Linux',
           font=sub, fill=text_c, anchor='ls')

    # a 5 x 5 dot grid with one accent dot: the board, and the target the route ends at
    over = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    o = ImageDraw.Draw(over)
    step, r = 22 * s, 2.5 * s
    gx, gy = 1200 * s - 4 * step, 160 * s - 2 * step
    for row in range(5):
        for col in range(5):
            cx, cy = gx + col * step, gy + row * step
            accent = (col, row) == (0, 4)
            rr = 2 * r if accent else r
            o.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=ACCENT + (255,) if accent else dot_c)
    img.alpha_composite(over)
    return img


def main() -> int:
    sizes = [16, 32, 64, 128, 256, 512, 1024]
    cache = {s: icon(s) for s in sizes}
    for s, im in cache.items():
        im.save(OUT / f'icon-{s}.png', optimize=True)

    iconset = OUT / 'ArenaBot.iconset'
    shutil.rmtree(iconset, ignore_errors=True)
    iconset.mkdir()
    for base in (16, 32, 128, 256, 512):
        cache[base].save(iconset / f'icon_{base}x{base}.png', optimize=True)
        cache[base * 2].save(iconset / f'icon_{base}x{base}@2x.png', optimize=True)
    if shutil.which('iconutil'):
        subprocess.run(['iconutil', '-c', 'icns', str(iconset), '-o', str(OUT / 'ArenaBot.icns')], check=True)
    else:
        print('iconutil not found: ArenaBot.icns not rebuilt')

    ico_sizes = [16, 24, 32, 48, 64, 128, 256]
    ico = {s: cache[s] if s in cache else icon(s) for s in ico_sizes}
    ico[256].save(OUT / 'ArenaBot.ico', sizes=[(s, s) for s in ico_sizes],
                  append_images=[ico[s] for s in ico_sizes if s != 256])

    cache[512].save(OUT / 'icon-preview-512.png', optimize=True)
    cache[64].save(OUT / 'icon-preview-64.png', optimize=True)
    banner(dark=False).save(OUT / 'banner-light.png', optimize=True)
    banner(dark=True).save(OUT / 'banner-dark.png', optimize=True)
    print('icons written to', OUT.relative_to(ROOT))
    return 0


if __name__ == '__main__':
    sys.exit(main())
