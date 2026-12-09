#!/usr/bin/env python3
"""Render the Arena Bot icon set from assets/src/*.svg.

Outputs (in assets/):
  icon-<size>.png             16 .. 1024 px
  ArenaBot.iconset/           @1x/@2x PNGs in the layout iconutil expects
  ArenaBot.icns               built with `iconutil`
  icon-preview-512.png, icon-preview-64.png
  banner.png                  README wordmark banner

Needs: resvg-py and Pillow (install them in release/.venv-build, not in the app venv).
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
SMALL_MAX = 32          # sizes <= this use the simplified artwork


def render(svg: Path, size: int) -> Image.Image:
    png = resvg_py.svg_to_bytes(svg_path=str(svg), width=size, height=size)
    return Image.open(io.BytesIO(bytes(png))).convert('RGBA')


def icon(size: int) -> Image.Image:
    return render(SRC / ('icon-small.svg' if size <= SMALL_MAX else 'icon.svg'), size)


def font(names: list[str], size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    for name in names:
        for base in ('/System/Library/Fonts', '/System/Library/Fonts/Supplemental', '/Library/Fonts'):
            path = Path(base) / name
            if path.exists():
                try:
                    return ImageFont.truetype(str(path), size, index=index)
                except OSError:
                    continue
    return ImageFont.load_default(size)


def banner() -> Image.Image:
    w, h = 1280, 320
    img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    bg = Image.new('RGBA', (w, h))
    px = bg.load()
    top, bottom = (24, 26, 64), (14, 15, 38)
    for y in range(h):
        t = y / (h - 1)
        c = tuple(round(top[i] * (1 - t) + bottom[i] * t) for i in range(3)) + (255,)
        for x in range(w):
            px[x, y] = c
    mask = Image.new('L', (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), radius=36, fill=255)
    img.paste(bg, (0, 0), mask)
    # faint grid with a route on the right, echoing the icon's maze motif (drawn on an
    # overlay so the translucent lines blend instead of overwriting the background)
    over = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    o = ImageDraw.Draw(over)
    gx0, gx1, gy0, gy1, step = 1000, 1240, 48, 272, 56
    for x in range(gx0, gx1 + 1, step):
        o.line((x, gy0, x, gy1), fill=(255, 255, 255, 22), width=2)
    for y in range(gy0, gy1 + 1, step):
        o.line((gx0, y, gx1, y), fill=(255, 255, 255, 22), width=2)
    o.line((1000, 272 - 56, 1056, 216, 1056, 160, 1112, 160, 1112, 104, 1224, 104),
           fill=(166, 255, 77, 255), width=10, joint='curve')
    o.ellipse((1212, 92, 1236, 116), fill=(166, 255, 77, 255))
    img.alpha_composite(over)
    d = ImageDraw.Draw(img)
    ico = icon(256)
    img.alpha_composite(ico, (40, 32))
    title = font(['Avenir Next.ttc'], 112, index=0)   # index 0 = Bold in Avenir Next.ttc
    sub = font(['Avenir Next.ttc'], 36, index=7)
    d.text((316, 70), 'Arena Bot', font=title, fill=(255, 255, 255, 255))
    d.text((322, 206), 'Computer-vision game bot for macOS', font=sub, fill=(190, 196, 236, 255))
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
    subprocess.run(['iconutil', '-c', 'icns', str(iconset), '-o', str(OUT / 'ArenaBot.icns')], check=True)
    cache[512].save(OUT / 'icon-preview-512.png', optimize=True)
    cache[64].save(OUT / 'icon-preview-64.png', optimize=True)
    banner().save(OUT / 'banner.png', optimize=True)
    print('icons written to', OUT.relative_to(ROOT))
    return 0


if __name__ == '__main__':
    sys.exit(main())
