# Third-party notices

## Source code

| Component | Location | License |
|---|---|---|
| Monte Carlo Pac-Man search core (Python port), Stewart MacKenzie-Leigh | `arena_bot/vendor/montecarlo_pacman/` | MIT (see `LICENSE` and `NOTICE` there) |

## Bundled in the macOS app (`Arena Bot.app`)

The app bundle contains unmodified binary distributions of these projects:

| Component | License | Source |
|---|---|---|
| CPython 3.14 (python-build-standalone) | PSF License 2.0 (plus licenses of bundled libraries, see `Contents/Resources/python/lib/python3.14/LICENSE.txt`) | https://github.com/astral-sh/python-build-standalone |
| Qt 6 (via PySide6-Essentials) | LGPL-3.0 | https://download.qt.io/official_releases/qt/ |
| PySide6 / Shiboken6 | LGPL-3.0 | https://code.qt.io/cgit/pyside/pyside-setup.git/ |
| OpenCV (opencv-python-headless) | Apache-2.0 (FFmpeg components LGPL-2.1) | https://github.com/opencv/opencv-python |
| NumPy | BSD-3-Clause | https://github.com/numpy/numpy |
| Pillow | MIT-CMU | https://github.com/python-pillow/Pillow |
| PyObjC | MIT | https://github.com/ronaldoussoren/pyobjc |

Qt, PySide6 and the FFmpeg parts of OpenCV are LGPL. They are linked dynamically, ship as separate
libraries inside `Contents/Resources/site-packages/`, and you can replace them with your own builds
of the same versions. Their license texts are in the corresponding `*.dist-info` directories inside
the bundle. To get the matching source code, use the links above for the versions listed in
`requirements-lock.txt`.
