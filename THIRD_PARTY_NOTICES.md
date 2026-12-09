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

## Bundled in the Windows and Linux packages

The PyInstaller one-folder packages (`Arena-Bot-<version>-Windows-x64.zip`,
`Arena-Bot-<version>-Linux-x64.tar.gz`, the AppImage) contain unmodified binary distributions of
NumPy, OpenCV, Pillow, Qt and PySide6/Shiboken6 (licenses as above, versions in
`requirements-lock-windows.txt` and `requirements-lock-linux.txt`), plus:

| Component | Package | License | Source |
|---|---|---|---|
| CPython 3.13 (python.org build via actions/setup-python) | all | PSF License 2.0 | https://www.python.org/ |
| PyInstaller bootloader | all | GPL-2.0-or-later with the bootloader exception (the exception allows distributing the bootloader with any program) | https://github.com/pyinstaller/pyinstaller |
| python-mss | Windows, Linux | MIT | https://github.com/BoboTiG/python-mss |
| pytesseract | Windows, Linux | Apache-2.0 | https://github.com/madmaze/pytesseract |
| PyWinRT (winrt-runtime and the winrt-Windows.* packages) | Windows | MIT | https://github.com/pywinrt/pywinrt |
| python-xlib | Linux | LGPL-2.1-or-later | https://github.com/python-xlib/python-xlib |
| six | Linux | MIT | https://github.com/benjaminp/six |
| packaging | all | Apache-2.0 or BSD-2-Clause | https://github.com/pypa/packaging |
| typing-extensions | Windows | PSF License 2.0 | https://github.com/python/typing_extensions |
| appimagetool runtime (AppImage only) | Linux | MIT | https://github.com/AppImage/appimagetool |

python-xlib is LGPL. It is pure Python and ships as plain source files in `_internal/Xlib/`, which
you can replace with your own version. Qt and PySide6 are dynamically linked libraries in
`_internal/` that you can replace with your own builds of the same versions. License texts are in
the `*.dist-info` directories inside `_internal/`.

## Used when installed, not bundled

| Component | Used for | License | Source |
|---|---|---|---|
| Tesseract OCR | text recognition on Linux, fallback on Windows | Apache-2.0 | https://github.com/tesseract-ocr/tesseract |
| RapidOCR (rapidocr / rapidocr-onnxruntime) | optional last-resort OCR when installed | Apache-2.0 | https://github.com/RapidAI/RapidOCR |
| Windows.Media.Ocr | text recognition on Windows (part of Windows) | Windows license | https://learn.microsoft.com/uwp/api/windows.media.ocr |
