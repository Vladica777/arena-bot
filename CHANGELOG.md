# Changelog

All notable changes to Arena Bot. Versions follow [Semantic Versioning](https://semver.org/).

## [1.1.0]

Windows and Linux support, through a new platform layer. The macOS app works as in 1.0.0.

### Added

- **Windows 10/11 (x64).** Screen capture with `mss`, window detection with the Win32 API,
  arrow keys sent as hardware scan codes with `SendInput`, per-monitor DPI awareness, and the
  built-in Windows OCR engine for the HUD and the restart button (Tesseract as a fallback).
  Chrome and Edge tabs and installed web apps are recognised as the game window. The system
  and display stay awake while the bot runs.
- **Linux with an X11 session.** Capture with `mss`, window detection through the window
  manager's EWMH properties, keys and clicks through XTEST, OCR with Tesseract. Chrome,
  Chromium and Edge windows and installed web apps are recognised by their window class.
- **Wayland detection.** A Wayland session gets a clear message that explains why it is not
  supported and how to switch to an X11 session, instead of failing silently.
- **Downloads for every OS.** GitHub Actions builds `Arena-Bot-<version>-Windows-x64.zip`,
  `Arena-Bot-<version>-Linux-x64.tar.gz` and an AppImage with PyInstaller, and attaches them
  to the release with `SHA256SUMS.txt`. The unit tests run on Linux, Windows and macOS for
  every push.
- `--self-check` checks the modules of the running OS and prints the desktop backend.
  Windowed builds can write its output to `$ARENA_BOT_REPORT`.

### Changed

- The macOS capture, input, window, OCR and App Nap code moved behind a common interface in
  `arena_bot/platform/`, without changes in behaviour. `arena_bot.native` re-exports the
  same names as before.
- Settings and logs use the usual folders on each OS (see the README). macOS paths are unchanged.
- On scaled Windows and Linux displays, captures for the game's vision are resampled to the
  pixel density the recognisers were tuned on (Retina, about two pixels per CSS pixel), and
  the restart-button search margins follow the display scale.
- The single-instance lock also works on Windows.

## [1.0.0]

First public release: one macOS app that plays a browser maze game and a browser snake game by
watching the screen.

- Maze | Snake toggle in one window; the app remembers the last mode.
- Maze planner: time-indexed safe paths around moving hazards, power-up handling, and adaptation
  to the board size and the measured input delay.
- Snake planner: a Hamiltonian cycle with safe shortcuts, plus BFS routing checked against the
  snake's own tail.
- Works in Chrome or the installed IQOS CLUB web app.
- Safe by default: opens Stopped, and pauses when the game is not in front, the display sleeps or
  locks, or the board moves off-screen.
- Instance lock, local decision recorder (`ARENA_REC=0` turns it off), low CPU use.
- macOS 13 or later on Apple silicon; Python and all libraries bundled in the app.
