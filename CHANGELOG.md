# Changelog

All notable changes to Arena Bot. Versions follow [Semantic Versioning](https://semver.org/).

## [1.2.0]

A much stronger Snake mode (snake planner v12): it now plays level after level, with barriers,
recognises every bonus item, and avoids the traps that ended most rounds in 1.1.0. In live rounds
on macOS it has reached level 5 and about 290,000 points. Windows and Linux use the same code but
have still not been tested on a live game. Maze play is unchanged.

### Added

- **Levels 2 and up, with barriers.** When level 1's timer runs out with the snake alive, the game
  moves on to the next level by itself, and from level 2 on the board has dark grey bars of 3-4
  cells. 1.1.0 took every level-2 board for an overlay and stopped steering; the bars are now
  recognised as walls and the bot keeps playing through the level changes. The learned timing is
  kept per level, because the game speeds up from level to level.
- **Snake start and retry buttons, found like in Maze mode.** The Snake page shows an intro card
  ("Premii zilnice garantate") with an **"Începe acum"** button before the game starts. The bot now
  presses it in Snake mode, and only when the Snake game art is next to the card (another game's
  page uses the same card). After a lost round, the Snake result card ("... nu ai completat
  nivelul." above **"Începe din nou"**) is recognised anywhere in the window, as the Maze card
  is, and the quick search around the board covers the same padded area as in Maze mode, so a
  card reaching past the board is found within half a second. It works with the text recognition
  of every OS (on Linux, Tesseract now also reads dark labels on light buttons). Maze mode is
  unchanged.
- **Per-game recording retention.** Snake and Maze recordings each get their own budget (1.5 GB
  each, 300 MB for anything else), so a night of Snake no longer deletes your Maze recordings.
  The oldest games of that type go first, the game being recorded is never deleted. It works in
  the recorder folder of every OS's log directory.
- The recorder logs level changes and barrier layouts; `flow_facts` reports them.

### Changed

- **New app icon.** A flat mark replaces the robot: one route on a 5 x 5 grid that reads as a
  snake and as a maze corridor, ending one cell short of a dot. It is used for the macOS app, the
  Windows executable (with sharp small sizes) and the Linux AppImage. The README banner has a
  light and a dark version.
- **Key hold and timing learning.** Each Snake key is still held for 70 ms, and the bot keeps
  learning the game's tick and its own input delay while it plays. Two turns in a row are no
  longer chained when that keeps landing late, the send timing keeps enough slack at the faster
  levels, and a turn that would be fatal if it landed one cell early is aimed later.
- **Bonus items: recognition and policy.** Every item is recognised from its colour and shape,
  also while the board is briefly hard to read. The **triple multiplies the score by 3** (measured:
  29 of 29 pickups), so it is always taken when it can be reached in time, ahead of food and +50.
  +10, +50, the helmet and the scissors are taken when worth the detour, the helmet's wall wrap is
  followed from the board's border colour, and the lightning bolt and the snowflake are avoided. A detour to an item is taken only if the snake,
  grown by everything it eats on the way, can still get back safely.
- **Board continuity.** When parts of the snake are hidden for a moment (a meal, an item, the edge
  crossing under the helmet), the full body is rebuilt from the previous frames instead of being
  dropped. Rings next to the body that belong to a coiled tail are counted as body, not food.
  The board was unreadable 23 % of the time in 1.1.0 and about 3 % now.
- **Length estimate.** The bot keeps its own count of the snake's length (one more per meal,
  halved by the scissors) and, when the visible body is shorter, plans as if the missing part of
  the tail were still there, so it no longer steers on a body shorter than the real one.

### Fixed

- **Running into its own tail.** In this game the cell the tail is leaving still counts as body
  on that tick. The planner treated it as free, which caused most of the self-collisions; it is
  now solid.
- **U-turns at the edge.** The snake no longer turns into the edge row or column with a one-wide
  U-turn that needs a second key on the very next tick when a safe alternative exists. Food at the
  edge is approached along the edge.
- **Traps.** Turns beside a dead end (a pocket between a bar, a wall or its own body that needs an
  immediate second turn) are avoided, and when the snake has to follow its tail it prefers moves
  that keep a way out.
- **Snowflake.** When the snake does pick up a snowflake, the bot no longer waits a fixed 5 seconds:
  as soon as the snake moves again it steers again (a snake that kept moving used to run into a wall).
- **Intro animation.** The animated snake on the Snake page is no longer played as if it were a
  round (it is ignored until the score, timer or level appear).

## [1.1.0]

Windows and Linux support, through a new platform layer, and a working Snake mode.

### Fixed

- **Snake mode turns again.** The snake game reads the arrow keys once per animation frame, so
  1.0.0's instant key taps (key-down and key-up back to back) were usually missed and the snake
  ran into the wall after a few seconds. Snake keys are now held for 70 ms (about four frames;
  `ARENA_FLOW_KEY_HOLD_MS` changes it, `0` restores the instant tap). A new key first releases any
  key still held. This works on all three platforms. Maze keys are unchanged.
- The decision recorder now also runs in the packaged apps, as documented (it was only active
  when started from source). `ARENA_REC=0` still turns it off.
- The recorder works on Python 3.13 (a name clash with `threading.Thread` stopped it from writing).

### Added

- **Snake timing (snake planner v3).** The bot learns the game's tick and its own key-to-screen
  latency while it plays, sends each turn at the moment it lands on the planned cell, chains two
  turns in consecutive cells, and no longer stops input when one turn is missed. Learned values
  are kept per board size and level in `flow_timing.json` next to the settings file.
- **Snake items.** Bonus items are recognised from their colour and shape: +10, +50, triple
  points, the helmet (walls wrap for a while) and scissors are collected when worth the detour
  and reachable in time; the lightning bolt and the snowflake are avoided. Items no longer make
  the board recognition give up. Turns next to a wall are sent slightly earlier.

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
- `flow_facts` (the recorder summary for Snake) reports turn timing and items.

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
