Arena Bot 1.0.0 is the first public release: one macOS app that plays a browser maze game and a browser snake game by watching the screen.

## Features

- **Maze | Snake toggle.** Two modes in one window. The app remembers the last mode you used.
- **Maze planner.** Time-indexed safe paths around moving hazards, power-up handling, and adaptation to the board size and the measured input delay.
- **Snake planner.** A Hamiltonian cycle with safe shortcuts, plus BFS routing that is checked against the snake's own tail.
- **Chrome or the installed IQOS CLUB web app.** Both are recognised as the game window.
- **Safe by default.** The app opens *Stopped*. It pauses on its own when the game is not in front, the display sleeps or locks, or the board moves off-screen.
- **Instance lock.** Only one bot can drive the game at a time.
- **Decision recorder.** A local, size-capped log of each game in `~/Library/Logs/ArenaBot/rec`. Set `ARENA_REC=0` to turn it off.
- **Low CPU.** Capture is paced to the game tick and the planners have a CPU budget.

## Install

1. Download `Arena-Bot-1.0.0-macOS.zip` (or the `.dmg`) and, if you like, check it: `shasum -a 256 -c SHA256SUMS.txt`.
2. Move **Arena Bot.app** to `/Applications`.
3. **First launch.** The app is ad-hoc signed, not notarized, so Gatekeeper blocks a normal double-click.
   - Right-click the app, choose **Open**, then confirm with **Open**.
   - If macOS shows no Open button: try to open the app once, then go to **System Settings → Privacy & Security** and click **Open Anyway**.
   - Alternative: `xattr -dr com.apple.quarantine "/Applications/Arena Bot.app"`

Requires macOS 13 or later on Apple silicon. Python and all libraries are bundled.

## Permissions

Grant both in **System Settings → Privacy & Security**. macOS asks on first use.

- **Screen & System Audio Recording**: to see the game board. Frames are analysed in memory and never uploaded.
- **Accessibility**: to press the arrow keys and the in-game restart button.

Quit and reopen the app after granting Screen Recording. When you update to a new version, macOS treats the new build as a different app. If the bot can no longer see the board or press keys, remove **Arena Bot** from both lists, add it again, and relaunch.

## Notes

For educational purposes. Respect the terms of the sites you use it on.

Checksums are in `SHA256SUMS.txt`.
