<p align="center"><img src="assets/banner.png" alt="Arena Bot" width="720"></p>

# Arena Bot

Arena Bot is a macOS app that plays two browser mini-games, a maze game and a snake game, by
watching the screen and pressing the arrow keys. It only reads pixels: it never touches the
page's code, network traffic or game files.

It is a computer-vision and planning project: screen capture with Quartz, board recognition with
OpenCV and NumPy, a small Qt (PySide6) window, and search-based planners that decide each move in
real time.

> **Disclaimer.** This project is for educational purposes. Respect the terms of the sites you
> use it on. Automated play may be against a site's rules, and you are responsible for how you
> use it. The project is not affiliated with or endorsed by any game publisher or brand.

## Features

- **Two modes, one app.** The Maze | Snake toggle switches between the maze game and the snake
  game. The app remembers your last choice.
- **Maze planner.** It plans time-indexed safe paths around the moving hazards, picks up
  power-ups, and adapts to the board size and the measured input delay.
- **Snake planner.** It follows a Hamiltonian cycle with safe shortcuts, plus BFS routing to the
  food that is accepted only if the snake can still reach its own tail afterwards.
- **Works in Chrome or the installed IQOS CLUB web app.** Chrome tabs and Chrome's installed web
  app (PWA) windows are both recognised as the game window.
- **Safe by default.** The window opens *Stopped*. Nothing is captured or pressed until you
  click **Start**. The bot pauses on its own when the game window is not in front, the display
  sleeps or locks, or the board leaves the screen, and resumes when things are back.
- **Instance lock.** Only one bot can drive the game at a time, so a second copy can't fight the
  first over the keys.
- **Decision recorder.** It keeps a compact local log of each game (board snapshots and decisions)
  so you can check a bad run afterwards. The log is stored in `~/Library/Logs/ArenaBot/rec`
  and capped in size. It is never uploaded. Set `ARENA_REC=0` to turn it off.
- **Low CPU.** Capture is paced to the game's own tick and the planners have a CPU budget, so the
  bot runs comfortably next to the browser.

## Screenshots

<p align="center">
  <img src="assets/screenshots/window-maze-ready.png" alt="Arena Bot window, Maze mode, ready" width="480"><br>
  <img src="assets/screenshots/window-snake-running.png" alt="Snake mode, running" width="300">
  <img src="assets/screenshots/window-maze-paused.png" alt="Maze mode, paused while the game is not in front" width="300">
</p>

## Install

### Option A: download the app

1. Download `Arena-Bot-<version>-macOS.zip` (or the `.dmg`) from the
   [Releases](../../releases) page. You can check it against `SHA256SUMS.txt` with
   `shasum -a 256 -c SHA256SUMS.txt`.
2. Unzip it and move **Arena Bot.app** to `/Applications`.
3. First launch: the app is ad-hoc signed, not notarized, so Gatekeeper blocks a normal
   double-click.
   - Right-click (or Control-click) the app, choose **Open**, then confirm with **Open**.
   - On recent macOS versions, if there is no Open button: try to open the app once, then go to
     **System Settings → Privacy & Security** and click **Open Anyway** next to the
     "Arena Bot" message.
   - From Terminal you can instead clear the download flag with
     `xattr -dr com.apple.quarantine "/Applications/Arena Bot.app"`.

Requirements: macOS 13 or later on Apple silicon. The app bundles its own Python, so nothing else
needs to be installed.

### Option B: run from source

```sh
git clone https://github.com/iediot/arena-bot.git
cd arena-bot
python3 -m venv .venv                 # Python 3.11 or newer
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/python -m arena_bot.simple_ui              # add --game maze or --game flow (snake) to pick a mode
```

You can also double-click **Arena Bot.command**. It creates the virtualenv on first run.

When run from source, macOS gives the permissions below to the app that starts Python (Terminal,
iTerm or your IDE), not to "Arena Bot".

## Build the app yourself

```sh
release/build_app.sh                  # -> dist/Arena Bot.app
release/make_release.sh               # -> dist/release/*.zip, *.dmg, SHA256SUMS.txt
```

`build_app.sh` needs the Xcode command line tools (`xcode-select --install`) and
[uv](https://docs.astral.sh/uv/). It downloads a relocatable CPython (python-build-standalone)
and the wheels pinned in `requirements-lock.txt` into the bundle. It trims PySide6 to the Qt
modules the app uses, compiles a small launcher that embeds Python, and signs the result ad hoc.
It ends with a smoke test:

```sh
"dist/Arena Bot.app/Contents/MacOS/ArenaBot" --version       # prints the version, no window
"dist/Arena Bot.app/Contents/MacOS/ArenaBot" --self-check    # imports every dependency, no window
```

To keep the macOS permissions across rebuilds, sign with a stable certificate instead of the ad-hoc
identity. Create a self-signed certificate in Keychain Access (Certificate Assistant → Create a
Certificate…, type *Code Signing*), then run:

```sh
CODESIGN_IDENTITY="Arena Bot Local" release/build_app.sh
```

## macOS permissions

Arena Bot needs two permissions. macOS asks the first time they are used. You can also grant them
in **System Settings → Privacy & Security**:

| Permission | Why |
|---|---|
| **Screen & System Audio Recording** | To see the game board. Frames are analysed in memory. |
| **Accessibility** | To press the arrow keys and click the in-game restart button. |

After you grant Screen Recording, quit and reopen the app. macOS applies it only to new processes.

The permissions belong to the app's bundle identifier *and* its code signature. An ad-hoc signed
build counts as a different app each time it is rebuilt or updated. If the bot suddenly can't see
the board or press keys after an update, remove **Arena Bot** from both lists with the **–**
button, add it again, and relaunch.

## Usage

1. Open the game in Chrome (or the installed web app) and keep the board fully visible.
2. Open Arena Bot and choose **Maze** or **Snake**.
3. Click **Start**. The title bar shows the state: *Running*, *Paused: reason* or
   *Stopped: reason*.
4. Click **Stop** at any time. Moving the game window or switching apps also pauses the bot.

Files the app writes, all outside the app bundle:

| Path | What |
|---|---|
| `~/Library/Application Support/ArenaBot/settings.json` | last selected mode |
| `~/Library/Logs/ArenaBot/rec/` | decision recorder (`ARENA_REC=0` disables it) |
| `~/Library/Logs/ArenaBot/app.log` | messages when started from Finder |
| `~/Library/Logs/ArenaBot/bot.lock` | instance lock |

## Development

```sh
.venv/bin/python -m unittest discover -s tests -t .
```

The repository layout:

```
arena_bot/      application package (vision, planners, controller, Qt UI)
profiles/       default board calibrations for each game
tests/          unit tests (no screen access needed)
assets/         icon sources (SVG), rendered icons and the README banner
release/        app bundle build: launcher, build_app.sh, make_release.sh, icon renderer
```

## License

MIT, see [LICENSE](LICENSE). Third-party components and the licenses of everything bundled in the
app are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
