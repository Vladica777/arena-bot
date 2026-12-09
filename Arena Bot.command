#!/bin/zsh
# Run Arena Bot from a source checkout (double-click in Finder, or run it in Terminal).
# On first run this creates .venv and installs requirements-lock.txt. The app opens Stopped;
# nothing is captured or pressed until you click Start.
set -eu
cd "${0:A:h}"
if [[ ! -x .venv/bin/python ]]; then
  python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "Python 3.11+ is required")'
  python3 -m venv .venv
fi
if ! .venv/bin/python -c 'import numpy, PIL, cv2, PySide6, Quartz, AppKit, Vision' 2>/dev/null; then
  .venv/bin/python -m pip install -r requirements-lock.txt
fi
exec .venv/bin/python -m arena_bot.simple_ui "$@"
