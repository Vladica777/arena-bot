"""Print ``version=<APP_VERSION>`` for $GITHUB_OUTPUT; fail when a v* tag build does not match it."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from arena_bot import appinfo  # noqa: E402  (no Qt imports)

version = appinfo.APP_VERSION
ref = os.environ.get("GITHUB_REF", "")
if ref.startswith("refs/tags/v") and ref[len("refs/tags/v"):] != version:
    sys.exit(f"tag {ref[len('refs/tags/'):]} does not match APP_VERSION {version} in arena_bot/appinfo.py")
print(f"version={version}")
