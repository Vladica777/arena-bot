#!/usr/bin/env python3
"""Check a built .app for links outside the bundle and for personal paths.

Usage: check_bundle.py <App.app> [forbidden-string ...]

Fails (exit 1) when
  * a Mach-O file loads a library by absolute path other than /usr/lib or /System/Library
    (the library's own install name is ignored), or
  * any file, text or binary, contains one of the forbidden strings (default: the home directory).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

MAGICS = {b'\xcf\xfa\xed\xfe', b'\xca\xfe\xba\xbe', b'\xbe\xba\xfe\xca'}
OK_PREFIX = ('@rpath/', '@loader_path/', '@executable_path/', '/usr/lib/', '/System/Library/')
LOAD_CMDS = {'LC_LOAD_DYLIB', 'LC_LOAD_WEAK_DYLIB', 'LC_REEXPORT_DYLIB', 'LC_LOAD_UPWARD_DYLIB'}


def is_macho(path: Path) -> bool:
    try:
        with path.open('rb') as fh:
            return fh.read(4) in MAGICS
    except OSError:
        return False


def loaded_libraries(path: Path) -> set[str]:
    out = subprocess.run(['otool', '-l', str(path)], capture_output=True, text=True).stdout
    libs, cmd = set(), None
    for line in out.splitlines():
        line = line.strip()
        if line.startswith('cmd '):
            cmd = line.split()[1]
        elif line.startswith('name ') and cmd in LOAD_CMDS:
            libs.add(re.sub(r' \(offset \d+\)$', '', line[5:]))
    return libs


def main() -> int:
    app = Path(sys.argv[1])
    forbidden = [s.encode() for s in (sys.argv[2:] or [os.path.expanduser('~')])]
    problems = 0
    for path in sorted(p for p in app.rglob('*') if p.is_file() and not p.is_symlink()):
        rel = path.relative_to(app)
        if is_macho(path):
            for lib in sorted(loaded_libraries(path)):
                if not lib.startswith(OK_PREFIX):
                    print(f'  external library: {rel} -> {lib}')
                    problems += 1
        data = path.read_bytes()
        for s in forbidden:
            if s in data:
                print(f'  forbidden string {s.decode()!r} in {rel}')
                problems += 1
    print(f'  bundle check: {"OK" if not problems else f"{problems} problem(s)"}')
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
