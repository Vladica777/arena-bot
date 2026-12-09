#!/usr/bin/env python3
"""Trim an installed PySide6-Essentials package to what a QtWidgets app needs.

Usage: prune_pyside6.py <path/to/site-packages/PySide6>

Keeps the QtCore, QtGui, QtWidgets, QtDBus and QtSvg frameworks, then removes every Python
binding, plugin or library whose @rpath dependencies are no longer present, repeating until
nothing else drops out. Developer tools (Designer, Linguist, qmlls, ...), QML, headers and
translations are removed as well. Saves roughly 250 MB.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

KEEP_FRAMEWORKS = {'QtCore', 'QtGui', 'QtWidgets', 'QtDBus', 'QtSvg'}
REMOVE_DIRS = ['Qt/qml', 'Qt/translations', 'Qt/metatypes', 'Qt/libexec', 'include', 'typesystems',
               'scripts', 'doc', 'Qt/plugins/designer', 'Qt/plugins/qmltooling', 'Qt/plugins/sqldrivers',
               'Qt/plugins/generic', 'Qt/plugins/platforminputcontexts', 'Qt/plugins/networkinformation',
               'Qt/plugins/tls', 'Qt/plugins/qmllint', 'Qt/plugins/qmlls']
MACHO_MAGICS = {b'\xcf\xfa\xed\xfe', b'\xca\xfe\xba\xbe', b'\xbe\xba\xfe\xca'}


def is_macho_executable(path: Path) -> bool:
    """True for Mach-O executables, thin or universal (``file`` handles both)."""
    try:
        with path.open('rb') as fh:
            magic = fh.read(4)
    except OSError:
        return False
    if magic not in MACHO_MAGICS:
        return False
    out = subprocess.run(['file', '-b', str(path)], capture_output=True, text=True).stdout
    return 'executable' in out


def rpath_frameworks(path: Path) -> set[str]:
    out = subprocess.run(['otool', '-L', str(path)], capture_output=True, text=True).stdout
    return set(re.findall(r'@rpath/(Qt\w+)\.framework/', out))


def rpath_dylibs(path: Path) -> set[str]:
    out = subprocess.run(['otool', '-L', str(path)], capture_output=True, text=True).stdout
    return set(re.findall(r'@rpath/(lib[\w.]+\.dylib)', out))


def main(pkg: Path) -> int:
    if not (pkg / '__init__.py').exists():
        print(f'not a PySide6 package: {pkg}', file=sys.stderr)
        return 2
    before = sum(f.stat().st_size for f in pkg.rglob('*') if f.is_file() and not f.is_symlink())
    for rel in REMOVE_DIRS:
        shutil.rmtree(pkg / rel, ignore_errors=True)
    for app in list(pkg.rglob('*.app')):
        shutil.rmtree(app, ignore_errors=True)
    for f in list(pkg.iterdir()):
        if f.is_file() and is_macho_executable(f):
            f.unlink()
    libdir = pkg / 'Qt' / 'lib'
    for fw in list(libdir.glob('*.framework')):
        if fw.stem not in KEEP_FRAMEWORKS:
            shutil.rmtree(fw)

    # Remove anything that now has a missing dependency, until stable.
    while True:
        present_fw = {fw.stem for fw in libdir.glob('*.framework')}
        # libshiboken6 lives in the sibling shiboken6 package, so look across site-packages
        present_dylib = {p.name for p in pkg.parent.rglob('*.dylib')}
        removed = []
        for f in sorted(pkg.rglob('*')):
            if not f.is_file() or f.is_symlink() or not (f.suffix in {'.so', '.dylib'}):
                continue
            missing_fw = rpath_frameworks(f) - present_fw
            missing_lib = {d for d in rpath_dylibs(f) if d not in present_dylib}
            if missing_fw or missing_lib:
                f.unlink()
                stub = f.with_name(f.name.split('.')[0] + '.pyi')
                if stub.exists():
                    stub.unlink()
                removed.append(f.relative_to(pkg))
        if not removed:
            break
    after = sum(f.stat().st_size for f in pkg.rglob('*') if f.is_file() and not f.is_symlink())
    kept = sorted(p.name.split('.')[0] for p in pkg.glob('Qt*.abi3.so'))
    print(f'  PySide6 {before / 1e6:.0f} MB -> {after / 1e6:.0f} MB; modules: {", ".join(kept)}')
    return 0


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1])))
