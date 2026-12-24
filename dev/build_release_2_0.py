"""Build the three Predictor2026 2.0 release files from the source tree (nothing in the computation is changed):
  1. Predictor2026_2.0_qgis.zip            - QGIS plugin repository package (no binaries, < 20 MB)
  2. Predictor2026_2.0_full_windows.zip    - QGIS plugin with the runtime inside (offline install from ZIP)
  3. Predictor2026_2.0_windows.zip         - standalone program (no QGIS)
  (+ Predictor2026_runtime_win64_2.0.zip, built earlier, unchanged)
Zip entries get a fixed time stamp and sorted order, so the same input gives the same files."""
import hashlib, shutil, sys, zipfile
from pathlib import Path

SRC = Path('/home/claude/v58/rc180')
RUNTIME = Path('/tmp/z190/Predictor2026M13/runtime/python313')      # validated runtime of 1.8-1.9 (unchanged)
SA = Path('/home/claude/standalone/src'); WHEELS = Path('/home/claude/standalone/wheels')
OUT = Path('/home/claude/rel20'); OUT.mkdir(exist_ok=True)
EXCLUDE_TOP = {'tests', '__pycache__'}
EXCLUDE_FILES = {'tools/TEST_PROTOKOL_1.8.txt'}
STAMP = (2026, 12, 24, 0, 0, 0)


def plugin_files():
    for p in sorted(SRC.rglob('*')):
        rel = p.relative_to(SRC)
        if not p.is_file() or '__pycache__' in rel.parts or rel.parts[0] in EXCLUDE_TOP: continue
        if rel.parts[:2] == ('runtime', 'python313') or rel.as_posix() in EXCLUDE_FILES or p.suffix in ('.pyc', '.part'): continue
        yield rel, p


def runtime_files():
    for p in sorted(RUNTIME.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts: yield Path('runtime/python313') / p.relative_to(RUNTIME), p


def write_zip(path, entries):
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for arc, src in entries:
            zi = zipfile.ZipInfo(arc.as_posix() if isinstance(arc, Path) else arc, STAMP); zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, src.read_bytes() if isinstance(src, Path) else src, compresslevel=9)
    return path


def gui_entries():
    """PyQt6 wheels unpacked under gui/ plus the qgis stand-in and the licence notices."""
    lic = []
    for w in sorted(WHEELS.glob('*.whl')):
        with zipfile.ZipFile(w) as z:
            for n in sorted(z.namelist()):
                if n.endswith('/') or n.startswith('PyQt6/Qt6/qml/'): continue  # QML/Quick is not used by the window
                if '.dist-info/' in n and n.split('/')[-1].upper().startswith(('LICENSE', 'COPYING')): lic.append((n, z.read(n)))
                yield f'gui/{n}', z.read(n)
    for p in sorted((SA / 'gui_shim').rglob('*.py')): yield f'gui/{p.relative_to(SA / "gui_shim").as_posix()}', p.read_bytes()
    txt = ('Window toolkit of the Predictor2026 standalone program, used unmodified from PyPI:\n'
           '  PyQt6 6.8.1 (GPL v3, Riverbank Computing Ltd.), PyQt6-Qt6 6.8.2 (Qt 6 libraries, LGPL v3, The Qt Company), PyQt6-sip 13.10.0.\n'
           'Their licence files follow. Sources: https://pypi.org/project/PyQt6/ , https://www.qt.io/download-open-source\n\n')
    for n, b in lic: txt += f'===== {n} =====\n' + b.decode('utf-8', 'replace') + '\n'
    yield 'gui/LICENSES_GUI.txt', txt.encode('utf-8')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == '__main__':
    top = 'Predictor2026'
    plug = [(Path(top) / r, p) for r, p in plugin_files()]
    rt = [(Path(top) / r, p) for r, p in runtime_files()]
    q = write_zip(OUT / 'Predictor2026_2.0_qgis.zip', plug)
    f = write_zip(OUT / 'Predictor2026_2.0_full_windows.zip', plug + rt)
    # standalone: no top folder (Windows 'Extract all' already makes one named after the zip) and the runtime in py313/,
    # so that the deepest file stays ~120 characters below the unpack folder (Windows MAX_PATH = 260)
    sa = [(a.as_posix(), p) for a, p in plug]
    sa += [(f'py313/{a.relative_to(Path(top) / "runtime" / "python313").as_posix()}', p) for a, p in rt]
    sa += [(n, b) for n, b in gui_entries()]
    sa += [('Predictor2026.exe', SA / 'Predictor2026.exe'), ('start.py', SA / 'start.py'),
           ('README.txt', SA / 'README_STANDALONE.txt'), ('LICENSE', SRC / 'LICENSE')]
    s = write_zip(OUT / 'Predictor2026_2.0_windows.zip', sa)
    lines = []
    for p in (q, f, s, OUT / 'Predictor2026_runtime_win64_2.0.zip'):
        lines.append(f'{sha(p)}  {p.name}'); print(f'{p.name}: {p.stat().st_size / 1e6:.1f} MB')
    (OUT / 'SHA256SUMS.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print((OUT / 'SHA256SUMS.txt').read_text())
