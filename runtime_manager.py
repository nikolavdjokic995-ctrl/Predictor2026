"""Predictor2026 2.0: where the Windows computation runtime lives and how it is installed.

The runtime is the official python.org embeddable CPython 3.13.17 with the validated scientific packages (built by
tools/build_portable.py; nothing in it is changed by this module). Two places are accepted, first found wins:
  0. <standalone program>/py313                               – the standalone Windows program (short paths, MAX_PATH)
  1. <plugin folder>/runtime/python313                       – the full offline package (GitHub / Zenodo)
  2. %LOCALAPPDATA%/Predictor2026/runtime/<RUNTIME_ID>/python313 – installed from Setup (QGIS plugin repository package,
     which may not contain binaries); kept outside the plugin folder so plugin updates do not remove it.
Installation: download of the release asset (or a zip the user downloaded) -> SHA-256 must equal RUNTIME_SHA256 ->
extract to a temporary folder next to the target -> check python.exe, python313._pth and PORTABLE_RUNTIME.json ->
rename into place. Nothing else on the computer is touched (no registry, no PATH, no administrator rights)."""
import hashlib, json, os, shutil, tempfile, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME_ID = 'py31317-sk191-2.0'
RUNTIME_FILE = 'Predictor2026_runtime_win64_2.0.zip'
RUNTIME_URL = 'https://github.com/nikolavdjokic995-ctrl/Predictor2026/releases/download/v2.0/' + RUNTIME_FILE
RUNTIME_SHA256 = '457cbd5a42770e5425166128c221b0caa81d7d770d86b879564492b3b5b8b4cf'  # pragma: allowlist secret
RUNTIME_SIZE_MB = 98


def user_root():
    base = os.environ.get('LOCALAPPDATA') or str(Path.home() / 'AppData' / 'Local')
    return Path(base) / 'Predictor2026' / 'runtime' / RUNTIME_ID


def candidates():
    c = [HERE / 'runtime' / 'python313', user_root() / 'python313']
    if (HERE.parent / 'start.py').is_file() and (HERE.parent / 'Predictor2026.exe').is_file():
        c.insert(0, HERE.parent / 'py313')  # standalone program: runtime next to the program folder (short paths for Windows)
    return c


def valid(folder):
    folder = Path(folder)
    return (folder / 'python.exe').is_file() and (folder / 'python313._pth').is_file() and (folder / 'PORTABLE_RUNTIME.json').is_file()


def find():
    """python.exe of the first complete runtime, or None (always None outside Windows)."""
    if os.name != 'nt': return None
    for c in candidates():
        if valid(c): return c / 'python.exe'
    return None


def info(exe):
    try: return json.loads((Path(exe).parent / 'PORTABLE_RUNTIME.json').read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError): return {}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''): h.update(b)
    return h.hexdigest()


def install_zip(zip_path, target_root=None, expected=None):
    """Verify and unpack a runtime zip (top folder python313/). Returns the installed python.exe. Raises ValueError."""
    zip_path = Path(zip_path); target_root = Path(target_root) if target_root else user_root()
    expected = (expected or RUNTIME_SHA256).lower()
    got = sha256(zip_path)
    if got != expected:
        raise ValueError(f'The file is not the validated runtime (SHA-256 {got[:16]}…, expected {expected[:16]}…). Download it again.')
    target_root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='.install-', dir=target_root))
    try:
        with zipfile.ZipFile(zip_path) as z:
            for m in z.infolist():
                p = Path(m.filename)
                if p.is_absolute() or '..' in p.parts: raise ValueError(f'Unsafe path in the runtime zip: {m.filename}')
            z.extractall(tmp)
        src = tmp / 'python313'
        if not valid(src): raise ValueError('The runtime zip is incomplete (python313/python.exe, python313._pth or PORTABLE_RUNTIME.json missing).')
        dst = target_root / 'python313'
        if dst.exists(): shutil.rmtree(dst)
        src.rename(dst)
        return dst / 'python.exe'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class Downloader:
    """Download with Qt networking (QGIS proxy and authentication settings when available). Qt5 and Qt6."""
    def __init__(self, url, dest, on_progress, on_done):
        try:
            from qgis.PyQt.QtCore import QUrl, QFile, QIODevice
            from qgis.PyQt.QtNetwork import QNetworkRequest
        except ImportError:
            from PyQt5.QtCore import QUrl, QFile, QIODevice
            from PyQt5.QtNetwork import QNetworkRequest
        try:
            from qgis.core import QgsNetworkAccessManager; nam = QgsNetworkAccessManager.instance()
        except Exception:
            try: from qgis.PyQt.QtNetwork import QNetworkAccessManager
            except ImportError: from PyQt5.QtNetwork import QNetworkAccessManager
            nam = QNetworkAccessManager(); self._own = nam
        self.dest = Path(dest); self.part = self.dest.with_name(self.dest.name + '.part')
        self.f = QFile(str(self.part))
        wo = getattr(QIODevice, 'WriteOnly', None) or QIODevice.OpenModeFlag.WriteOnly
        if not self.f.open(wo): raise OSError(f'Cannot write {self.part}')
        req = QNetworkRequest(QUrl(url))
        attr = getattr(QNetworkRequest, 'RedirectPolicyAttribute', None) or QNetworkRequest.Attribute.RedirectPolicyAttribute
        pol = getattr(QNetworkRequest, 'NoLessSafeRedirectPolicy', None) or QNetworkRequest.RedirectPolicy.NoLessSafeRedirectPolicy
        req.setAttribute(attr, pol)
        self.on_done = on_done; self.cancelled = False
        self.r = nam.get(req)
        self.r.readyRead.connect(lambda: self.f.write(self.r.readAll()))
        self.r.downloadProgress.connect(lambda a, b: on_progress(int(a), int(b)))
        self.r.finished.connect(self._finished)

    def cancel(self):
        self.cancelled = True; self.r.abort()

    def _finished(self):
        self.f.write(self.r.readAll()); self.f.close()
        err = self.r.error(); ok = (int(err) if not hasattr(err, 'value') else err.value) == 0 and not self.cancelled
        msg = '' if ok else ('Cancelled.' if self.cancelled else self.r.errorString())
        self.r.deleteLater()
        if ok:
            if self.dest.exists(): self.dest.unlink()
            self.part.rename(self.dest)
        else:
            try: self.part.unlink()
            except OSError: pass
        self.on_done(ok, msg)
