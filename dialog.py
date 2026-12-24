"""Predictor2026 QGIS plugin: main window with six tabs (Setup, Inputs, Model check, Projection, Sensitivity, Diagnostics).
QGIS Python never imports the numerical libraries; all computation runs in the portable runtime (runtime_manager.py) via bridge.py."""
import json, os, platform, ntpath
from pathlib import Path
from .m14_ui import M14, wrap
from .runtime_selection import select_executable
from qgis.PyQt.QtCore import QProcess, QProcessEnvironment, Qt
from qgis.PyQt.QtGui import QIcon, QPixmap, QGuiApplication
from qgis.PyQt.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QTabWidget, QWidget, QPushButton, QPlainTextEdit, QGroupBox, QFormLayout)

try:  # Qt6 / QGIS 4
    from qgis.PyQt.QtGui import QAction
except ImportError:  # Qt5 / QGIS 3
    from qgis.PyQt.QtWidgets import QAction

HERE = Path(__file__).resolve().parent


def plugin_version():
    try:
        for line in (HERE / 'metadata.txt').read_text(encoding='utf-8').splitlines():
            if line.startswith('version='): return line.split('=', 1)[1].strip()
    except OSError: pass
    return '?'


class Plugin:
    def __init__(self, iface): self.iface = iface; self.dialog = None; self.action = None

    def initGui(self):
        self.action = QAction(QIcon(str(HERE / 'icon.png')), 'Predictor2026 — land-use change prediction', self.iface.mainWindow())
        self.action.triggered.connect(self.show); self.iface.addPluginToMenu('Predictor2026', self.action); self.iface.addToolBarIcon(self.action)

    def show(self):
        if self.dialog is None: self.dialog = Dialog(self.iface.mainWindow(), self.iface)
        self.dialog.show(); self.dialog.raise_(); self.dialog.activateWindow()

    def unload(self):
        if self.dialog is not None: self.dialog.shutdown(); self.dialog.deleteLater(); self.dialog = None
        self.iface.removePluginMenu('Predictor2026', self.action); self.iface.removeToolBarIcon(self.action); self.action.deleteLater()


class Dialog(QDialog):
    def __init__(self, parent=None, iface=None):
        super().__init__(parent); self.iface = iface
        self.setWindowTitle('Predictor2026 — land-use change prediction'); self.setWindowIcon(QIcon(str(HERE / 'icon.png'))); self.resize(900, 700)
        lay = QVBoxLayout(self)
        head = QHBoxLayout(); logo = QLabel(); pm = QPixmap(str(HERE / 'resources' / 'logo.png'))
        if not pm.isNull(): logo.setPixmap(pm.scaledToHeight(56, Qt.SmoothTransformation if hasattr(Qt, 'SmoothTransformation') else Qt.TransformationMode.SmoothTransformation))
        head.addWidget(logo)
        sub = QLabel('Land-use and land-cover change prediction: CTMC quantities with predictors · random-forest location · LP allocation · '
                     'built-in model check and uncertainty bands'); sub.setWordWrap(True); head.addWidget(sub, 1); lay.addLayout(head)
        self.tabs = QTabWidget(); lay.addWidget(self.tabs, 1)
        self.m14 = M14(self)
        for w, n in self.m14.tabs(): self.tabs.addTab(w, n)
        self.tabs.addTab(self._diagnostics_tab(), '6 · Diagnostics')
        self.tabs.setCurrentIndex(0)
        self.m14.run.line.connect(lambda mode, text: self.log.appendPlainText(text))
        self.m14.run.finished.connect(lambda mode, code, res: self._show_last(mode, code))

    # ---------------------------------------------------------------- diagnostics
    def _diagnostics_tab(self):
        w = QWidget(); lay = QVBoxLayout(w)
        g = QGroupBox('Versions'); f = QFormLayout(g); lay.addWidget(g)
        try:
            from qgis.core import Qgis; qv = Qgis.QGIS_VERSION
        except Exception: qv = None
        from . import runtime_manager as RM
        exe = RM.find(); info = RM.info(exe) if exe else {}
        self.versions = f'Predictor2026 {plugin_version()} · ' + (f'QGIS {qv}' if qv else 'standalone program') + f' · {platform.platform()} · runtime: ' + (
            f"built-in Python {info.get('python', '?')}, {len(info.get('packages', []))} packages" if info else 'not built-in')
        f.addRow(wrap(self.versions))
        row = QHBoxLayout(); b = QPushButton('Check runtime'); b.clicked.connect(self.check_runtime); row.addWidget(b)
        b = QPushButton('Copy diagnostics'); b.clicked.connect(self.copy_diagnostics); row.addWidget(b); row.addStretch(1); lay.addLayout(row)
        self.rt_result = wrap('The runtime check imports every scientific package in the built-in runtime and compares its version with the validated one.')
        lay.addWidget(self.rt_result)
        lay.addWidget(QLabel('Messages of the last step (for error reports):'))
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(5000); lay.addWidget(self.log, 1)
        return w

    def _show_last(self, mode, code):
        txt = (self.m14.run.last_log or '').strip()
        self.log.setPlainText(f'Step: {mode} · exit code {code}' + (' · stopped by the user' if self.m14.run.stopped else '') + '\n\n' + txt[-200000:])

    def check_runtime(self):
        py = self.m14.python.text().strip()
        try: exe = select_executable(py, windows=os.name == 'nt')
        except ValueError as e: self.rt_result.setText(f'✖ {e}'); return
        env = QProcessEnvironment()
        if os.name == 'nt':
            keep = {'SYSTEMROOT', 'WINDIR', 'USERPROFILE', 'LOCALAPPDATA', 'APPDATA', 'TEMP', 'TMP'}
            vals = {k.upper(): v for k, v in os.environ.items() if k.upper() in keep}; vals['PATH'] = ntpath.join(vals.get('SYSTEMROOT', 'C:\\Windows'), 'System32')
        else: vals = {k: v for k, v in os.environ.items() if k in ('HOME', 'TMPDIR', 'LANG')}; vals['PATH'] = os.defpath
        for k, v in vals.items(): env.insert(k, v)
        p = QProcess(self); p.setProcessEnvironment(env); self._rt = p
        def done(code, *_):
            out = bytes(p.readAllStandardOutput()).decode('utf-8', 'replace'); err = bytes(p.readAllStandardError()).decode('utf-8', 'replace')
            try:
                r = json.loads(out[out.index('{'):out.rindex('}') + 1]); ok = r.get('status') == 'PASS'
                self.rt_result.setText(('✔ Runtime check passed: ' if ok else '✖ Runtime check failed: ') +
                                       f"Python {r.get('python', '').split()[0]}, scikit-learn {r.get('sklearn')}, GDAL {r.get('gdal')}" +
                                       ('' if ok else f" · version differences: {r.get('mismatch')}"))
            except ValueError:
                self.rt_result.setText('✖ Runtime check failed. ' + (err.strip().splitlines()[-1] if err.strip() else f'exit code {code}'))
            self.log.appendPlainText('\n[runtime check]\n' + out + err); self._rt = None
        p.finished.connect(done); self.rt_result.setText('Checking the runtime …')
        p.start(str(exe), ['-I', str(HERE / 'runtime' / 'provera_runtime_m14.py')])

    def copy_diagnostics(self):
        QGuiApplication.clipboard().setText(self.versions + '\n' + self.rt_result.text() + '\n\n' + self.log.toPlainText())
        self.rt_result.setText(self.rt_result.text() + '  (copied to the clipboard)')

    def shutdown(self):
        self.m14.shutdown()
