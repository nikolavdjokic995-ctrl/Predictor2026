"""Predictor2026 standalone program (Windows): the same interface and computation as the QGIS plugin, without QGIS.

Started by Predictor2026.exe with the bundled validated runtime (python313\\pythonw.exe -I start.py). The interface runs here with PyQt6
(folder gui); every computation step runs in a separate process of the same runtime, exactly as in the QGIS plugin."""
import os, sys, traceback
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path[:0] = [str(BASE / 'gui'), str(BASE)]


def _log_error(text):
    d = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'Predictor2026'
    try:
        d.mkdir(parents=True, exist_ok=True); (d / 'standalone_error.log').write_text(text, encoding='utf-8')
    except OSError: pass
    return d / 'standalone_error.log'


def main():
    from PyQt6.QtCore import QCoreApplication, QSettings, Qt
    from PyQt6.QtGui import QIcon
    from PyQt6.QtWidgets import QApplication, QMessageBox
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)  # settings in %APPDATA%\Predictor2026, not in the registry
    QCoreApplication.setOrganizationName('Predictor2026'); QCoreApplication.setApplicationName('Predictor2026 standalone')
    app = QApplication(sys.argv); app.setWindowIcon(QIcon(str(BASE / 'Predictor2026' / 'icon.png')))
    try:
        import Predictor2026.inputs_tab as inputs_tab
        inputs_tab.STANDALONE = True
        from Predictor2026.dialog import Dialog

        class Main(Dialog):
            def keyPressEvent(self, e):  # Esc must not close the whole program
                if e.key() != Qt.Key.Key_Escape: super().keyPressEvent(e)

        w = Main(None, None)
        w.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.WindowMinMaxButtonsHint | Qt.WindowType.WindowCloseButtonHint)
        app.aboutToQuit.connect(w.shutdown)
        w.show()
    except Exception:
        f = _log_error(traceback.format_exc())
        QMessageBox.critical(None, 'Predictor2026', f'Predictor2026 could not start. Details: {f}'); return 1
    return app.exec()


if __name__ == '__main__':
    try: sys.exit(main())
    except Exception:
        _log_error(traceback.format_exc()); raise
