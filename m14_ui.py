"""Predictor2026 user interface (English): Setup, Inputs, Model check, Projection, Sensitivity.
QGIS Python never imports the numerical libraries; all computation runs in the isolated runtime via bridge.py."""
import json, os, ntpath, zipfile
from pathlib import Path
from .runtime_selection import select_executable
from . import runtime_manager as RM
from qgis.PyQt.QtCore import QProcess, QProcessEnvironment, QSettings, QUrl, QObject, pyqtSignal
from qgis.PyQt.QtGui import QDesktopServices
from qgis.PyQt.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGridLayout, QLabel, QLineEdit, QPushButton, QFileDialog, QGroupBox,
                                 QPlainTextEdit, QComboBox, QSpinBox, QProgressBar, QMessageBox, QTableWidget, QTableWidgetItem, QCheckBox, QScrollArea, QApplication)

YES = QMessageBox.Yes if hasattr(QMessageBox, 'Yes') else QMessageBox.StandardButton.Yes
PREFIX = 'Predictor2026/m14/'
SUB = {'check': 'model_check', 'project': 'projection', 'sensitivity': 'sensitivity', 'verify': 'inputs'}


def clean_path(text):
    t = (text or '').strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in '"\'': t = t[1:-1].strip()
    return t


def _windows_browser():
    """Executable of the user's default web browser (the program chosen for http links), independent of the .html file association."""
    import winreg, shlex
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Software\Microsoft\Windows\Shell\Associations\UrlAssociations\http\UserChoice') as k:
            prog = winreg.QueryValueEx(k, 'ProgId')[0]
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, prog + r'\shell\open\command') as k:
            cmd = winreg.QueryValueEx(k, '')[0]
        exe = shlex.split(cmd, posix=False)[0].strip('"')
        if Path(exe).is_file(): return exe
    except OSError: pass
    for base in (os.environ.get('PROGRAMFILES(X86)', ''), os.environ.get('PROGRAMFILES', '')):  # Microsoft Edge is present on every Windows 10/11
        exe = Path(base or 'C:\\') / 'Microsoft' / 'Edge' / 'Application' / 'msedge.exe'
        if exe.is_file(): return str(exe)
    return None


def open_in_browser(path):
    """Open an HTML report in a web browser even when .html files are associated with another program (e.g. Notepad)."""
    url = QUrl.fromLocalFile(str(Path(path).resolve()))
    if os.name == 'nt':
        exe = _windows_browser()
        if exe:
            r = QProcess.startDetached(exe, [url.toString()])
            if (r[0] if isinstance(r, tuple) else r): return  # PyQt6 returns (ok, pid)
    QDesktopServices.openUrl(url)


def wrap(text):
    lab = QLabel(text); lab.setWordWrap(True); return lab


class Runner(QObject):
    """Runs one M1.4 job at a time in the isolated runtime."""
    started = pyqtSignal(str)
    line = pyqtSignal(str, str)
    finished = pyqtSignal(str, int, object)

    def __init__(self, parent):
        super().__init__(parent); self.proc = None; self.mode = None; self.target = None; self._err = ''; self.stopped = False; self.last_log = ''

    def busy(self): return self.proc is not None

    def start(self, python, mode, project, target, plan):
        exe = select_executable(python, windows=os.name == 'nt')
        target.mkdir(parents=True, exist_ok=True)
        planf = target / 'M14_plan.json'; planf.write_text(json.dumps(plan, indent=1), encoding='utf-8')
        p = QProcess(self); env = QProcessEnvironment()
        if os.name == 'nt':
            allowed = {'SYSTEMROOT', 'WINDIR', 'USERPROFILE', 'LOCALAPPDATA', 'APPDATA', 'TEMP', 'TMP', 'COMSPEC'}
            values = {k.upper(): v for k, v in os.environ.items() if k.upper() in allowed}; values['PATH'] = ntpath.join(values.get('SYSTEMROOT', 'C:\\Windows'), 'System32')
        else:
            values = {k: v for k, v in os.environ.items() if k in {'HOME', 'USER', 'LOGNAME', 'LANG', 'LC_ALL', 'TMPDIR', 'TEMP', 'TMP'}}; values['PATH'] = os.defpath
        for k, v in values.items(): env.insert(k, v)
        for n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): env.insert(n, '1')
        env.insert('PYTHONWARNINGS', 'ignore')
        p.setProcessEnvironment(env); p.setWorkingDirectory(str(Path.home()))
        p.readyReadStandardError.connect(self._read)
        p.finished.connect(lambda code, *_: self._done(code)); p.errorOccurred.connect(lambda *_: self._done(-1) if self.proc is p else None)
        self.proc, self.mode, self.target, self._err, self.stopped = p, mode, target, '', False
        p.start(str(exe), ['-I', str(Path(__file__).resolve().parent / 'bridge.py'), 'm14', mode, str(Path(project).resolve()), str(target), str(planf)])
        self.started.emit(mode)

    def _read(self):
        if self.proc is None: return
        txt = bytes(self.proc.readAllStandardError()).decode('utf-8', 'replace'); self._err += txt
        for l in txt.splitlines():
            if l.startswith('M14 ') or 'Error' in l or 'Traceback' in l: self.line.emit(self.mode, l)

    def _done(self, code):
        p = self.proc
        if p is None: return
        self._read(); raw = bytes(p.readAllStandardOutput()).decode('utf-8', 'replace'); mode = self.mode
        self.proc = None; p.deleteLater(); res = None; self.last_log = self._err
        if self.target is not None and mode != 'verify':  # 1.9: complete record of the step next to its results
            try:
                Path(self.target).mkdir(parents=True, exist_ok=True)
                (Path(self.target) / 'execution_log.txt').write_text(f'step: {mode}\nexit code: {code}' + (' (stopped by the user)' if self.stopped else '')
                                                                     + '\n\n' + self._err + '\n' + raw, encoding='utf-8')
            except OSError: pass
        try: res = json.loads(raw.strip().splitlines()[-1])
        except (ValueError, IndexError): res = {'error_tail': self._err[-2000:]}
        self.finished.emit(mode, code, res)

    def stop(self):
        # the computation is one process (RF parallelism uses threads), so killing it ends all work
        if self.proc is not None: self.stopped = True; self.proc.kill(); self.proc.waitForFinished(5000)


class M14(QObject):
    """Owns the four M1.4 tabs and their shared state."""

    def __init__(self, dialog):
        super().__init__(dialog); self.d = dialog; self.s = QSettings(); self.run = Runner(self)
        self.run.line.connect(self._line); self.run.finished.connect(self._finished); self.run.started.connect(lambda m: self._busy(True))
        self.YES = YES; self.clean = clean_path
        self.setup = self._setup_tab()
        from .inputs_tab import InputsTab
        self.inp = InputsTab(self)
        self.check = self._job_tab('check'); self.proj = self._job_tab('project'); self.sens = self._job_tab('sensitivity')

    # ---------------------------------------------------------------- setup
    def _row(self, form, label, key, directory=False, filt='All files (*)'):
        row = QHBoxLayout(); e = QLineEdit(self.s.value(PREFIX + key, '', type=str)); row.addWidget(e, 1)
        def choose():
            v = QFileDialog.getExistingDirectory(self.d, label, clean_path(e.text())) if directory else QFileDialog.getOpenFileName(self.d, label, clean_path(e.text()), filt)[0]
            if v: e.setText(v)
        b = QPushButton('Browse…'); b.clicked.connect(choose); row.addWidget(b)
        e.editingFinished.connect(lambda: e.setText(clean_path(e.text())))
        e.textChanged.connect(lambda v: self.s.setValue(PREFIX + key, clean_path(v))); form.addRow(label, row); return e

    def _setup_tab(self):
        w = QWidget(); lay = QVBoxLayout(w)
        lay.addWidget(wrap('<b>Workflow:</b> 1 · Setup (runtime, output folder) → 2 · Inputs (maps and predictors) → 3 · Model check (how reliable is the model on your data?) '
                           '→ 4 · Projection (maps and class areas with uncertainty) → optional Sensitivity. Each step writes an HTML report you can open from its tab.'))
        g = QGroupBox('Computation environment'); f = QFormLayout(g); lay.addWidget(g)
        builtin = self._builtin_runtime()
        if os.name == 'nt':  # Windows: the validated portable runtime only (bundled, or installed once from Setup)
            self.python = QLineEdit(str(builtin) if builtin else ''); self.python.setVisible(False)
            self.rt_state = wrap(''); f.addRow(self.rt_state)
            row = QHBoxLayout()
            self.b_rt_dl = QPushButton(f'Download runtime (≈{RM.RUNTIME_SIZE_MB} MB)…'); self.b_rt_dl.clicked.connect(self.download_runtime); row.addWidget(self.b_rt_dl)
            self.b_rt_zip = QPushButton('Install from downloaded file…'); self.b_rt_zip.clicked.connect(self.install_runtime_file); row.addWidget(self.b_rt_zip)
            self.b_rt_cancel = QPushButton('Cancel'); self.b_rt_cancel.clicked.connect(self.cancel_runtime_download); row.addWidget(self.b_rt_cancel)
            row.addStretch(1); self.rt_buttons = QWidget(); self.rt_buttons.setLayout(row); f.addRow(self.rt_buttons)
            self.rt_bar = QProgressBar(); self.rt_bar.setRange(0, 100); f.addRow(self.rt_bar)
            self._dl = None; self._runtime_ui()
        else:  # other systems have no built-in runtime: a Python 3.13 environment from runtime/requirements-m14-sk191.txt
            self.python = self._row(f, 'Python 3.13 executable', 'python', filt='python (python*);;All files (*)')
            self.rt_state = wrap('Select the python of a Python 3.13 environment created from runtime/requirements-m14-sk191.txt.'); f.addRow(self.rt_state)
        # project widgets live on the Inputs tab
        self.project = QLineEdit(self.s.value(PREFIX + 'project', '', type=str))
        self.project.editingFinished.connect(lambda: self.project.setText(clean_path(self.project.text())))
        self.project.textChanged.connect(lambda v: self.s.setValue(PREFIX + 'project', clean_path(v)))
        self.b_verify = QPushButton('Check inputs'); self.b_verify.clicked.connect(self.check_inputs)
        self.inputs = wrap('Inputs not checked yet.')
        g = QGroupBox('Results'); f = QFormLayout(g); lay.addWidget(g)
        self.out = self._row(f, 'Output folder', 'out', directory=True)
        f.addRow(wrap('Each step writes to its own subfolder: <code>model_check</code>, <code>projection</code>, <code>sensitivity</code>.'))
        g = QGroupBox('Options'); f = QFormLayout(g); lay.addWidget(g)
        self.qm = QComboBox(); self.qm.addItems(['CTMC with predictors (recommended)', 'Baseline CTMC (trend only)'])
        self.qm.setToolTip('How the amount of change is computed. "CTMC with predictors": transition rates depend on your continuous predictors and on the '
                           'land-cover pattern (validated: smaller change-count error in 93 of 105 independent checks). "Baseline CTMC": one rate per transition.')
        self.qm.setCurrentIndex(self.s.value(PREFIX + 'qm', 0, type=int)); self.qm.currentIndexChanged.connect(lambda i: self.s.setValue(PREFIX + 'qm', i))
        f.addRow('Quantities', self.qm)
        self.rf = QComboBox(); self.rf.addItems(['Validated parameters (recommended, fast)', 'Tune with TPE (slow, hours)']); self.rf.setCurrentIndex(self.s.value(PREFIX + 'rf', 0, type=int))
        self.rf.currentIndexChanged.connect(lambda i: self.s.setValue(PREFIX + 'rf', i)); f.addRow('Random forest', self.rf)
        self.trials = QSpinBox(); self.trials.setRange(10, 500); self.trials.setValue(self.s.value(PREFIX + 'trials', 200, type=int)); self.trials.valueChanged.connect(lambda v: self.s.setValue(PREFIX + 'trials', v))
        f.addRow('TPE trials', self.trials)
        self.cores = QSpinBox(); self.cores.setRange(1, 128); self.cores.setValue(self.s.value(PREFIX + 'cores', max(1, (os.cpu_count() or 2) - 1), type=int))
        self.cores.valueChanged.connect(lambda v: self.s.setValue(PREFIX + 'cores', v)); f.addRow('CPU cores', self.cores)
        lay.addStretch(1)
        return w

    # ---------------------------------------------------------------- runtime
    @staticmethod
    def _builtin_runtime():
        """Validated portable runtime (python.org embeddable CPython 3.13.17 + pinned packages): in the plugin folder or installed from Setup."""
        return RM.find()

    def _runtime_ui(self, note=''):
        exe = RM.find(); self.python.setText(str(exe) if exe else '')
        busy = self._dl is not None
        if exe:
            d = Path(exe).parent
            if d == RM.HERE.parent / 'py313':
                where, other = 'inside the program folder', 'other Python installations on this computer are not used'
            elif d == RM.HERE / 'runtime' / 'python313':
                where, other = 'inside the plugin folder', 'other Python installations (including the one of QGIS) are not used'
            else:
                where, other = f'in {d}', 'other Python installations (including the one of QGIS) are not used'
            self.rt_state.setText('✔ Built-in runtime ready: Python 3.13.17 with the validated scientific packages, ' + where + '. '
                                  'Works offline; ' + other + '.' + (f' {note}' if note else ''))
        else:
            self.rt_state.setText((note + '<br>' if note else '') +
                f'The computation runtime (Python 3.13.17 with the validated scientific packages, ≈{RM.RUNTIME_SIZE_MB} MB) is needed once. '
                'Click <b>Download runtime</b>, or download <code>' + RM.RUNTIME_FILE + '</code> from the GitHub release yourself and click '
                f'<b>Install from downloaded file</b>. It is checked against its SHA-256, installed for your user only in <code>{RM.user_root()}</code> '
                '(no administrator rights, nothing in the registry or PATH) and kept when the plugin is updated.')
        self.rt_buttons.setVisible(not exe); self.b_rt_dl.setEnabled(not busy); self.b_rt_zip.setEnabled(not busy)
        self.b_rt_cancel.setVisible(busy); self.rt_bar.setVisible(busy)

    def download_runtime(self):
        dest = RM.user_root().parent / RM.RUNTIME_FILE
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            self.rt_bar.setValue(0); self._dl = RM.Downloader(RM.RUNTIME_URL, dest, self._dl_progress, lambda ok, msg: self._dl_done(ok, msg, dest))
        except OSError as e:
            self._dl = None; self._runtime_ui(f'✖ Download could not start: {e}'); return
        self._runtime_ui('Downloading…')

    def _dl_progress(self, got, total):
        if total > 0: self.rt_bar.setValue(int(100 * got / total))
        self.rt_bar.setFormat(f'{got / 1e6:.0f} / {total / 1e6:.0f} MB' if total > 0 else f'{got / 1e6:.0f} MB')

    def cancel_runtime_download(self):
        if self._dl: self._dl.cancel()

    def _dl_done(self, ok, msg, dest):
        self._dl = None
        if not ok: self._runtime_ui(f'✖ Download failed: {msg} You can download the file in a web browser and use “Install from downloaded file”.'); return
        self._install(dest, remove_after=True)

    def install_runtime_file(self):
        f, _ = QFileDialog.getOpenFileName(self.d, 'Runtime package', str(Path.home() / 'Downloads'), 'Runtime zip (*.zip)')
        if f: self._install(Path(f))

    def _install(self, zip_path, remove_after=False):
        self.rt_state.setText('Checking and installing the runtime…'); QApplication.processEvents()
        try:
            exe = RM.install_zip(zip_path)
            note = ''
        except (OSError, ValueError, zipfile.BadZipFile) as e:
            exe = None; note = f'✖ {e}'
        if remove_after:
            try: Path(zip_path).unlink()
            except OSError: pass
        self._runtime_ui(note)

    def check_inputs(self):
        if self.inp.dirty and not self.inp.save(): return
        self.start('verify')

    # ---------------------------------------------------------------- job tabs
    def _job_tab(self, mode):
        w = QWidget(); outer = QVBoxLayout(w); t = {'w': w}
        text = {'check': ('Model check on your history', 'Runs the model as if standing in earlier years and compares its predictions with maps you already have '
                          '(rolling-origin hindcast with frozen predictions). It tells you whether the model places change better than chance on your data '
                          'and how far quantities can be off. Typical run time: 5–20 minutes.', 'Run model check'),
                'project': ('Projection', 'Projects land use for the target years of your project. You get a map of the most likely arrangement, a map of the '
                            'relative change suitability (a ranking, not a calibrated probability), and the expected area of every class with 50% and 90% uncertainty bands. Typical run time: 5–15 minutes.', 'Run projection'),
                'sensitivity': ('Sensitivity analysis (optional)', 'Repeats the projection leaving out one predictor or one calibration map at a time, and maps where '
                                'the projected change is robust. Run time grows with the number of predictors (about one projection per variant).', 'Run sensitivity analysis')}[mode]
        h = QLabel(f'<b>{text[0]}</b>'); outer.addWidget(h); outer.addWidget(wrap(text[1]))
        if mode == 'sensitivity':
            row = QHBoxLayout(); t['fam_p'] = QCheckBox('Leave one predictor out'); t['fam_c'] = QCheckBox('Leave one calibration map out')
            for c in (t['fam_p'], t['fam_c']): c.setChecked(True); row.addWidget(c)
            row.addStretch(1); outer.addLayout(row)
        row = QHBoxLayout(); t['go'] = QPushButton(text[2]); t['go'].clicked.connect(lambda: self.start(mode)); row.addWidget(t['go'])
        t['stop'] = QPushButton('Stop'); t['stop'].setEnabled(False); t['stop'].clicked.connect(self.stop); row.addWidget(t['stop']); row.addStretch(1); outer.addLayout(row)
        t['bar'] = QProgressBar(); t['bar'].setRange(0, 1); t['bar'].setTextVisible(False); outer.addWidget(t['bar'])
        t['state'] = wrap('Ready.'); outer.addWidget(t['state'])
        if mode in ('project', 'sensitivity'):
            t['table'] = QTableWidget(0, 0); t['table'].setEditTriggers(QTableWidget.NoEditTriggers if hasattr(QTableWidget, 'NoEditTriggers') else QTableWidget.EditTrigger.NoEditTriggers)
            outer.addWidget(t['table'], 2)
        t['log'] = QPlainTextEdit(); t['log'].setReadOnly(True); t['log'].setMaximumBlockCount(500); outer.addWidget(t['log'], 1)
        row = QHBoxLayout()
        b = QPushButton('Open HTML report'); b.clicked.connect(lambda: self.open_report(mode)); row.addWidget(b)
        qgis_app = getattr(self.d, 'iface', None) is not None  # standalone program: no QGIS map canvas
        if mode == 'project' and qgis_app: b = QPushButton('Add maps to QGIS'); b.clicked.connect(lambda: self.add_layers('projection', ('M14_projection_', 'M14_change_suitability_'))); row.addWidget(b)
        if mode == 'sensitivity' and qgis_app: b = QPushButton('Add agreement maps to QGIS'); b.clicked.connect(lambda: self.add_layers('sensitivity', ('M14_agreement_', 'M14_change_frequency_'))); row.addWidget(b)
        b = QPushButton('Open folder'); b.clicked.connect(lambda: self.open_path(self.folder(mode))); row.addWidget(b); row.addStretch(1); outer.addLayout(row)
        return t

    def tabs(self):
        return [(self.setup, '1 · Setup'), (self.inp, '2 · Inputs'), (self.check['w'], '3 · Model check'), (self.proj['w'], '4 · Projection'), (self.sens['w'], '5 · Sensitivity')]

    def folder(self, mode): return Path(clean_path(self.out.text()) or '.') / SUB[mode]

    def _tab(self, mode): return {'check': self.check, 'project': self.proj, 'sensitivity': self.sens}.get(mode)

    # ---------------------------------------------------------------- running
    def start(self, mode):
        if self.run.busy(): QMessageBox.information(self.d, 'Predictor2026', 'Another step is still running.'); return
        py, project, out = clean_path(self.python.text()), clean_path(self.project.text()), clean_path(self.out.text())
        if mode != 'verify' and self.inp.dirty:
            if QMessageBox.question(self.d, 'Predictor2026', 'The project has unsaved changes on the Inputs tab. Save them now?') != YES or not self.inp.save(): return
            project = clean_path(self.project.text())
        missing = [n for n, ok in (('Python executable (1 · Setup)', py and Path(py).is_file()), ('project file (2 · Inputs)', project and Path(project).is_file()), ('output folder (1 · Setup)', bool(out))) if not ok]
        if missing: QMessageBox.warning(self.d, 'Predictor2026', 'Please set the ' + ', '.join(missing) + '.'); return
        target = self.folder(mode)
        if mode != 'verify' and target.exists() and any(target.iterdir()):
            if QMessageBox.question(self.d, 'Predictor2026', f'The folder {target} already holds results of an earlier run. They will be replaced. Continue?') != YES: return
            import shutil
            for f in list(target.iterdir()):  # only Predictor2026 outputs in its own subfolder
                if f.is_file() and (f.name.startswith(('M14_', 'transition_matrix_', 'change_from_to_')) or f.name in (
                        'class_area_summary.csv', 'quantity_coefficients.csv', 'validation_metrics.csv', 'feature_importance.csv',
                        'run_configuration.json', 'execution_log.txt')): f.unlink()
                elif f.is_dir() and f.name in ('hindcast', 'variants'): shutil.rmtree(f, ignore_errors=True)
        plan = {'workers': int(self.cores.value()), 'quantity_model': 'covariate' if self.qm.currentIndex() == 0 else 'baseline'}
        if self.rf.currentIndex() == 1: plan.update({'tpe': True, 'tpe_trials': int(self.trials.value())})
        if mode == 'sensitivity':
            fam = [n for n, c in (('predictors', self.sens['fam_p']), ('calibration', self.sens['fam_c'])) if c.isChecked()]
            if not fam: QMessageBox.warning(self.d, 'Predictor2026', 'Select at least one sensitivity family.'); return
            plan['families'] = fam
        try: self.run.start(py, mode, project, target, plan)
        except (ValueError, OSError) as e: QMessageBox.warning(self.d, 'Predictor2026', str(e)); return
        t = self._tab(mode)
        if t: t['log'].clear(); t['state'].setText('Running…')
        else: self.inputs.setText('Checking inputs…')

    def _busy(self, on):
        for t in (self.check, self.proj, self.sens):
            t['go'].setEnabled(not on); t['stop'].setEnabled(on and self._tab(self.run.mode) is t)
            t['bar'].setRange(0, 0 if (on and self._tab(self.run.mode) is t) else 1)
        self.b_verify.setEnabled(not on)

    def stop(self):
        if self.run.busy() and QMessageBox.question(self.d, 'Predictor2026', 'Stop the running step? Partial results are not valid.') == YES: self.run.stop()

    def _line(self, mode, text):
        t = self._tab(mode)
        if t: t['log'].appendPlainText(text)

    def _finished(self, mode, code, res):
        self._busy(False); t = self._tab(mode)
        if self.run.stopped:
            (t['state'] if t else self.inputs).setText('Stopped by the user. The results in this folder are incomplete; run the step again.'); return
        if code != 0:
            msg = 'Failed (exit code %s). ' % code + (res.get('error_tail', '').strip().splitlines()[-1] if res and res.get('error_tail', '').strip() else 'See the log above.')
            (t['state'] if t else self.inputs).setText(msg); return
        if mode == 'verify': self._show_inputs(); return
        if mode == 'check': self._show_check()
        elif mode == 'project': self._show_project()
        else: self._show_sensitivity()

    # ---------------------------------------------------------------- results
    def _json(self, mode, name):
        f = self.folder(mode) / name
        try: return json.loads(f.read_text(encoding='utf-8'))
        except (OSError, ValueError): return None

    def _show_inputs(self):
        r = self._json('verify', 'M14_inputs.json')
        if not r: self.inputs.setText('Inputs checked, but the summary could not be read.'); return
        warn = ''.join(f'<br>⚠ {w}' for w in r.get('warnings', []))
        self.inputs.setText(f"✔ Inputs are valid: {len(r['years'])} maps ({r['years'][0]}–{r['years'][-1]}), {len(r['classes'])} classes, "
                            f"{r['domain_cells']:,} cells of {r['cell_size_m']:g} m, {len(r['predictors'])} predictors, targets {', '.join(map(str, r['targets']))}. "
                            + (f"Check horizon {r['eval_horizon']} years" if r.get('eval_horizon') else 'Unequal map intervals (checks use consecutive map pairs)') + f", {r['check_folds']} check folds available."
                            + (f" Validation: {r['validation']['origin']} → {r['validation']['target']} ({'your choice' if r['validation']['source'] == 'user' else 'suggested'})." if (r.get('validation') or {}).get('origin') else '') + warn)

    def _show_check(self):
        r = self._json('check', 'M14_check_report.json'); t = self.check
        if not r: t['state'].setText('Finished, but the report could not be read.'); return
        if r.get('verdict') == 'NOT_CHECKABLE': t['state'].setText('Not checkable: ' + r.get('warning', '')); return
        s = r['summary']; yn = lambda v: 'YES' if v else 'NO'
        lat = [f for f in r['folds'] if f.get('role') == 'validation' and 'K2_FoM' in f]
        val = ''
        if lat:
            f = lat[-1]; o, tt = f['fold'].split('_')[1:3]
            val = (f"<b>Independent validation {o} → {tt}</b> (map {tt} predicted from maps up to {o} only): Figure of Merit {f['K2_FoM']:.3f} vs {f['K2_FoM_random']:.3f} random, "
                   f"change AUC {f['K1_auc']:.2f}, predicted / observed number of changes {f['K4_ratio']:.2f}.<br>")
        t['state'].setText(val + f"<b>Location better than random in every fold: {yn(s['location_pass_all'])}</b> "
                           f"(median Figure of Merit {s['median_FoM']:.3f} vs {s['median_FoM_random']:.3f} for random placement; median change AUC {s['median_auc']:.2f}).<br>"
                           f"Quantities within tolerance in every fold: {yn(s['quantity_pass_all'])}. "
                           f"The 90% quantity band contained the observed class area in {100 * (s['envelope_coverage_90'] or 0):.0f}% of {s['envelope_checks']} checks.<br>"
                           f"Open the HTML report for the fold-by-fold table.")

    def _show_project(self):
        r = self._json('project', 'M14_project_report.json'); t = self.proj
        if not r or r.get('status') not in ('COMPLETED', 'PARTIAL'): t['state'].setText('Projection did not complete: ' + str((r or {}).get('status'))); return
        rows = [(x['target'], c) for x in r['targets_out'] if 'classes' in x for c in x['classes']]
        tab = t['table']; cols = ['Target', 'Class', 'Name', 'Origin cells', 'Expected', '50% band', '90% band', 'Note']; tab.setColumnCount(len(cols)); tab.setHorizontalHeaderLabels(cols); tab.setRowCount(len(rows))
        for i, (yr, c) in enumerate(rows):
            note = ('rare, unchanged; ' if c['rare_persistent'] else '') + ('band may be too narrow' if c['narrow_warning'] else '')
            for j, v in enumerate([yr, c['code'], c.get('name', ''), f"{c['origin_cells']:,}", f"{c['expected']:,.0f}", f"{c['low50']:,.0f} – {c['high50']:,.0f}", f"{c['low90']:,.0f} – {c['high90']:,.0f}", note]):
                tab.setItem(i, j, QTableWidgetItem(str(v)))
        tab.resizeColumnsToContents()
        parts = [f"{x['target']}: {x['quota_changes']:,} cells change (90% band {x['total_change_90'][0]:,.0f}–{x['total_change_90'][1]:,.0f})" for x in r['targets_out'] if 'classes' in x]
        warn = sorted({w.split(':')[0] for x in r['targets_out'] for w in x.get('warnings', [])})
        head = '<b>Projection completed.</b> ' if r['status'] == 'COMPLETED' else f"<b>Projection only partly completed: allocation failed for {', '.join(map(str, r.get('failed_targets', [])))}.</b> "
        t['state'].setText(head + '; '.join(parts) + ('<br>⚠ ' + ', '.join(warn) + ' — see the report.' if warn else ''))

    def _show_sensitivity(self):
        r = self._json('sensitivity', 'M14_sensitivity_report.json'); t = self.sens
        if not r: t['state'].setText('Finished, but the report could not be read.'); return
        rows = [(x['target'], v) for x in r['targets_out'] for v in x['variants']]
        tab = t['table']; cols = ['Target', 'Family', 'Left out', 'Changing cells', 'Nominal changes reproduced', 'Δ Brier (CV)', 'Status']; tab.setColumnCount(len(cols)); tab.setHorizontalHeaderLabels(cols); tab.setRowCount(len(rows))
        for i, (yr, v) in enumerate(rows):
            rep = v.get('nominal_changes_reproduced')
            for j, val in enumerate([yr, v['family'], v['left_out'], v.get('changed_cells', ''), '' if rep is None else f'{rep:.2f}', '' if 'delta_brier_cv' not in v else f"{v['delta_brier_cv']:+.5f}", v.get('status', 'OK')]):
                tab.setItem(i, j, QTableWidgetItem(str(val)))
        tab.resizeColumnsToContents()
        t['state'].setText('<b>Sensitivity analysis completed.</b> ' + '; '.join(f"{x['target']}: {100 * (x['robust_change_share'] or 0):.0f}% of projected changes are reproduced by every variant" for x in r['targets_out']))

    def open_report(self, mode):
        f = self.folder(mode) / {'check': 'M14_check_report.html', 'project': 'M14_project_report.html', 'sensitivity': 'M14_sensitivity_report.html'}[mode]
        if f.is_file(): open_in_browser(f)
        else: QMessageBox.information(self.d, 'Predictor2026', 'No report yet for this step.')

    def add_layers(self, sub, prefixes):
        d = Path(clean_path(self.out.text()) or '.') / sub; iface = getattr(self.d, 'iface', None)
        files = [f for p in prefixes for f in sorted(d.glob(p + '*.tif'))]
        if not files or iface is None: QMessageBox.information(self.d, 'Predictor2026', 'No maps found yet.'); return
        for f in files:
            lyr = iface.addRasterLayer(str(f), f.stem)
            q = f.with_suffix('.qml')
            if lyr is not None and q.is_file():
                try: lyr.loadNamedStyle(str(q)); lyr.triggerRepaint()
                except Exception: pass  # nosec

    def open_path(self, path):
        if Path(path).exists(): QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        else: QMessageBox.information(self.d, 'Predictor2026', f'{path} does not exist yet.')

    def shutdown(self):
        self.run.stop()
        if getattr(self, '_inst', None) is not None: self._inst.kill()

    def shutdown(self):
        """Called when the dialog closes or the plugin unloads: no computation keeps running in the background."""
        if self.run.busy(): self.run.stop()
