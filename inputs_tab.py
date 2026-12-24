"""Predictor2026 'Inputs' tab: a structured project editor (historical LULC maps, static predictors, dynamic predictors,
target years). Writes a schema 2.0 project JSON; the isolated runtime verifies it ('Check inputs')."""
import json, math, re
from pathlib import Path
from qgis.PyQt.QtCore import Qt, QTimer
from qgis.PyQt.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, QLineEdit, QPushButton, QFileDialog, QTableWidget,
                                 QTableWidgetItem, QComboBox, QSpinBox, QCheckBox, QMessageBox, QScrollArea, QHeaderView, QPlainTextEdit, QInputDialog)

RASTERS = 'Rasters (*.tif *.tiff *.TIF *.TIFF);;All files (*)'
IRR_AREA = 'whole_domain_irreversible'
DEFAULT = {'schema_version': '2.0', 'methodology_version': '1.1', 'model_profile': 'reference_v1', 'execution': {'workers': 'auto'}, 'workflow': 'all',
           'sensitivity': [], 'constraints': {'restriction_areas': [], 'transition_rules': []}}
NOEDIT = QTableWidget.NoEditTriggers if hasattr(QTableWidget, 'NoEditTriggers') else QTableWidget.EditTrigger.NoEditTriggers
ITEM_EDIT = Qt.ItemIsEditable if hasattr(Qt, 'ItemIsEditable') else Qt.ItemFlag.ItemIsEditable
STRETCH = QHeaderView.Stretch if hasattr(QHeaderView, 'Stretch') else QHeaderView.ResizeMode.Stretch
TOCONTENT = QHeaderView.ResizeToContents if hasattr(QHeaderView, 'ResizeToContents') else QHeaderView.ResizeMode.ResizeToContents


def year_from_name(name):
    m = re.findall(r'(?<!\d)(19\d{2}|20\d{2}|21\d{2})(?!\d)', Path(name).stem)
    return int(m[-1]) if m else None


def eval_horizon(years):
    """Same rule as prediktor_m14.pipeline.eval_horizon: h = None for unequal map intervals."""
    gaps = [b - a for a, b in zip(years, years[1:])]; d = min(gaps)
    if len(years) >= 3 and len(set(gaps)) > 1: return d, None
    return d, d * math.ceil(6 / d)


def check_folds(years):
    """Same rule as the model check (prediktor_m14.pipeline.dev_folds)."""
    if len(years) < 3: return []
    d, h = eval_horizon(years)
    if h is None: return [(years[i - 1], years[i]) for i in range(2, len(years))][-4:]
    out = []; o = years[-1] - h
    while o - d >= years[0] and len(out) < 4:
        if o in years and o + h in years: out.append((o, o + h))
        o -= max(2, d)
    return sorted(out)


def suggested_validation(years):
    """Same rule as prediktor_m14.pipeline.suggested_validation."""
    f = check_folds(years); last = [x for x in f if x[1] == years[-1]] if years else []
    return (last or f or [None])[-1]


def wrap(t):
    l = QLabel(t); l.setWordWrap(True); return l


STANDALONE = False  # set by the standalone program (start.py): no QGIS layers


def qgis_rasters():
    """(name, file path) of the file-based raster layers currently loaded in QGIS."""
    if STANDALONE: return []
    try:
        from qgis.core import QgsProject, QgsRasterLayer
    except ImportError:
        return []
    out = []
    for lyr in QgsProject.instance().mapLayers().values():
        if isinstance(lyr, QgsRasterLayer) and lyr.providerType() == 'gdal':
            src = lyr.source().split('|')[0]
            if Path(src).is_file(): out.append((lyr.name(), src))
    return sorted(out, key=lambda x: x[0].lower())


class RasterCell(QWidget):
    """Raster chooser for one table row: pick a raster layer loaded in QGIS or browse for a file."""

    def __init__(self, tab, path='', band=1):
        super().__init__(); self.tab = tab; self.band = int(band or 1)
        h = QHBoxLayout(self); h.setContentsMargins(0, 0, 0, 0); h.setSpacing(2)
        self.combo = QComboBox(); self.combo.setEditable(True); self.combo.setInsertPolicy(QComboBox.NoInsert if hasattr(QComboBox, 'NoInsert') else QComboBox.InsertPolicy.NoInsert)
        self.combo.lineEdit().setPlaceholderText('click Browse… to choose a raster file' if STANDALONE else 'choose a layer loaded in QGIS (▼) or Browse…'); self.combo.setMinimumWidth(220)
        b = QPushButton('Browse…'); b.setToolTip('Choose a raster file on your computer'); b.clicked.connect(self.browse)
        h.addWidget(self.combo, 1); h.addWidget(b)
        self._fill(); self.set_path(path)
        self.combo.activated.connect(self._picked); self.combo.lineEdit().editingFinished.connect(self._typed)
        sp = self.combo.showPopup
        self.combo.showPopup = lambda: (self._fill(keep=True), sp())

    def _fill(self, keep=False):
        cur = self.path() if keep else ''
        self.combo.blockSignals(True); self.combo.clear()
        for name, src in qgis_rasters(): self.combo.addItem(name, src); self.combo.setItemData(self.combo.count() - 1, src, Qt.ToolTipRole if hasattr(Qt, 'ToolTipRole') else Qt.ItemDataRole.ToolTipRole)
        self.combo.setCurrentIndex(-1); self.combo.setEditText(cur); self.combo.blockSignals(False)

    def _picked(self, i):
        src = self.combo.itemData(i) if i >= 0 else None
        if not src: self.set_path(self.last); return  # never clear an existing path by closing the list
        self.set_path(self.tab._store(src)); self.tab._raster_chosen(self, src)

    def _typed(self):
        t = self.combo.currentText().strip()
        if t: self.last = t
        elif self.last: self.combo.setEditText(self.last)  # an emptied field keeps the previous path; use Remove selected to drop a row
        self.tab._touch()

    def browse(self):
        start = str(self.tab._resolve(self.path()).parent) if self.path() else str(self.tab._base())
        f, _ = QFileDialog.getOpenFileName(self, 'Choose raster', start, RASTERS)
        if f: self.set_path(self.tab._store(f)); self.tab._raster_chosen(self, f)

    def set_path(self, p):
        p = '' if p is None else str(p); self.last = p; self.combo.setEditText(p); self.combo.setToolTip(p)

    def path(self):
        return self.tab.ctl.clean(self.combo.currentText().strip())


class InputsTab(QWidget):
    def __init__(self, ctl):
        super().__init__(); self.ctl = ctl; self.extra = dict(DEFAULT); self.dirty = False
        outer = QVBoxLayout(self); sc = QScrollArea(); sc.setWidgetResizable(True); outer.addWidget(sc); body = QWidget(); sc.setWidget(body); lay = QVBoxLayout(body)
        # project file
        g = QGroupBox('Project file'); v = QVBoxLayout(g); lay.addWidget(g)
        row = QHBoxLayout(); self.path = ctl.project; row.addWidget(QLabel('Project (JSON)')); row.addWidget(self.path, 1)
        self.path.setPlaceholderText('Click “New project…” to start, or “Open…” to load an existing project')
        for text, fn in (('New project…', self.new_project), ('Open…', self.open), ('Save', self.save), ('Save as…', lambda: self.save(ask=True))):
            b = QPushButton(text); b.clicked.connect(fn); row.addWidget(b)
        v.addLayout(row)
        row = QHBoxLayout(); row.addWidget(QLabel('Project name')); self.name = QLineEdit(); self.name.textEdited.connect(self._touch); row.addWidget(self.name, 1)
        ctl.b_verify.setParent(None); row.addWidget(ctl.b_verify); v.addLayout(row); v.addWidget(ctl.inputs)
        v.addWidget(wrap('All rasters must share one grid (same CRS, extent, square pixel size) with NoData outside the study area. '
                         'Relative paths are stored when files are inside the project folder.'))
        # A: LULC maps
        g = QGroupBox('A · Historical land-use / land-cover maps'); v = QVBoxLayout(g); lay.addWidget(g)
        v.addWidget(wrap('Click <b>Add row</b>, type the year and choose the map: ' + ('a raster file (<b>Browse…</b>). ' if STANDALONE else 'a raster layer already loaded in QGIS or a file (<b>Browse…</b>). ') +
                         'Maps may have unequal time gaps. All maps calibrate the projection, which starts from the newest map. The model check predicts '
                         'known maps from earlier ones; the <b>validation period</b> below sets which run is reported as the independent validation.'))
        self.lulc = self._table(['Year', 'Map (raster)'], editable=(0,), raster=1); v.addWidget(self.lulc)
        row = QHBoxLayout()
        for text, fn in (('Add row', lambda: self.add_row(self.lulc)), ('Add several files…', self.add_lulc), ('Remove selected', lambda: self._remove(self.lulc))):
            b = QPushButton(text); b.clicked.connect(fn); row.addWidget(b)
        row.addStretch(1); v.addLayout(row); self.roles = wrap(''); v.addWidget(self.roles)
        row = QHBoxLayout(); row.addWidget(QLabel('<b>Validation period</b>'))
        self.val_mode = QComboBox(); self.val_mode.addItems(['Suggested', 'Choose']); row.addWidget(self.val_mode)
        row.addWidget(QLabel('from (last map used for calibration)')); self.val_o = QComboBox(); row.addWidget(self.val_o)
        row.addWidget(QLabel('to (map to predict)')); self.val_t = QComboBox(); row.addWidget(self.val_t); row.addStretch(1); v.addLayout(row)
        v.addWidget(wrap('<i>Suggested</i> = the newest map predicted over the standard check horizon. With <i>Choose</i> you can, for example, validate '
                         'over a longer period. Maps after the “from” year are hidden from the calibration of the validation run; the projection always uses all maps. '
                         'Decide the period before looking at the results.'))
        self.val_mode.currentIndexChanged.connect(self._val_changed); self.val_o.currentIndexChanged.connect(self._val_changed)
        self.val_t.currentIndexChanged.connect(lambda *_: (self._touch(), self.update_roles())); self._val_saved = None
        self.lulc.itemChanged.connect(lambda *_: (self._touch(), self.update_roles()))
        # B: static predictors
        g = QGroupBox('B · Static predictors (do not change over time)'); v = QVBoxLayout(g); lay.addWidget(g)
        v.addWidget(wrap('For example elevation, slope, distance to rivers or roads. Click <b>Add row</b>, choose the raster and give a short ID '
                         '(no spaces; filled in from the layer name). <i>Kind</i>: continuous values or categories (e.g. soil type).'))
        self.static = self._table(['ID', 'Kind', 'Raster'], editable=(0,), combo={1: ['continuous', 'categorical']}, raster=2); v.addWidget(self.static)
        row = QHBoxLayout()
        for text, fn in (('Add row', lambda: self.add_row(self.static)), ('Add several files…', self.add_static), ('Remove selected', lambda: self._remove(self.static))):
            b = QPushButton(text); b.clicked.connect(fn); row.addWidget(b)
        row.addStretch(1); v.addLayout(row)
        # C: dynamic predictors
        g = QGroupBox('C · Dynamic predictors (change over time, optional)'); v = QVBoxLayout(g); lay.addWidget(g)
        v.addWidget(wrap('One row per raster. <b>Observed</b> rasters describe past years and are used for training and for the model check; '
                         '<b>Projection</b> rasters describe a target year (e.g. population projections) and are used only for the projection. '
                         '<i>Available since</i> is the year the projection was available; it must not be later than the last LULC map. '
                         'Without a projection for a target year, the last observed raster is used.'))
        v.addWidget(wrap('Use the same ID for all years of one predictor (e.g. <i>population</i> for 2000, 2010 and 2020).'))
        self.dyn = self._table(['ID', 'Kind', 'Year', 'Type', 'Raster', 'Available since'], editable=(0, 2, 5),
                               combo={1: ['continuous', 'categorical'], 3: ['observed', 'projection']}, raster=4); v.addWidget(self.dyn)
        row = QHBoxLayout()
        for text, fn in (('Add row', lambda: self.add_row(self.dyn)), ('Add several files…', lambda: self.add_dynamic('observed')),
                         ('Remove selected', lambda: self._remove(self.dyn))):
            b = QPushButton(text); b.clicked.connect(fn); row.addWidget(b)
        row.addStretch(1); v.addLayout(row)
        self.link = QCheckBox('For LULC years without an observed raster, use the nearest earlier observation'); self.link.setChecked(True); self.link.toggled.connect(self._touch)
        v.addWidget(self.link)
        # D: targets
        g = QGroupBox('D · Target years'); v = QVBoxLayout(g); lay.addWidget(g)
        row = QHBoxLayout(); row.addWidget(QLabel('Years to project (comma-separated)')); self.targets = QLineEdit(); self.targets.setPlaceholderText('e.g. 2030, 2040, 2050')
        self.targets.textEdited.connect(self._touch); row.addWidget(self.targets, 1); v.addLayout(row)
        v.addWidget(wrap('The uncertainty bands are calibrated for 6-year horizons; longer horizons are reported with a warning.'))
        # E: constraints (advanced)
        g = QGroupBox('E · Constraints (optional)'); v = QVBoxLayout(g); lay.addWidget(g)
        row = QHBoxLayout(); row.addWidget(QLabel('Classes that cannot change into other classes')); self.irrev = QLineEdit()
        self.irrev.setPlaceholderText('class codes, comma-separated (e.g. built-up: 190 in GLC_FCS30D, 111–142 in CORINE)'); self.irrev.textEdited.connect(self._touch)
        row.addWidget(self.irrev, 1); v.addLayout(row)
        v.addWidget(wrap('Use this for classes that physically do not turn into other classes over the study period (typically built-up land). '
                         'The rule applies to the whole study area and to both the amount and the location of change; cells may still change INTO these classes. '
                         'Decide on physical grounds, not on how the results look.'))
        v.addWidget(wrap('Other restriction areas and transition rules (advanced, project JSON format):'))
        self.constraints = QPlainTextEdit(); self.constraints.setMaximumHeight(90); self.constraints.textChanged.connect(self._touch); v.addWidget(self.constraints)
        lay.addStretch(1)
        if self.path.text().strip() and Path(self.ctl.clean(self.path.text())).is_file(): self.load(self.ctl.clean(self.path.text()), quiet=True)
        else: self.new(confirm=False)

    # ------------------------------------------------------------ table helpers
    def _table(self, cols, editable=(), combo=None, raster=None):
        t = QTableWidget(0, len(cols)); t.setHorizontalHeaderLabels(cols); t.setMinimumHeight(150); t._editable = editable; t._combo = combo or {}; t._raster = raster
        hh = t.horizontalHeader(); t.verticalHeader().setDefaultSectionSize(30)
        for i, c in enumerate(cols):
            if i == raster: hh.setSectionResizeMode(i, STRETCH)
            elif c in ('Kind', 'Type', 'Available since'): hh.setSectionResizeMode(i, TOCONTENT)
            elif c == 'ID': t.setColumnWidth(i, 170)
            elif c == 'Year': t.setColumnWidth(i, 70)
        return t

    def add_row(self, t):
        if t is self.lulc: vals = ['', '']
        elif t is self.static: vals = ['', 'continuous', '']
        else:
            last = max(self.lulc_years() or [0]) or ''
            vals = ['', 'continuous', '', 'observed', '', '']
            if t.rowCount():  # continue the predictor of the previous row
                vals[0], vals[1] = self._get(t, t.rowCount() - 1, 0), self._get(t, t.rowCount() - 1, 1)
        self._add_row(t, vals); self._touch(); t.scrollToBottom()
        w = t.cellWidget(t.rowCount() - 1, t._raster); w.combo.setFocus()

    def _raster_chosen(self, cell, src):
        """Fill an empty year or ID from the chosen layer or file name."""
        for t in (self.lulc, self.static, self.dyn):
            for r in range(t.rowCount()):
                if t.cellWidget(r, t._raster) is not cell: continue
                name = Path(src).stem
                if t is self.lulc and not self._get(t, r, 0) and year_from_name(name): self._set(t, r, 0, year_from_name(name))
                if t is self.static and not self._get(t, r, 0): self._set(t, r, 0, re.sub(r'[^A-Za-z0-9_]+', '_', name)[:40])
                if t is self.dyn:
                    if not self._get(t, r, 0): self._set(t, r, 0, re.sub(r'[^A-Za-z0-9_]+', '_', re.sub(r'(19|20|21)\d{2}', '', name)).strip('_')[:40])
                    if not self._get(t, r, 2) and year_from_name(name): self._set(t, r, 2, year_from_name(name))
                self._touch()
                if t is self.lulc: QTimer.singleShot(0, lambda: (self.sort_lulc(), self.update_roles()))
                return

    def _set(self, t, r, j, val):
        it = t.item(r, j)
        if it is None: it = QTableWidgetItem(); t.setItem(r, j, it)
        it.setText(str(val))

    def _add_row(self, t, values, band=1):
        r = t.rowCount(); t.insertRow(r); t.blockSignals(True)
        for j, val in enumerate(values):
            if j == t._raster:
                t.setCellWidget(r, j, RasterCell(self, val, band))
            elif j in t._combo:
                cb = QComboBox(); cb.addItems(t._combo[j]); cb.setCurrentText(str(val)); cb.currentTextChanged.connect(lambda *_: (self._touch(), self.update_roles())); t.setCellWidget(r, j, cb)
            else:
                it = QTableWidgetItem('' if val is None else str(val))
                if j not in t._editable: it.setFlags(it.flags() & ~ITEM_EDIT)
                t.setItem(r, j, it)
        t.blockSignals(False)

    def _get(self, t, r, j):
        w = t.cellWidget(r, j)
        if isinstance(w, RasterCell): return w.path()
        if w is not None: return w.currentText()
        it = t.item(r, j); return it.text().strip() if it else ''

    def _remove(self, t):
        rows = sorted({i.row() for i in t.selectedIndexes()} | ({t.currentRow()} if t.currentRow() >= 0 and not t.selectedIndexes() else set()), reverse=True)
        for r in rows: t.removeRow(r)
        if rows: self._touch(); self.update_roles()

    def _touch(self, *_): self.dirty = True

    def _base(self):
        p = self.ctl.clean(self.path.text()); return Path(p).parent if p else Path.home()

    def _store(self, f):
        f = Path(f); base = self._base()
        try: return f.resolve().relative_to(base.resolve()).as_posix()
        except ValueError: return str(f)

    def _resolve(self, p):
        p = Path(p); return p if p.is_absolute() else (self._base() / p)

    # ------------------------------------------------------------ adding rasters
    def add_lulc(self):
        files, _ = QFileDialog.getOpenFileNames(self, 'Historical LULC maps', str(self._base()), RASTERS)
        for f in files: self._add_row(self.lulc, [year_from_name(f) or '', self._store(f)])
        if files: self.sort_lulc(); self._touch(); self.update_roles()

    def add_static(self):
        files, _ = QFileDialog.getOpenFileNames(self, 'Static predictors', str(self._base()), RASTERS)
        for f in files: self._add_row(self.static, [re.sub(r'[^A-Za-z0-9_]+', '_', Path(f).stem)[:40], 'continuous', self._store(f)])
        if files: self._touch()

    def add_dynamic(self, kind):
        files, _ = QFileDialog.getOpenFileNames(self, f'Dynamic predictor rasters ({kind})', str(self._base()), RASTERS)
        last = max(self.lulc_years() or [0]) or ''
        for f in files:
            y = year_from_name(f); pid = re.sub(r'[^A-Za-z0-9_]+', '_', re.sub(r'(19|20|21)\d{2}', '', Path(f).stem)).strip('_')[:40]
            self._add_row(self.dyn, [pid, 'continuous', y or '', kind, self._store(f), last if kind == 'projection' else ''])
        if files: self._touch()

    def lulc_years(self):
        out = []
        for r in range(self.lulc.rowCount()):
            try: out.append(int(self._get(self.lulc, r, 0)))
            except ValueError: pass
        return sorted(out)

    def sort_lulc(self):
        rows = [([self._get(self.lulc, r, j) for j in range(2)], self.lulc.cellWidget(r, 1).band) for r in range(self.lulc.rowCount())]
        rows.sort(key=lambda x: (int(x[0][0]) if x[0][0].isdigit() else 9999))
        self.lulc.setRowCount(0)
        for x, band in rows: self._add_row(self.lulc, x, band)

    def update_roles(self):
        ys = self.lulc_years()
        if len(ys) != len(set(ys)): self.roles.setText('⚠ Two maps have the same year.'); return
        folds = check_folds(ys) if len(ys) >= 3 else []
        self._refresh_validation(ys)
        if not ys: self.roles.setText('No maps yet.'); return
        if len(ys) < 3: self.roles.setText('⚠ At least 3 maps are needed for the model check.'); return
        d, h = eval_horizon(ys)
        spacing = f'step {d} year{"s" if d != 1 else ""}, model check horizon {h} years' if h else 'unequal intervals – supported: the CTMC uses the actual gaps; the model check uses consecutive map pairs'
        val = self.validation(ys)
        self.roles.setText(f'{len(ys)} maps {ys[0]}–{ys[-1]} ({spacing}).<br><b>Independent validation:</b> '
                           + (f'{val[1]} predicted from maps up to {val[0]} ({val[1] - val[0]} years)' if val else 'not possible with these maps')
                           + '. Other check folds (origin → target): ' + (', '.join(f'{o}→{t}' for o, t in folds if (o, t) != val) or 'none')
                           + f'.<br><b>Projection</b> starts from {ys[-1]} and uses all maps.')

    # ------------------------------------------------------------ validation period
    def validation(self, ys=None):
        ys = self.lulc_years() if ys is None else ys
        if self.val_mode.currentIndex() == 1 and self.val_o.currentText().isdigit() and self.val_t.currentText().isdigit():
            return int(self.val_o.currentText()), int(self.val_t.currentText())
        return suggested_validation(ys) if len(ys) >= 3 else None

    def _refresh_validation(self, ys):
        want = self._val_saved or ((self.val_o.currentText(), self.val_t.currentText()) if self.val_mode.currentIndex() == 1 else None)
        for w in (self.val_mode, self.val_o, self.val_t): w.blockSignals(True)
        if self._val_saved: self.val_mode.setCurrentIndex(1)
        sug = suggested_validation(ys) if len(ys) >= 3 else None
        self.val_o.clear(); self.val_o.addItems([str(y) for y in ys[1:-1]])
        if want and str(want[0]) in [str(y) for y in ys[1:-1]]: self.val_o.setCurrentText(str(want[0]))
        elif sug: self.val_o.setCurrentText(str(sug[0]))
        self._fill_targets(ys, want[1] if want else (sug[1] if sug else None))
        custom = self.val_mode.currentIndex() == 1
        if not custom and sug: self.val_o.setCurrentText(str(sug[0])); self._fill_targets(ys, sug[1])
        self.val_o.setEnabled(custom); self.val_t.setEnabled(custom)
        for w in (self.val_mode, self.val_o, self.val_t): w.blockSignals(False)
        self._val_saved = None

    def _fill_targets(self, ys, want):
        o = int(self.val_o.currentText()) if self.val_o.currentText().isdigit() else None
        self.val_t.clear(); self.val_t.addItems([str(y) for y in ys if o is not None and y > o])
        if want is not None and str(want) in [self.val_t.itemText(i) for i in range(self.val_t.count())]: self.val_t.setCurrentText(str(want))
        elif self.val_t.count(): self.val_t.setCurrentIndex(self.val_t.count() - 1)

    def _val_changed(self, *_):
        self._touch(); ys = self.lulc_years(); custom = self.val_mode.currentIndex() == 1
        self.val_t.blockSignals(True); self._fill_targets(ys, self.val_t.currentText() if custom else None); self.val_t.blockSignals(False)
        if custom: self.val_o.setEnabled(True); self.val_t.setEnabled(True)
        self.update_roles()

    # ------------------------------------------------------------ load / save
    def new(self, confirm=True):
        if confirm and self.dirty and QMessageBox.question(self, 'Predictor2026', 'Discard unsaved changes?') != self.ctl.YES: return
        self.extra = json.loads(json.dumps(DEFAULT)); self.name.setText('')
        for t in (self.lulc, self.static, self.dyn): t.setRowCount(0)
        self.targets.setText(''); self.constraints.setPlainText(json.dumps(DEFAULT['constraints'], indent=1)); self.link.setChecked(True); self.irrev.setText('')
        self._val_saved = None; self.val_mode.blockSignals(True); self.val_mode.setCurrentIndex(0); self.val_mode.blockSignals(False)
        if confirm: self.path.setText('')
        self.dirty = False; self.update_roles()

    def new_project(self):
        if self.dirty and QMessageBox.question(self, 'Predictor2026', 'Discard unsaved changes to the current project?') != self.ctl.YES: return
        name, ok = QInputDialog.getText(self, 'New project', 'Project name:')
        if not ok or not name.strip(): return
        name = name.strip(); safe = re.sub(r'[^A-Za-z0-9_-]+', '_', name).strip('_') or 'project'
        start = self.ctl.clean(self.ctl.out.text()) or str(Path.home())
        f, _ = QFileDialog.getSaveFileName(self, 'Where to save the project file (keep it near your rasters)', str(Path(start) / f'{safe}.json'), 'Project (*.json)')
        if not f: return
        if not f.lower().endswith('.json'): f += '.json'
        self.new(confirm=False); self.path.setText(f); self.name.setText(name); self.dirty = True
        self.ctl.inputs.setText(f'New project “{name}” → {f}. Add the LULC maps (A), predictors (B, C) and target years (D), then click Save.')

    def open(self):
        f, _ = QFileDialog.getOpenFileName(self, 'Open project', str(self._base()), 'Project (*.json)')
        if f: self.path.setText(f); self.load(f)

    def load(self, f, quiet=False):
        try: d = json.loads(Path(f).read_text(encoding='utf-8-sig'))
        except (OSError, ValueError) as e:
            if not quiet: QMessageBox.warning(self, 'Predictor2026', f'Cannot read the project: {e}')
            return
        self.new(confirm=False); self.extra = {k: v for k, v in d.items() if k not in ('historical_lulc', 'predictors', 'prediction', 'constraints')}
        self.extra['project'] = d.get('project', {}); self.name.setText(self.extra['project'].get('name', ''))
        for r in d.get('historical_lulc', []): self._add_row(self.lulc, [r['year'], r['path']], r.get('band', 1))
        links = False
        for p in d.get('predictors', []):
            if p['temporal'] == 'static': self._add_row(self.static, [p['id'], p['kind'], p['raster']['path']], p['raster'].get('band', 1))
            else:
                links = links or bool(p.get('historical_links'))
                for o in p.get('observations', []): self._add_row(self.dyn, [p['id'], p['kind'], o['year'], 'observed', o['path'], o.get('available_year', '')], o.get('band', 1))
                for o in p.get('future_projections', []): self._add_row(self.dyn, [p['id'], p['kind'], o['target_year'], 'projection', o['raster']['path'], o['available_year']], o['raster'].get('band', 1))
        self.link.setChecked(links or not any(p['temporal'] == 'dynamic' for p in d.get('predictors', [])))
        self.targets.setText(', '.join(map(str, d.get('prediction', {}).get('target_years', []))))
        cons = json.loads(json.dumps(d.get('constraints', DEFAULT['constraints']))); irr = []
        keep = [r for r in cons.get('transition_rules', []) if not (r.get('area_id') == IRR_AREA and r.get('to') == 'all' and isinstance(r.get('from'), list))]
        for r in cons.get('transition_rules', []):
            if r not in keep: irr += [int(x) for x in r['from']]
        cons['transition_rules'] = keep; cons['restriction_areas'] = [a for a in cons.get('restriction_areas', []) if a.get('id') != IRR_AREA]
        self.irrev.setText(', '.join(map(str, sorted(set(irr)))))
        self.constraints.setPlainText(json.dumps(cons, indent=1))
        try: v = json.loads(Path(f).with_name(Path(f).stem + '.m14.json').read_text(encoding='utf-8-sig')).get('validation')
        except (OSError, ValueError): v = None
        self._val_saved = (str(v['origin']), str(v['target'])) if isinstance(v, dict) and 'origin' in v and 'target' in v else None
        self.sort_lulc(); self.update_roles(); self.dirty = False
        # 1.9.1: never leave the result of checking ANOTHER project on screen
        if getattr(self.ctl, 'inputs', None) is not None and not quiet: self.ctl.inputs.setText(f'Opened {Path(f).name} ({self.lulc.rowCount()} maps, {len(d.get("predictors", []))} predictors). Click “Check inputs” to verify the rasters.')

    def build(self):
        err = []; ys = []; lulc = []
        for r in range(self.lulc.rowCount()):
            y, p, b = self._get(self.lulc, r, 0), self._get(self.lulc, r, 1), self.lulc.cellWidget(r, 1).band
            if not p: err.append(f'LULC row {r + 1}: no map chosen.'); continue
            if not y.isdigit(): err.append(f'LULC map {p}: missing year'); continue
            lulc.append({'year': int(y), 'path': p, 'band': int(b)}); ys.append(int(y))
        if len(set(ys)) != len(ys): err.append('Two LULC maps have the same year.')
        if len(ys) < 2: err.append('At least 2 LULC maps are required (3 or more for the model check).')
        lulc.sort(key=lambda x: x['year']); preds = []; ids = set()
        for r in range(self.static.rowCount()):
            pid, kind, p = (self._get(self.static, r, j) for j in range(3)); b = self.static.cellWidget(r, 2).band
            if not p: err.append(f'Static predictor row {r + 1}: no raster chosen.'); continue
            if not pid or pid in ids: err.append(f'Static predictor ID "{pid}" is empty or duplicated.'); continue
            ids.add(pid); preds.append({'id': pid, 'kind': kind, 'temporal': 'static', 'raster': {'path': p, 'band': int(b or 1)}})
        dyn = {}
        for r in range(self.dyn.rowCount()):
            pid, kind, y, typ, p, av = (self._get(self.dyn, r, j) for j in range(6)); b = self.dyn.cellWidget(r, 4).band
            if not p: err.append(f'Dynamic predictor row {r + 1}: no raster chosen.'); continue
            if not pid or not y.isdigit(): err.append(f'Dynamic raster {p}: ID and year are required.'); continue
            if pid in ids: err.append(f'Predictor ID "{pid}" is used for a static and a dynamic predictor.'); continue
            e = dyn.setdefault(pid, {'id': pid, 'kind': kind, 'temporal': 'dynamic', 'observations': [], 'future_projections': []})
            if typ == 'observed':
                o = {'year': int(y), 'path': p, 'band': int(b or 1)}
                if av.isdigit(): o['available_year'] = int(av)
                e['observations'].append(o)
            else:
                if not av.isdigit(): err.append(f'Projection {p}: "Available since" is required.'); continue
                e['future_projections'].append({'target_year': int(y), 'available_year': int(av), 'raster': {'path': p, 'band': int(b or 1)}})
        for pid, e in dyn.items():
            if not e['observations']: err.append(f'Dynamic predictor "{pid}" needs at least one observed raster.'); continue
            e['observations'].sort(key=lambda o: o['year'])
            if not e['future_projections']: e.pop('future_projections')
            if self.link.isChecked():
                obs = [o['year'] for o in e['observations']]; links = []
                for y in ys:
                    if y in obs: continue
                    prev = [o for o in obs if o <= y]
                    if prev: links.append({'lulc_year': y, 'observation_year': max(prev)})
                if links: e['historical_links'] = links
            preds.append(e)
        try: tg = sorted({int(x) for x in re.split(r'[,\s;]+', self.targets.text().strip()) if x})
        except ValueError: tg = []; err.append('Target years must be whole numbers.')
        if ys and any(t <= max(ys) for t in tg): err.append('Target years must be after the last LULC map.')
        try: cons = json.loads(self.constraints.toPlainText() or '{}')
        except ValueError as e: cons = None; err.append(f'Spatial constraints are not valid JSON: {e}')
        try: irr = sorted({int(x) for x in re.split(r'[,\s;]+', self.irrev.text().strip()) if x})
        except ValueError: irr = []; err.append('Classes that cannot change: use whole-number class codes.')
        if cons is not None:
            cons.setdefault('restriction_areas', []); cons.setdefault('transition_rules', [])
            cons['restriction_areas'] = [a for a in cons['restriction_areas'] if a.get('id') != IRR_AREA]
            cons['transition_rules'] = [r for r in cons['transition_rules'] if r.get('area_id') != IRR_AREA]
            if irr:
                cons['restriction_areas'].append({'id': IRR_AREA, 'name': 'Whole study area (classes that cannot change)', 'scope': 'domain'})
                cons['transition_rules'].append({'area_id': IRR_AREA, 'from': irr, 'to': 'all'})
        d = dict(self.extra); d['project'] = {**self.extra.get('project', {}), 'name': self.name.text().strip() or 'Predictor2026 project'}
        d['project'].setdefault('output_directory', 'Results')
        d.update({'historical_lulc': lulc, 'predictors': preds, 'prediction': {'target_years': tg}, 'constraints': cons})
        return d, err

    def save(self, ask=False):
        f = self.ctl.clean(self.path.text())
        if ask or not f:
            f, _ = QFileDialog.getSaveFileName(self, 'Save project', f or str(self._base() / 'project.json'), 'Project (*.json)')
            if not f: return False
            if not f.lower().endswith('.json'): f += '.json'
            old = self._base(); self.path.setText(f)
            if old.resolve() != Path(f).parent.resolve(): self._rebase(old)
        d, err = self.build()
        if err: QMessageBox.warning(self, 'Predictor2026', 'The project was not saved:\n\n• ' + '\n• '.join(err)); return False
        for name in [x['path'] for x in d['historical_lulc']] + [p['raster']['path'] for p in d['predictors'] if p['temporal'] == 'static']:
            if not self._resolve(name).is_file(): QMessageBox.warning(self, 'Predictor2026', f'File not found: {self._resolve(name)}'); return False
        Path(f).write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding='utf-8')
        side = Path(f).with_name(Path(f).stem + '.m14.json')
        try: st = json.loads(side.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError): st = {}
        if self.val_mode.currentIndex() == 1 and self.validation():
            o, t = self.validation(); st['validation'] = {'origin': o, 'target': t}
        else: st.pop('validation', None)
        if st: side.write_text(json.dumps(st, indent=1), encoding='utf-8')
        elif side.is_file(): side.unlink()
        self.dirty = False
        self.ctl.inputs.setText(f'Saved {Path(f).name}. Click “Check inputs” to verify the rasters.'); return True

    def _rebase(self, old):
        """Keep relative paths valid when the project is saved to another folder."""
        for t in (self.lulc, self.static, self.dyn):
            for r in range(t.rowCount()):
                w = t.cellWidget(r, t._raster); p = w.path()
                if p and not Path(p).is_absolute(): w.set_path(self._store(old / p))
