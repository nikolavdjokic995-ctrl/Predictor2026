"""Class legend and QGIS styles (QML). GLC_FCS30D names are used when all project codes belong to that legend;
a user legend 'class_legend.csv' (code,name,r,g,b) next to project.json takes precedence. Colours are approximate."""
import csv, colorsys
from pathlib import Path
GLC = {10: ('Rainfed cropland', (255, 255, 100)), 11: ('Herbaceous cropland', (255, 255, 100)), 12: ('Tree/shrub cropland (orchards)', (255, 255, 0)),
       20: ('Irrigated cropland', (170, 240, 240)), 51: ('Open evergreen broadleaved forest', (76, 115, 0)), 52: ('Closed evergreen broadleaved forest', (0, 100, 0)),
       61: ('Open deciduous broadleaved forest', (170, 200, 0)), 62: ('Closed deciduous broadleaved forest', (0, 160, 0)), 71: ('Open evergreen needle-leaved forest', (0, 80, 0)),
       72: ('Closed evergreen needle-leaved forest', (0, 60, 0)), 81: ('Open deciduous needle-leaved forest', (40, 100, 0)), 82: ('Closed deciduous needle-leaved forest', (40, 80, 0)),
       91: ('Open mixed-leaf forest', (160, 180, 50)), 92: ('Closed mixed-leaf forest', (120, 130, 0)), 120: ('Shrubland', (150, 100, 0)), 121: ('Evergreen shrubland', (150, 75, 0)),
       122: ('Deciduous shrubland', (150, 100, 0)), 130: ('Grassland', (255, 180, 50)), 140: ('Lichens and mosses', (255, 220, 210)), 150: ('Sparse vegetation', (255, 235, 175)),
       152: ('Sparse shrubland', (255, 210, 120)), 153: ('Sparse herbaceous', (255, 235, 175)), 181: ('Swamp', (0, 168, 132)), 182: ('Marsh', (115, 255, 223)),
       183: ('Flooded flat', (158, 187, 215)), 184: ('Saline', (130, 130, 130)), 185: ('Mangrove', (245, 122, 182)), 186: ('Salt marsh', (102, 205, 171)),
       187: ('Tidal flat', (68, 79, 137)), 190: ('Impervious surfaces', (195, 20, 0)), 200: ('Bare areas', (255, 245, 215)), 201: ('Consolidated bare areas', (220, 220, 220)),
       202: ('Unconsolidated bare areas', (255, 245, 215)), 210: ('Water body', (0, 70, 200)), 220: ('Permanent ice and snow', (255, 255, 255))}

def legend(codes, project_path=None):
    codes = [int(c) for c in codes]
    user = Path(project_path).with_name('class_legend.csv') if project_path else None
    if user is not None and user.is_file():
        out = {}
        with open(user, newline='', encoding='utf-8-sig') as f:
            for r in csv.DictReader(f): out[int(r['code'])] = (r['name'], (int(r['r']), int(r['g']), int(r['b'])))
        return {c: out.get(c, (f'Class {c}', _auto(i, len(codes)))) for i, c in enumerate(codes)}, 'user'
    if all(c in GLC for c in codes): return {c: GLC[c] for c in codes}, 'GLC_FCS30D'
    return {c: (f'Class {c}', _auto(i, len(codes))) for i, c in enumerate(codes)}, 'generic'

def _auto(i, n):
    r, g, b = colorsys.hsv_to_rgb((i / max(n, 1)) % 1.0, 0.65, 0.9); return (int(r * 255), int(g * 255), int(b * 255))

def qml_classes(path, leg):
    rows = ''.join(f'<paletteEntry value="{c}" color="#{r:02x}{g:02x}{b:02x}" label="{c} {n}" alpha="255"/>' for c, (n, (r, g, b)) in sorted(leg.items()))
    Path(path).write_text(f'<!DOCTYPE qgis><qgis version="3.34"><pipe><rasterrenderer type="paletted" band="1" opacity="1" alphaBand="-1"><colorPalette>{rows}</colorPalette></rasterrenderer></pipe></qgis>', encoding='utf-8')

def qml_ramp(path, vmin, vmax, label, colors=('#ffffcc', '#fd8d3c', '#800026')):
    n = len(colors); items = ''.join(f'<item value="{vmin + (vmax - vmin) * i / (n - 1):.4f}" color="{c}" label="{vmin + (vmax - vmin) * i / (n - 1):.2f}" alpha="255"/>' for i, c in enumerate(colors))
    Path(path).write_text(f'<!DOCTYPE qgis><qgis version="3.34"><pipe><rasterrenderer type="singlebandpseudocolor" band="1" opacity="1" alphaBand="-1" classificationMin="{vmin}" classificationMax="{vmax}">'
                          f'<rastershader><colorrampshader colorRampType="INTERPOLATED" classificationMode="1" clip="0">{items}</colorrampshader></rastershader></rasterrenderer></pipe></qgis>', encoding='utf-8')
