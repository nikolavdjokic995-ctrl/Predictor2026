"""Fix the georeference of rasters whose pixel size is only numerically off (e.g. 99.99999999999993 instead of 100).
Pixel values are NOT changed (no resampling); only the geotransform is rewritten, if the relative deviation is < 1e-9.
Usage: python -m prediktor_m14.gridfix INPUT.tif [INPUT2.tif ...] OUTPUT_FOLDER"""
import sys, json
from pathlib import Path
import rasterio
from rasterio.transform import Affine

def fix(src, out_dir, tol=1e-9):
    s = rasterio.open(src); t = s.transform; d = abs(t.e) if abs(t.e) > 0 else abs(t.a)
    if t.b != 0 or t.d != 0: raise ValueError(f'{src}: rotated grids are not supported')
    if abs(abs(t.a) - d) / d > tol or abs(abs(t.e) - d) / d > tol: raise ValueError(f'{src}: pixels are not square (deviation > {tol}); real resampling is needed')
    r = round(d, 6)
    nt = Affine(r, 0.0, t.c, 0.0, -r, t.f); prof = s.profile; prof.update(transform=nt)
    out = Path(out_dir) / Path(src).name
    with rasterio.open(out, 'w', **prof) as o:
        for i in range(1, s.count + 1): o.write(s.read(i), i)
    return {'source': str(src), 'out': str(out), 'old': [t.a, t.e], 'new': [r, -r], 'max_shift_m': abs(t.a - r) * s.width}

if __name__ == '__main__':
    *ins, outd = sys.argv[1:]; Path(outd).mkdir(parents=True, exist_ok=True)
    print(json.dumps([fix(f, outd) for f in ins], indent=1))
