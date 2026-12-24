"""Provera novog M1.4 runtime-a (samo citanje, nista ne instalira)."""
import sys, json, platform
from importlib import metadata
exp = {}
for line in open(__file__.replace('provera_runtime_m14.py', 'requirements-m14-sk191.txt'), encoding='utf-8'):
    line = line.split(';')[0].strip()
    if line and not line.startswith('#') and '==' in line:
        n, v = line.split('=='); exp[n.strip().lower()] = v.strip()
res = {'python': sys.version, 'platform': platform.platform(), 'mismatch': {}}
for n, v in exp.items():
    if n == 'colorama' and sys.platform != 'win32': continue
    try: got = metadata.version(n)
    except metadata.PackageNotFoundError: got = None
    if got != v: res['mismatch'][n] = {'expected': v, 'found': got}
import numpy, scipy, sklearn, rasterio
from sklearn.ensemble import RandomForestClassifier
X = numpy.random.default_rng(0).random((200, 3)); y = (X[:, 0] > .5).astype(int)
RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y, sample_weight=numpy.ones(200))
res['sklearn'] = sklearn.__version__; res['gdal'] = rasterio.__gdal_version__
res['status'] = 'PASS' if not res['mismatch'] and sys.version_info[:2] == (3, 13) else 'FAIL'
print(json.dumps(res, indent=2)); sys.exit(0 if res['status'] == 'PASS' else 1)
