"""Builds Predictor2026 with a built-in, portable Python runtime (Windows x64).

Inputs
  EMBED_ZIP      official python.org embeddable package python-3.13.17-embed-amd64.zip
  SITE_PACKAGES  pinned packages (requirements-m14-sk191.txt) installed for win_amd64 / cp313 with
                 pip install --no-deps --only-binary=:all: --platform win_amd64 --python-version 3.13 --implementation cp --abi cp313 --target ...
  PLUGIN_DIR     plugin source (qgis_plugin)
  OUT_ZIP        resulting plugin zip

Result: Predictor2026M13/runtime/python313/ = CPython 3.13.17 (python.org, PSF-signed) + Lib/site-packages.
python313._pth makes the runtime ignore the registry, PYTHONHOME, PYTHONPATH and any other Python on the computer.
No file outside the plugin folder is used or changed.
"""
import sys, zipfile, shutil, json, hashlib, os
from pathlib import Path

EXPECTED_VERSION = '3.13.17'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


# SHA-256 published by python.org for python-3.13.17-embed-amd64.zip (release page of Python 3.13.17, Oct 21, 2026)
EMBED_SHA256 = '9e35319bffedab8b36ad44d8f377cb4f1733bcec257a0b6d04d94f01486ddb38'


def licenses(site):
    """Third-party licence overview: licence field and licence files of every package (all are redistributable open-source licences)."""
    from email.parser import Parser
    rows = []
    for d in sorted(site.glob('*.dist-info')):
        m = Parser().parsestr((d / 'METADATA').read_text(encoding='utf-8', errors='replace'))
        lic = m.get('License-Expression') or (m.get('License') or '').splitlines()[0:1]
        lic = lic if isinstance(lic, str) else (lic[0] if lic else '')
        if not lic or len(lic) > 80:
            cl = [c.split('::')[-1].strip() for c in m.get_all('Classifier') or [] if c.startswith('License ::')]
            lic = '; '.join(cl) or lic[:80]
        files = sorted(str(f.relative_to(site)).replace(os.sep, '/') for f in d.rglob('*') if f.is_file() and 'licen' in f.name.lower() or (f.is_file() and f.name.upper().startswith(('COPYING', 'NOTICE'))))
        rows.append(f"{m['Name']} {m['Version']}\n  licence: {lic}\n  files: {', '.join(files) or '(see package metadata)'}\n")
    return rows


def main(embed_zip, site_packages, plugin_dir, out_zip):
    embed_zip, site_packages, plugin_dir, out_zip = map(Path, (embed_zip, site_packages, plugin_dir, out_zip))
    if EXPECTED_VERSION not in embed_zip.name or 'embed-amd64' not in embed_zip.name:
        raise SystemExit(f'Expected python-{EXPECTED_VERSION}-embed-amd64.zip, got {embed_zip.name}')
    if sha256(embed_zip) != EMBED_SHA256: raise SystemExit('The embeddable package does not match the SHA-256 published by python.org; build stopped.')
    work = out_zip.parent / '_build_portable'; shutil.rmtree(work, ignore_errors=True)
    plug = work / 'Predictor2026M13'
    shutil.copytree(plugin_dir, plug, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    rt = plug / 'runtime' / 'python313'
    with zipfile.ZipFile(embed_zip) as z: z.extractall(rt)
    for n in ('python.exe', 'pythonw.exe', 'python313.dll', 'python3.dll', 'python313.zip', 'python313._pth'):
        if not (rt / n).is_file(): raise SystemExit(f'{n} missing in the embeddable package')
    # isolated search path: stdlib zip, the runtime folder, its site-packages; nothing from the computer
    (rt / 'python313._pth').write_text('python313.zip\n.\nLib\\site-packages\n', encoding='ascii')
    shutil.copytree(site_packages, rt / 'Lib' / 'site-packages')
    req = (plugin_dir / 'runtime' / 'requirements-m14-sk191.txt').read_text(encoding='utf-8')
    dists = sorted(p.name for p in (rt / 'Lib' / 'site-packages').glob('*.dist-info'))
    files = {str(p.relative_to(rt)).replace(os.sep, '/'): sha256(p) for p in sorted(rt.rglob('*')) if p.is_file()}
    manifest = {'python': EXPECTED_VERSION, 'source': f'python.org embeddable package {embed_zip.name}', 'embed_zip_sha256': sha256(embed_zip),
                'embed_zip_sha256_published_by_python_org': EMBED_SHA256, 'packages': dists, 'requirements': req, 'files': len(files)}
    (rt / 'THIRD_PARTY_LICENSES.txt').write_text('Python 3.13.17: Python Software Foundation License (LICENSE.txt in this folder).\n\n' + '\n'.join(licenses(rt / 'Lib' / 'site-packages')), encoding='utf-8')
    (rt / 'PORTABLE_RUNTIME.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    (rt / 'PORTABLE_RUNTIME_SHA256.txt').write_text(''.join(f'{h}  {n}\n' for n, h in files.items()), encoding='utf-8')
    if out_zip.exists(): out_zip.unlink()
    with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(plug.rglob('*')):
            if p.is_file(): z.write(p, p.relative_to(work))
    print(json.dumps({'out': str(out_zip), 'mb': round(out_zip.stat().st_size / 2 ** 20, 1), 'runtime_files': len(files), 'packages': len(dists)}))


if __name__ == '__main__':
    main(*sys.argv[1:5])
