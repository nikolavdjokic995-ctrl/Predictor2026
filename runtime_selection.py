"""Select a no-console interpreter in the *same* existing runtime.
Never fall back to a console executable on Windows. No runtime installation.
"""
from pathlib import Path
import struct


def require_gui_pe(path):
    """Windows PE optional header subsystem 2 = WINDOWS_GUI (not CUI=3)."""
    path=Path(path)
    try:
        with path.open('rb') as f:
            if f.read(2)!=b'MZ':raise ValueError('Not an MZ executable')
            f.seek(0x3c);offset=struct.unpack('<I',f.read(4))[0]
            if offset<0x40 or offset>path.stat().st_size-24:raise ValueError('Invalid PE offset')
            f.seek(offset);header=f.read(24)
            if len(header)!=24 or header[:4]!=b'PE\0\0':raise ValueError('Not a PE executable')
            size=struct.unpack_from('<H',header,20)[0]
            if size<70:raise ValueError('Short PE optional header')
            opt=f.read(size)
            if len(opt)!=size or struct.unpack_from('<H',opt)[0] not in (0x10b,0x20b):raise ValueError('Invalid PE optional header')
            if struct.unpack_from('<H',opt,68)[0]!=2:raise ValueError('Not a Windows GUI-subsystem executable')
    except (OSError,ValueError,struct.error) as e:
        raise ValueError(f'Windowless Python required: {path} ({e})') from e
    return path


def select_executable(path, *, windows):
    selected=Path(path).expanduser()
    if not selected.is_file():raise ValueError('Select an existing isolated Core Python executable')
    if not windows:return selected.absolute()  # keep a venv symlink: resolving it would bypass the environment
    # Do not search PATH or another environment.
    if selected.name.lower() not in ('python.exe','pythonw.exe'):
        raise ValueError('Select python.exe or pythonw.exe in the existing isolated Windows runtime')
    candidate=selected if selected.name.lower()=='pythonw.exe' else selected.with_name('pythonw.exe')
    return require_gui_pe(candidate).absolute()


def validate_running_windows(executable, base_executable, stdout, stderr):
    # multiprocessing spawn bypasses the venv redirector in some CPython
    # versions and uses sys._base_executable. Both executables must be GUI PE.
    require_gui_pe(executable);require_gui_pe(base_executable)
    if stdout is None or stderr is None:
        raise RuntimeError('Windowless runtime did not receive redirected standard streams; no console fallback permitted')
