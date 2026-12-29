"""Technical launch policy; no scientific imports or changes to process IPC."""
import os
import subprocess  # nosec


def background_options(*, detached=False, platform=None):
    """Avoid visible consoles for managed Windows executables.

    DETACHED_PROCESS must not be combined with CREATE_NO_WINDOW (Win32 ignores
    the latter). The independent supervisor is not attached to the QGIS job's
    console; actual venv redirector and spawn descendants require Windows tests.
    """
    platform = os.name if platform is None else platform
    if platform == 'nt':
        # Numeric fallbacks permit contract tests on POSIX; values are Win32 flags.
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000)
        if detached:
            flags |= getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0x00000200)
        return {'creationflags': flags}
    return {'start_new_session': True} if detached else {}
