"""Optional PyTorch bootstrap before Qt loads its Windows native libraries.

This module intentionally imports only the standard library. Loading Qt first
can make subsequent torch imports fail with c10.dll / WinError 1114. Model
construction stays lazy and runs in the segmentation worker, not at startup.
"""
import importlib
import importlib.util
import logging
import sys
from threading import RLock


_lock = RLock()
_startup_error = None


def preload_optional_torch():
    """Windows-only, best-effort runtime load; never require SAM2 for the app."""
    global _startup_error
    if sys.platform != 'win32' or 'torch' in sys.modules:
        return
    with _lock:
        if 'torch' in sys.modules or _startup_error is not None:
            return
        try:
            if importlib.util.find_spec('torch') is not None:
                importlib.import_module('torch')
        except Exception as exc:
            # Keep non-AI tools usable with an absent/broken optional runtime.
            # Preserve the actual loader error for the segmentation dialog.
            _startup_error = exc
            logging.getLogger(__name__).warning('Optional PyTorch runtime could not initialize: %s', exc)


def load_torch():
    """Return the runtime or an actionable diagnostic, preserving the DLL error."""
    if _startup_error is not None:
        raise torch_load_error(_startup_error) from _startup_error
    try:
        return importlib.import_module('torch')
    except (ImportError, OSError) as exc:
        raise torch_load_error(exc) from exc


def torch_load_error(exc):
    if isinstance(exc, OSError):
        explanation = (
            'PyTorch could not initialize its native DLLs. Completely close and restart '
            'Thermogram so the Windows runtime is loaded before Qt. If you launch from '
            'an IDE, restart its Python console or launch main.py in a fresh process. '
            'Choosing CPU cannot fix a DLL import failure. If it still fails in a fresh '
            'process, verify the PyTorch installation and Microsoft Visual C++ x64 runtime.'
        )
    else:
        explanation = ('PyTorch is unavailable. Install the optional SAM2 dependencies '
                       'described in docs/SMART_SEGMENTATION.md.')
    return RuntimeError(f'{explanation}\nPython: {sys.executable}\nOriginal error: {exc}')
