"""UI package helpers."""

from __future__ import annotations

import warnings

_WARNED_MISSING_RESOURCE = False


def load_qt_resources() -> bool:
    """Import the compiled Qt resource module when it is available.

    ``ui/resource.py`` is stored in Git LFS.  A checkout without the LFS
    object (or a source archive that omits it) either has no
    ``ui/resource.py`` or leaves the LFS pointer text in place, so a plain
    ``from ui import resource`` fails with ImportError or SyntaxError.  The
    GUI still works without the compiled icons, so report the missing
    resource once as a warning instead of crashing at import time.
    """
    global _WARNED_MISSING_RESOURCE
    try:
        from . import resource  # noqa: F401  — registers the Qt icon resources
    except (ImportError, SyntaxError) as exc:
        if not _WARNED_MISSING_RESOURCE:
            _WARNED_MISSING_RESOURCE = True
            warnings.warn(
                "Qt icon resources are unavailable (ui/resource.py is a Git "
                "LFS file; run 'git lfs pull' to fetch it). The GUI will "
                f"start without its icons: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
        return False
    return True
