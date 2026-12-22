"""UI package helpers."""

from __future__ import annotations

import sys
from pathlib import Path

_LFS_POINTER_HEADER = "version https://git-lfs.github.com/spec/v1"


def _is_packaged() -> bool:
    return bool(getattr(sys, "frozen", False) or "__compiled__" in globals())


def require_qt_resources(path: Path | None = None) -> None:
    """Check that the compiled Qt resource module was fetched from Git LFS.

    ``ui/resource.py`` is stored in Git LFS. A checkout without ``git lfs pull``
    either has no file or leaves the LFS pointer text in place. Both would fail
    later with an unclear ImportError or SyntaxError, so fail early with the
    command that fetches the file. Packaged builds (PyInstaller, Nuitka) embed
    the resource module and have no standalone ``resource.py`` file, so the
    check is skipped there. Unrelated I/O errors propagate unchanged.
    """
    if path is None and _is_packaged():
        return
    resource_path = path if path is not None else Path(__file__).with_name("resource.py")
    hint = (
        "Install Git LFS and fetch the repository assets, then start "
        "HoshinoWeaver again:\n  git lfs install\n  git lfs pull"
    )
    if not resource_path.is_file():
        raise RuntimeError(f"Missing Qt resource file {resource_path}. {hint}")
    with resource_path.open("r", encoding="utf-8", errors="replace") as handle:
        first_line = handle.readline()
    if first_line.strip() == _LFS_POINTER_HEADER:
        raise RuntimeError(
            f"{resource_path} is still a Git LFS pointer, not the fetched resource file. {hint}"
        )
