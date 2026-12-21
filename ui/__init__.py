"""UI package helpers."""

from __future__ import annotations

from pathlib import Path

_LFS_POINTER_HEADER = "version https://git-lfs.github.com/spec/v1"


def require_qt_resources(path: Path | None = None) -> None:
    """Check that the compiled Qt resource module was fetched from Git LFS.

    ``ui/resource.py`` is stored in Git LFS. A checkout without ``git lfs pull``
    either has no file or leaves the LFS pointer text in place. Both would fail
    later with an unclear ImportError or SyntaxError, so fail early with the
    command that fetches the file.
    """
    resource_path = path if path is not None else Path(__file__).with_name("resource.py")
    hint = (
        "Install Git LFS and fetch the repository assets, then start "
        "HoshinoWeaver again:\n  git lfs install\n  git lfs pull"
    )
    if not resource_path.is_file():
        raise RuntimeError(f"Missing Qt resource file {resource_path}. {hint}")
    try:
        first_line = resource_path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    except (OSError, IndexError) as exc:
        raise RuntimeError(f"Could not read Qt resource file {resource_path}: {exc}. {hint}") from exc
    if first_line.strip() == _LFS_POINTER_HEADER:
        raise RuntimeError(
            f"{resource_path} is still a Git LFS pointer, not the fetched resource file. {hint}"
        )
