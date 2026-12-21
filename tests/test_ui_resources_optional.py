from pathlib import Path

import pytest

import ui


def test_require_qt_resources_raises_clear_error_when_missing(tmp_path):
    with pytest.raises(RuntimeError) as excinfo:
        ui.require_qt_resources(tmp_path / "resource.py")
    message = str(excinfo.value)
    assert "Missing Qt resource file" in message
    assert "git lfs install" in message
    assert "git lfs pull" in message


def test_require_qt_resources_raises_clear_error_for_lfs_pointer(tmp_path):
    pointer = tmp_path / "resource.py"
    pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:0000000000000000000000000000000000000000000000000000000000000000\n"
        "size 123\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError) as excinfo:
        ui.require_qt_resources(pointer)
    message = str(excinfo.value)
    assert "still a Git LFS pointer" in message
    assert "git lfs install" in message
    assert "git lfs pull" in message


def test_require_qt_resources_accepts_fetched_file(tmp_path):
    fetched = tmp_path / "resource.py"
    fetched.write_text("# compiled Qt resource module\n", encoding="utf-8")
    ui.require_qt_resources(fetched)


def test_require_qt_resources_skips_check_in_packaged_build(monkeypatch):
    monkeypatch.setattr(ui.sys, "frozen", True, raising=False)
    ui.require_qt_resources()


def test_require_qt_resources_propagates_unrelated_io_errors(tmp_path, monkeypatch):
    resource = tmp_path / "resource.py"
    resource.write_text("# compiled Qt resource module\n", encoding="utf-8")

    def fail_open(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "open", fail_open)
    with pytest.raises(PermissionError):
        ui.require_qt_resources(resource)

