"""Tests for optional Qt icon resource loading (ui/resource.py is a Git LFS file)."""

import subprocess
import sys
import types
import warnings

import pytest

import ui


def test_load_qt_resources_returns_false_when_resource_missing(monkeypatch):
    monkeypatch.setattr(ui, "_WARNED_MISSING_RESOURCE", False)
    monkeypatch.setitem(sys.modules, "ui.resource", None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert ui.load_qt_resources() is False
    assert any("git lfs pull" in str(w.message) for w in caught)


def test_load_qt_resources_returns_true_when_module_present(monkeypatch):
    monkeypatch.setitem(sys.modules, "ui.resource", types.ModuleType("ui.resource"))
    assert ui.load_qt_resources() is True


def test_gui_modules_import_when_resource_module_is_missing():
    try:
        from PySide6 import QtCore  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"PySide6 Qt libraries unavailable: {exc}")
    code = (
        "import sys\n"
        "sys.modules['ui.resource'] = None\n"
        "from ui.UI import Ui_HNW\n"
        "from ui.UIUtils import SlotHandler\n"
        "from ui.about_dialog import AboutDialog\n"
        "assert Ui_HNW and SlotHandler and AboutDialog\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
