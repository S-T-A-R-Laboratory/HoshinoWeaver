"""Norma window masks include valid black pixels and apply to every channel."""

import platform
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hoshicore._custom_op import _dispatch, build_info, masked_median, masked_median_frames
from hoshicore._custom_op.ops import median as median_ops


def _window(height, width, start=0):
    rng = np.random.default_rng(317 + start)
    stack = rng.integers(0, 65536, (5, height, width, 3), dtype=np.uint16)
    stack[0, :, ::4] = 0
    stack[1, :, 1::4] = 65535
    stack[2, :, 1::4] = 65534
    bits = (np.arange(height * width).reshape(height, width) + start) % 32
    masks = ((bits[None] >> np.arange(5)[:, None, None]) & 1).astype(np.uint8)
    return stack, masks


def _reference(stack, masks):
    invalid = masks == 0
    if stack.ndim == 4:
        invalid = np.broadcast_to(invalid[..., None], stack.shape)
    samples = np.ma.array(stack, mask=invalid)
    fill = np.iinfo(stack.dtype).max if stack.dtype.kind in "iu" else np.inf
    return np.ma.median(samples, axis=0).filled(fill).astype(stack.dtype)


@pytest.fixture
def native(monkeypatch):
    module, _ = median_ops._load_compiled_module_result()
    if module is None:
        pytest.skip("native module unavailable")
    monkeypatch.setattr(median_ops, "_fallback_preference", lambda: "cpu")
    return module


def test_generic_covers_every_mask_in_short_windows(native):
    # No complete SIMD tile in any call, including masks with 3/4 contributors.
    for start in range(0, 32, 15):
        stack, masks = _window(1, min(15, 32 - start), start)
        result, isa = native.masked_median5_rgb_u16(stack, masks)
        assert isa == "generic"
        np.testing.assert_array_equal(result, _reference(stack, masks))


@pytest.mark.parametrize("policy", ["auto", "generic"])
def test_dispatch_and_tile_boundaries(monkeypatch, native, policy):
    monkeypatch.setenv("HNW_CUSTOM_OPS_ISA", policy)
    monkeypatch.setenv("HNW_CUSTOM_OPS_DEBUG", "1")
    messages = []
    monkeypatch.setattr(median_ops, "_debug_log", messages.append)
    expected = native.median5_auto_isa() if policy == "auto" else "generic"
    assert build_info()["median5_isa"] == expected
    for height, width in ((1, 16), (1, 65), (3, 1371), (17, 4097)):
        stack, masks = _window(height, width)
        pristine = stack.copy()
        for valid in (masks, np.ones_like(masks), np.zeros_like(masks)):
            actual = masked_median(stack, valid)
            # Comes from the function that wrote the first tile, not the CPU probe.
            assert messages[-1] == f"masked_median: cpu ISA={expected}"
            np.testing.assert_array_equal(actual, _reference(stack, valid))
            np.testing.assert_array_equal(stack, pristine)


def test_invalid_isa_falls_back_to_auto(monkeypatch, native):
    monkeypatch.setenv("HNW_CUSTOM_OPS_ISA", "avx2")
    warnings = []
    monkeypatch.setattr(_dispatch.logger, "warning", lambda msg, *args: warnings.append(msg.format(*args)))
    _dispatch._parse_cpu_isa.cache_clear()
    try:
        assert build_info()["median5_isa"] == native.median5_auto_isa()
        stack, masks = _window(2, 16)
        np.testing.assert_array_equal(masked_median(stack, masks), _reference(stack, masks))
        assert len(warnings) == 1
        assert "HNW_CUSTOM_OPS_ISA" in warnings[0] and "auto" in warnings[0]
        monkeypatch.setenv("HNW_CUSTOM_OPS_ISA", " Generic ")
        assert build_info()["median5_isa"] == "generic"
    finally:
        _dispatch._parse_cpu_isa.cache_clear()


def test_auto_dispatch_matches_host(native):
    arch = platform.machine().lower()
    if sys.platform in ("darwin", "linux") and arch in ("arm64", "aarch64"):
        expected = "neon"
    elif sys.platform in ("linux", "win32") and arch in ("amd64", "x86_64"):
        # Independent host probe. NumPy moved its internal module in version 2.
        try:
            from numpy._core._multiarray_umath import __cpu_features__
        except ImportError:
            from numpy.core._multiarray_umath import __cpu_features__
        expected = "avx2" if __cpu_features__["AVX2"] else "generic"
    else:
        expected = "generic"
    stack, masks = _window(2, 16)
    result, executed = native.masked_median5_rgb_u16(stack, masks)
    assert executed == expected
    np.testing.assert_array_equal(result, _reference(stack, masks))


def test_fallback_and_errors(monkeypatch):
    stack, masks = _window(1, 33)
    expected = _reference(stack, masks)
    assert np.all(expected[0, 0] == 65535)
    monkeypatch.setattr(median_ops, "_fallback_preference", lambda: "cpu")
    module = SimpleNamespace()
    for compiled in (None, module):
        monkeypatch.setattr(median_ops, "_load_compiled_module_result", lambda: (compiled, None))
        np.testing.assert_array_equal(masked_median(stack, masks), expected)

    def fail(*args):
        raise RuntimeError("median kernel failed")

    module.masked_median5_rgb_u16 = fail
    with pytest.raises(RuntimeError, match="median kernel failed"):
        masked_median(stack, masks)
    monkeypatch.setattr(median_ops, "_fallback_preference", lambda: "numpy")
    np.testing.assert_array_equal(masked_median(stack, masks * 255), expected)


def test_general_layouts_and_shapes(monkeypatch):
    stack, masks = _window(2, 33)
    monkeypatch.setattr(median_ops, "_fallback_preference", lambda: "cpu")
    for frames, valid in (
        (stack[:4], masks[:4]), (stack.astype(np.float32), masks),
        (stack[..., 0], masks), (stack[:, :, ::-1], masks[:, :, ::-1]),
        (stack, masks.astype(bool)), (stack.astype(np.uint8), masks),
    ):
        pristine = frames.copy()
        np.testing.assert_array_equal(masked_median(frames, valid), _reference(frames, valid))
        np.testing.assert_array_equal(frames, pristine)
    with pytest.raises(ValueError, match="masks"):
        masked_median(stack, masks[:4])
    with pytest.raises(ValueError, match="stack"):
        masked_median(stack[:0], masks[:0])


def test_preserves_black_and_truncates_odd_sums(native):
    stack = np.zeros((5, 1, 17, 3), dtype=np.uint16)
    stack[1] = [65535, 1, 3]
    stack[2] = [65534, 2, 4]
    masks = np.zeros(stack.shape[:3], dtype=np.uint8)
    masks[1] = 255
    masks[0, :, ::2] = 255
    masks[2, :, 1::2] = 255
    expected = np.empty_like(stack[0])
    expected[:, ::2] = [32767, 0, 1]
    expected[:, 1::2] = [65534, 1, 3]
    np.testing.assert_array_equal(masked_median(stack, masks), expected)


def test_native_validates_shapes(native):
    stack, masks = _window(1, 16)
    with pytest.raises(ValueError, match="median5_rgb_u16"):
        native.masked_median5_rgb_u16(stack, masks[:4])
    with pytest.raises(ValueError, match="median5_rgb_u16"):
        native.masked_median5_rgb_u16(stack[:4], masks)
    with pytest.raises(TypeError):
        native.masked_median5_rgb_u16(stack.astype(np.uint8), masks)


@pytest.mark.parametrize("generic", [False, True])
def test_shared_mask_frames_match_reference(native, generic):
    for h, w in ((1, 15), (1, 16), (17, 4097)):
        stack, masks = _window(h, w)
        frames = tuple(frame.copy() for frame in stack)
        for mask in (None, masks[0] * 255, np.zeros_like(masks[0])):
            valid = np.broadcast_to(1 if mask is None else mask, stack.shape[:3])
            actual, isa = native.masked_median5_rgb_u16_frames(frames, mask, generic)
            assert isa == ("generic" if generic or h * w < 16 else native.median5_auto_isa())
            np.testing.assert_array_equal(actual, _reference(stack, valid))
        np.testing.assert_array_equal(frames, stack)


@pytest.mark.parametrize("policy", ["auto", "generic"])
def test_shared_mask_wrapper_avoids_stack(native, monkeypatch, policy):
    stack, masks = _window(3, 33)
    frames = tuple(frame.copy() for frame in stack)
    mask = masks[0].astype(bool)
    expected = _reference(stack, np.broadcast_to(mask, stack.shape[:3]))
    kernel = native.masked_median5_rgb_u16_frames
    calls = []

    def run(items, valid, generic):
        assert all(item is ref for item, ref in zip(items, frames, strict=True))
        assert np.shares_memory(valid, mask)
        calls.append(generic)
        return kernel(items, valid, generic)

    monkeypatch.setenv("HNW_CUSTOM_OPS_ISA", policy)
    monkeypatch.setattr(native, "masked_median5_rgb_u16_frames", run)
    np.testing.assert_array_equal(masked_median_frames(frames, mask), expected)
    assert calls == [policy == "generic"]


def test_shared_mask_frames_validate_layout(native):
    stack, masks = _window(2, 17)
    frames = tuple(stack)
    with pytest.raises(TypeError):
        native.masked_median5_rgb_u16_frames(frames[:4], None)
    with pytest.raises(TypeError):
        native.masked_median5_rgb_u16_frames((*frames[:4], frames[4][:, ::-1]), None)
    with pytest.raises(ValueError, match="frames"):
        native.masked_median5_rgb_u16_frames((*frames[:4], frames[4][:1]), None)
    with pytest.raises(ValueError, match="mask"):
        native.masked_median5_rgb_u16_frames(frames, masks[0, :1])


def test_shared_mask_frames_fallback_and_errors(monkeypatch):
    stack, masks = _window(2, 33)
    frames = tuple(stack)
    mask = masks[0].astype(bool)
    expected = _reference(stack, np.broadcast_to(mask, stack.shape[:3]))
    monkeypatch.setattr(median_ops, "_fallback_preference", lambda: "cpu")
    old = SimpleNamespace(masked_median5_rgb_u16=lambda *args: (expected, "generic"))
    for module in (None, old):
        monkeypatch.setattr(median_ops, "_load_compiled_module_result", lambda: (module, None))
        np.testing.assert_array_equal(masked_median_frames(frames, mask), expected)

    def fail(*args):
        raise RuntimeError("frame kernel failed")

    old.masked_median5_rgb_u16_frames = fail
    with pytest.raises(RuntimeError, match="frame kernel failed"):
        masked_median_frames(frames, mask)
    monkeypatch.setattr(median_ops, "_fallback_preference", lambda: "numpy")
    for items in (frames, frames[:4], tuple(f[:, ::-1] for f in frames)):
        valid = np.broadcast_to(mask, (len(items), *mask.shape))
        np.testing.assert_array_equal(masked_median_frames(items, mask),
                                      _reference(np.stack(items), valid))
