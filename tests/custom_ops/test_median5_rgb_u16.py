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


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("n", range(2, 10))
def test_short_rgb_window_every_mask_and_partial_tile(native, monkeypatch, n, dtype):
    rng = np.random.default_rng(917 + n)
    width = 2**n + 129
    limit = np.iinfo(dtype).max
    stack = rng.integers(0, limit + 1, (n, 1, width, 3), dtype=dtype)
    stack[0] = [0, limit, 1]
    stack[1] = [limit, limit - 1, 2]
    # At pixels 1 and 3 black is respectively the sole valid sample and one of two.
    stack[0, 0, [1, 3]] = 0
    bits = np.arange(width) % (2**n)
    masks = (((bits >> np.arange(n)[:, None, None]) & 1) * 255).astype(np.uint8)
    stack.flags.writeable = masks.flags.writeable = False
    expected = _reference(stack, masks)
    kernel = native.masked_median_rgb_window
    actual = kernel(tuple(stack), masks)
    np.testing.assert_array_equal(actual[0, 1], [0, 0, 0])
    np.testing.assert_array_equal(actual[0, 3], [limit // 2, (limit - 1) // 2, 1])
    np.testing.assert_array_equal(actual, expected, strict=True)
    calls = []

    def run(frames, valid):
        assert all(np.shares_memory(f, stack[i]) for i, f in enumerate(frames))
        calls.append(valid.ndim)
        return kernel(frames, valid)

    monkeypatch.setattr(native, "masked_median_rgb_window", run)
    np.testing.assert_array_equal(masked_median(stack, masks), expected, strict=True)
    np.testing.assert_array_equal(masked_median(stack, masks != 0), expected, strict=True)
    shared = masks[0] != 0
    expected = _reference(stack, np.broadcast_to(shared, masks.shape))
    np.testing.assert_array_equal(masked_median_frames(tuple(stack), shared), expected, strict=True)
    # Five uint16 frames still use the dedicated ISA-dispatched kernel.
    assert calls == ([] if n == 5 and dtype == np.uint16 else [3, 3, 2])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_short_rgb_window_parallel_and_no_mask(native, dtype):
    stack = np.random.default_rng(657).integers(0, np.iinfo(dtype).max + 1,
                                                (4, 257, 257, 3), dtype=dtype)
    masks = (stack[..., 0] % 3 != 0).astype(np.uint8)
    np.testing.assert_array_equal(masked_median(stack, masks), _reference(stack, masks), strict=True)
    np.testing.assert_array_equal(masked_median_frames(tuple(stack)),
                                  np.median(stack, axis=0).astype(dtype), strict=True)


def test_short_rgb_window_validation(native):
    frames = tuple(np.zeros((4, 5, 3), np.uint16) for _ in range(3))
    kernel = native.masked_median_rgb_window
    for bad in (frames[:1], frames * 4):
        with pytest.raises(ValueError, match="2 to 9"):
            kernel(bad, None)
    with pytest.raises(ValueError, match="mask"):
        kernel(frames, np.ones((2, 4, 5), np.uint8))
    with pytest.raises(ValueError, match="frames"):
        kernel((*frames, frames[0][:1]), None)
    with pytest.raises(TypeError):
        kernel((*frames, frames[0][:, ::-1]), None)


def test_short_rgb_window_fallback_and_errors(monkeypatch):
    stack, masks = _window(2, 33)
    stack, masks = stack[:4], masks[:4]
    ref = _reference(stack, masks)
    monkeypatch.setattr(median_ops, "_fallback_preference", lambda: "cpu")
    for module in (None, SimpleNamespace(masked_median5_rgb_u16=object())):
        monkeypatch.setattr(median_ops, "_load_compiled_module_result", lambda m=module: (m, None))
        np.testing.assert_array_equal(masked_median(stack, masks), ref, strict=True)

    def fail(*args):
        raise RuntimeError("short window failed")

    module = SimpleNamespace(masked_median_rgb_window=fail)
    monkeypatch.setattr(median_ops, "_load_compiled_module_result", lambda: (module, None))
    with pytest.raises(RuntimeError, match="short window failed"):
        masked_median(stack, masks)
    for n in (1, 10):
        frames = np.repeat(stack[:1], n, axis=0)
        valid = np.repeat(masks[:1], n, axis=0)
        np.testing.assert_array_equal(masked_median(frames, valid), _reference(frames, valid),
                                      strict=True)
    for frames, valid in ((stack[:, :, ::-1], masks), (stack, masks[:, :, ::-1])):
        np.testing.assert_array_equal(masked_median(frames, valid), _reference(frames, valid),
                                      strict=True)
    monkeypatch.setattr(median_ops, "_fallback_preference", lambda: "numpy")
    np.testing.assert_array_equal(masked_median(stack, masks), ref, strict=True)


@pytest.mark.parametrize("n", [2, 3, 8, 9])
def test_fully_valid_windows_retain_chunk_dispatch(monkeypatch, native, n):
    stack = np.zeros((n, 2, 3, 3), np.uint16)
    masks = np.ones(stack.shape[:3], np.uint8)
    expected = stack[0]
    monkeypatch.setattr(median_ops, "median_reduce_chunk", lambda stack: expected)
    assert masked_median(stack, masks) is expected
    assert masked_median_frames(tuple(stack), masks[0]) is expected
