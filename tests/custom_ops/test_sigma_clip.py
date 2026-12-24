import unittest
from unittest import mock

import numpy as np

from hoshicore._custom_op import (
    build_info,
    sigma_clip_fused_masked_merge,
    sigma_clip_fused_merge,
)
import hoshicore._custom_op.backend_registry as backend_registry
from hoshicore._custom_op._dispatch import CustomOpResourceExhaustedError
from hoshicore._custom_op._dispatch import is_cuda_runtime_unavailable_error
import hoshicore._custom_op.ops.fgp as fgp_ops
import hoshicore._custom_op.ops.sigma_clip as sigma_clip_chunk_ops


from tests.custom_ops._base import CustomOpsTestCase


class TestSigmaClipCustomOps(CustomOpsTestCase):
    def test_sigma_clip_fused_merge_can_force_numpy_fallback(self) -> None:
        img = np.array([[[1], [8]], [[5], [2]]], dtype=np.uint16)
        rej_high = np.array([[[3], [6]], [[7], [4]]], dtype=np.uint16)
        rej_low = np.array([[[0], [2]], [[4], [3]]], dtype=np.uint16)
        sum_mu = np.zeros_like(img, dtype=np.uint32)
        square_sum = np.zeros_like(img, dtype=np.uint64)
        count = np.zeros_like(img, dtype=np.uint16)

        with mock.patch.dict(
            "os.environ", {"HNW_CUSTOM_OPS_FALLBACK": "numpy"}, clear=False
        ):
            with mock.patch.object(
                fgp_ops,
                "_load_compiled_module_result",
                return_value=(None, "mock error"),
            ):
                sigma_clip_fused_merge(
                    img, rej_high, rej_low, sum_mu, square_sum, count
                )

        rejected = ((img < rej_low) | (img > rej_high)).astype(np.uint16)
        np.testing.assert_array_equal(sum_mu, img.astype(np.uint32) * rejected)
        np.testing.assert_array_equal(
            square_sum,
            np.square(img, dtype=np.uint64) * rejected.astype(np.uint64),
        )
        np.testing.assert_array_equal(count, rejected)

    def test_sigma_clip_fused_masked_merge_can_force_numpy_fallback(self) -> None:
        img = np.array(
            [[[1, 2], [8, 9]], [[5, 6], [2, 1]]],
            dtype=np.uint16,
        )
        mask = np.array([[True, False], [True, True]])
        rej_high = np.array(
            [[[3, 3], [6, 6]], [[7, 7], [4, 4]]],
            dtype=np.uint16,
        )
        rej_low = np.array(
            [[[0, 0], [2, 2]], [[4, 4], [3, 3]]],
            dtype=np.uint16,
        )
        sum_mu = np.zeros_like(img, dtype=np.uint32)
        square_sum = np.zeros_like(img, dtype=np.uint64)
        count = np.zeros_like(img, dtype=np.uint16)

        with mock.patch.dict(
            "os.environ", {"HNW_CUSTOM_OPS_FALLBACK": "numpy"}, clear=False
        ):
            with mock.patch.object(
                fgp_ops,
                "_load_compiled_module_result",
                return_value=(None, "mock error"),
            ):
                sigma_clip_fused_masked_merge(
                    img,
                    mask,
                    rej_high,
                    rej_low,
                    sum_mu,
                    square_sum,
                    count,
                )

        rejected = (mask[..., None] & ((img < rej_low) | (img > rej_high))).astype(
            np.uint16
        )
        np.testing.assert_array_equal(sum_mu, img.astype(np.uint32) * rejected)
        np.testing.assert_array_equal(
            square_sum,
            np.square(img, dtype=np.uint64) * rejected.astype(np.uint64),
        )
        np.testing.assert_array_equal(count, rejected)

    def test_sigma_clip_chunk_rejects_outliers(self) -> None:
        """Chunk kernel correctly rejects outlier pixels."""
        np.random.seed(123)
        n_frames = 30
        plane_size = 8
        stack = np.random.randint(190, 210, (n_frames, plane_size)).astype(np.uint16)
        stack[5, 2] = 900
        stack[10, 2] = 850
        stack[15, 5] = 50

        total_sum = stack.sum(axis=0).astype(np.float64)
        total_sq = (stack.astype(np.float64) ** 2).sum(axis=0)
        total_n = np.full(plane_size, float(n_frames))

        c_sum, c_sq, c_n = sigma_clip_chunk_ops.sigma_clip_iterative_chunk(
            stack, total_sum, total_sq, total_n, 3.0, 3.0, 5
        )
        n_sum, n_sq, n_n = sigma_clip_chunk_ops.sigma_clip_iterative_chunk_numpy(
            stack, total_sum, total_sq, total_n, 3.0, 3.0, 5
        )

        np.testing.assert_array_equal(c_n, n_n)
        np.testing.assert_allclose(c_sum, n_sum, rtol=1e-10)
        self.assertEqual(c_n[2], 28.0)
        self.assertEqual(c_n[5], 29.0)
        for i in [0, 1, 3, 4, 6, 7]:
            self.assertEqual(c_n[i], 30.0)

    def test_sigma_clip_chunk_with_static_mask(self) -> None:
        """Chunk kernel respects a static mask (same for all frames)."""
        np.random.seed(789)
        n_frames = 20
        plane_size = 8
        stack = np.random.randint(100, 120, (n_frames, plane_size)).astype(np.uint16)
        stack[5, 3] = 900

        mask = np.ones((n_frames, plane_size), dtype=np.uint8)
        mask[:, 3] = 0
        mask[:, 7] = 0

        stack_f64 = stack.astype(np.float64)
        mask_f64 = mask.astype(np.float64)
        total_sum = (stack_f64 * mask_f64).sum(axis=0)
        total_sq = (stack_f64**2 * mask_f64).sum(axis=0)
        total_n = mask_f64.sum(axis=0)

        c_sum, c_sq, c_n = sigma_clip_chunk_ops.sigma_clip_iterative_chunk(
            stack, total_sum, total_sq, total_n, 3.0, 3.0, 5, mask=mask
        )
        n_sum, n_sq, n_n = sigma_clip_chunk_ops.sigma_clip_iterative_chunk_numpy(
            stack, total_sum, total_sq, total_n, 3.0, 3.0, 5, mask=mask
        )

        np.testing.assert_array_equal(c_n, n_n)
        np.testing.assert_allclose(c_sum, n_sum, rtol=1e-10)
        self.assertEqual(c_n[3], 0.0)
        self.assertEqual(c_n[7], 0.0)
        for i in [0, 1, 2, 4, 5, 6]:
            self.assertEqual(c_n[i], 20.0)

    def test_sigma_clip_chunk_with_perframe_mask(self) -> None:
        """Chunk kernel handles per-frame masks."""
        np.random.seed(321)
        n_frames = 20
        plane_size = 6
        stack = np.random.randint(95, 105, (n_frames, plane_size)).astype(np.uint16)
        stack[0, 2] = 250

        mask = np.ones((n_frames, plane_size), dtype=np.uint8)
        mask[0, 0] = 0
        mask[0, 1] = 0

        stack_f64 = stack.astype(np.float64)
        mask_f64 = mask.astype(np.float64)
        total_sum = (stack_f64 * mask_f64).sum(axis=0)
        total_sq = (stack_f64**2 * mask_f64).sum(axis=0)
        total_n = mask_f64.sum(axis=0)

        c_sum, c_sq, c_n = sigma_clip_chunk_ops.sigma_clip_iterative_chunk(
            stack, total_sum, total_sq, total_n, 3.0, 3.0, 5, mask=mask
        )
        n_sum, n_sq, n_n = sigma_clip_chunk_ops.sigma_clip_iterative_chunk_numpy(
            stack, total_sum, total_sq, total_n, 3.0, 3.0, 5, mask=mask
        )

        np.testing.assert_array_equal(c_n, n_n)
        np.testing.assert_allclose(c_sum, n_sum, rtol=1e-10)
        self.assertEqual(c_n[0], 19.0)
        self.assertEqual(c_n[1], 19.0)
        self.assertEqual(c_n[2], 19.0)

    def test_sigma_clip_chunk_skip_zero_rgb_matches_numpy(self) -> None:
        """Chunk kernel skips RGB all-zero pixels consistently with numpy."""
        rng = np.random.default_rng(123)
        n_frames = 12
        spatial = 17
        channels = 3
        plane_size = spatial * channels
        stack = rng.integers(90, 120, size=(n_frames, plane_size), dtype=np.uint16)
        stack[:, 6:9] = 0
        stack[4, 12:15] = 0
        stack[3, 25] = 900

        mask = (rng.random((n_frames, plane_size)) > 0.2).astype(np.uint8)
        stack_f64 = stack.astype(np.float64)
        active = mask.astype(bool)
        zero_pixels = np.all(
            stack.reshape(n_frames, spatial, channels)[..., :3] == 0,
            axis=-1,
        )
        zero_flat = np.broadcast_to(
            zero_pixels[..., None], (n_frames, spatial, channels)
        ).reshape(n_frames, plane_size)
        active &= ~zero_flat
        active_f64 = active.astype(np.float64)
        total_sum = (stack_f64 * active_f64).sum(axis=0)
        total_sq = (stack_f64**2 * active_f64).sum(axis=0)
        total_n = active_f64.sum(axis=0)

        c_sum, c_sq, c_n = sigma_clip_chunk_ops.sigma_clip_iterative_chunk(
            stack,
            total_sum,
            total_sq,
            total_n,
            3.0,
            3.0,
            5,
            mask=mask,
            skip_zero_rgb=True,
            channels=channels,
        )
        n_sum, n_sq, n_n = sigma_clip_chunk_ops.sigma_clip_iterative_chunk_numpy(
            stack,
            total_sum,
            total_sq,
            total_n,
            3.0,
            3.0,
            5,
            mask=mask,
            skip_zero_rgb=True,
            channels=channels,
        )

        np.testing.assert_array_equal(c_n, n_n)
        np.testing.assert_allclose(c_sum, n_sum, rtol=1e-10)
        np.testing.assert_allclose(c_sq, n_sq, rtol=1e-10)
        np.testing.assert_array_equal(c_n[6:9], np.zeros(3))

    def test_sigma_clip_fused_chunk_with_mask(self) -> None:
        """Fused chunk kernel respects mask."""
        np.random.seed(654)
        n_frames = 25
        plane_size = 10
        stack = np.random.randint(80, 120, (n_frames, plane_size)).astype(np.uint16)
        stack[3, 4] = 250

        mask = np.ones((n_frames, plane_size), dtype=np.uint8)
        mask[:, 8] = 0

        c_sum, c_sq, c_n = sigma_clip_chunk_ops.sigma_clip_fused_chunk(
            stack, 3.0, 3.0, 5, mask=mask
        )
        n_sum, n_sq, n_n = sigma_clip_chunk_ops.sigma_clip_fused_chunk_numpy(
            stack, 3.0, 3.0, 5, mask=mask
        )

        np.testing.assert_array_equal(c_n, n_n)
        np.testing.assert_allclose(c_sum, n_sum, rtol=1e-10)
        self.assertEqual(c_n[8], 0.0)
        self.assertLess(c_n[4], 25.0)

    def test_sigma_clip_fused_chunk_can_force_numpy_fallback(self) -> None:
        """Fallback preference bypasses native fused chunk backends."""
        stack = np.arange(24, dtype=np.uint16).reshape(4, 6)
        expected = sigma_clip_chunk_ops.sigma_clip_fused_chunk_numpy(stack)

        with mock.patch.dict(
            "os.environ", {"HNW_CUSTOM_OPS_FALLBACK": "numpy"}, clear=False
        ):
            with mock.patch.object(
                sigma_clip_chunk_ops,
                "sigma_clip_fused_chunk_compiled",
                side_effect=AssertionError("native backend should not be called"),
            ):
                with mock.patch.object(
                    sigma_clip_chunk_ops,
                    "sigma_clip_fused_chunk_compiled_cuda",
                    side_effect=AssertionError("native backend should not be called"),
                ):
                    got = sigma_clip_chunk_ops.sigma_clip_fused_chunk(stack)

        for actual, expected_arr in zip(got, expected, strict=True):
            np.testing.assert_array_equal(actual, expected_arr)

    def test_sigma_clip_fused_chunk_skip_zero_rgb_matches_numpy(self) -> None:
        """Fused chunk kernel excludes RGB all-zero pixels in total stats."""
        rng = np.random.default_rng(456)
        n_frames = 14
        spatial = 19
        channels = 3
        plane_size = spatial * channels
        stack = rng.integers(80, 130, size=(n_frames, plane_size), dtype=np.uint16)
        stack[:, 9:12] = 0
        stack[2, 30:33] = 0
        stack[5, 44] = 700
        mask = (rng.random((n_frames, plane_size)) > 0.15).astype(np.uint8)

        c_sum, c_sq, c_n = sigma_clip_chunk_ops.sigma_clip_fused_chunk(
            stack, 3.0, 3.0, 5, mask=mask, skip_zero_rgb=True, channels=channels
        )
        n_sum, n_sq, n_n = sigma_clip_chunk_ops.sigma_clip_fused_chunk_numpy(
            stack, 3.0, 3.0, 5, mask=mask, skip_zero_rgb=True, channels=channels
        )

        np.testing.assert_array_equal(c_n, n_n)
        np.testing.assert_allclose(c_sum, n_sum, rtol=1e-10)
        np.testing.assert_allclose(c_sq, n_sq, rtol=1e-10)
        np.testing.assert_array_equal(c_n[9:12], np.zeros(3))

    def test_sigma_clip_fused_chunk_skip_zero_rgb_requires_full_pixels(self) -> None:
        """RGB zero-skip requires flattened data to contain complete pixels."""
        stack = np.arange(40, dtype=np.uint16).reshape(4, 10)
        with self.assertRaisesRegex(ValueError, "divisible by channels"):
            sigma_clip_chunk_ops.sigma_clip_fused_chunk_numpy(
                stack, skip_zero_rgb=True, channels=3
            )
        with self.assertRaisesRegex(ValueError, "divisible by channels"):
            sigma_clip_chunk_ops.sigma_clip_fused_chunk_compiled(
                stack, skip_zero_rgb=True, channels=3
            )

    def test_cpu_fused_rgb_tail_matches_explicit_validity(self) -> None:
        fused = self._compiled_module().sigma_clip_fused_chunk
        rng = np.random.default_rng(9876)
        for dtype in (np.uint8, np.uint16):
            rgb = rng.integers(0, np.iinfo(dtype).max, (3, 257, 3), dtype=dtype)
            rgb[0, ::7] = 0
            rgb[:, 128] = 0
            rgb[:, -1] = [[1, 4, 9], [2, 4, 10], [3, 4, 10]]
            stack = rgb.reshape(len(rgb), -1)
            mask = rng.choice(np.array([0, 2, 255], np.uint8), size=stack.shape)
            mask[:, -3:] = 255
            for channel_mask in (None, mask):
                with self.subTest(dtype=dtype, masked=channel_mask is not None):
                    valid = np.repeat(np.any(rgb != 0, axis=2), 3, axis=1)
                    if channel_mask is not None:
                        valid &= channel_mask != 0
                    expected = fused(stack, 0.0, 0.0, 3, valid, False, 1)
                    actual = fused(stack, 0.0, 0.0, 3, channel_mask, True, 3)
                    for got, ref in zip(actual, expected, strict=True):
                        np.testing.assert_array_equal(got, ref)
                    # Tail channels exercise singleton convergence, constant samples, and full rejection.
                    np.testing.assert_array_equal(actual[2][-3:], [1, 3, 3])

    def test_cpu_rgb_integer_cutoffs_match_explicit_validity(self) -> None:
        fused = self._compiled_module().sigma_clip_fused_chunk
        rng = np.random.default_rng(261)
        for dtype in (np.uint8, np.uint16):
            rgb = rng.integers(32, 64, (17, 131, 3), dtype=dtype)
            rgb[0, ::2, 0] = 0  # Only one zero channel, still eligible for rejection.
            rgb[1, ::3] = 0
            rgb[2, ::5, 2] = np.iinfo(dtype).max
            stack = rgb.reshape(len(rgb), -1)
            for mask in (None, rng.integers(0, 2, stack.shape, dtype=np.uint8)):
                valid = np.repeat(rgb.any(axis=2), 3, axis=1)
                if mask is not None:
                    valid &= mask != 0
                for high, low in ((1.5, 2.0), (1e30, 0.0), (0.0, 1e30), (-2.0, -3.0)):
                    expected = fused(stack, high, low, 5, valid, False, 1)
                    actual = fused(stack, high, low, 5, mask, True, 3)
                    for got, ref in zip(actual, expected, strict=True):
                        np.testing.assert_array_equal(got, ref)

    def _check_cutoff_rounding(self, fused, channels: int) -> None:
        # Round the product before adding/subtracting, as in NumPy.
        # ceil(15 - 10 * 1.4) is 1 (2 with FMA).
        # floor(0.8 + 1.5 * 2.8) is 4 (5 with FMA).
        cases = (
            ([1, 8, 20, 22, 24], 3.0, 1.4, 5, (75, 1525, 5)),
            ([5, 5, 3, 2, 2, 1, 1, 1] + [0] * 17, 2.8, 3.0, 1, (10, 20, 23)),
        )
        for samples, high, low, iterations, expected in cases:
            for dtype in (np.uint8, np.uint16):
                with self.subTest(high=high, low=low, dtype=dtype, channels=channels):
                    stack = np.repeat(np.array(samples, dtype)[:, None], 3, axis=1)
                    actual = fused(stack, high, low, iterations, None, False, channels)
                    for values, value in zip(actual, expected, strict=True):
                        np.testing.assert_array_equal(values, np.full(3, value))

    def test_numpy_cutoff_rounding(self) -> None:
        self._check_cutoff_rounding(sigma_clip_chunk_ops.sigma_clip_fused_chunk_numpy, 3)

    def test_cpu_cutoff_rounding(self) -> None:
        fused = self._compiled_module().sigma_clip_fused_chunk
        for channels in (1, 3):  # Generic iterative loop and tiled RGB kernel.
            self._check_cutoff_rounding(fused, channels)

    def test_cuda_cutoff_rounding(self) -> None:
        module = self._compiled_module()
        if not build_info().get("cuda") or not module.cuda_memory_info().get("available"):
            self.skipTest("CUDA runtime unavailable")
        self._check_cutoff_rounding(module.sigma_clip_fused_chunk_cuda, 3)

    def test_numpy_preserves_singleton_when_other_pixels_keep_iterating(self) -> None:
        # The first column clips to 200, the second to 2. Re-evaluating a
        # singleton with a fake count of two restores all three original values.
        stack = np.array([[100, 1, 9, 0, 20], [200, 2, 9, 0, 20], [340, 3, 9, 0, 20],
                          [0, 0, 0, 0, 20], [0, 0, 0, 0, 100]], np.uint16)
        mask = (stack != 0).astype(np.uint8)
        mask[1:, 2] = 0
        for iterations in (1, 2, 5):
            sums, squares, counts = sigma_clip_chunk_ops.sigma_clip_fused_chunk_numpy(
                stack, 0.5, 0.5, iterations, mask
            )
            np.testing.assert_array_equal(sums, [200, 2, 9, 0, 80])
            np.testing.assert_array_equal(squares, [40000, 4, 81, 0, 1600])
            np.testing.assert_array_equal(counts, [1, 1, 1, 0, 4])

    def test_cpu_window_tiles_include_valid_black_samples(self) -> None:
        fused = self._compiled_module().sigma_clip_fused_chunk
        for dtype in (np.uint8, np.uint16):
            stack = np.repeat(np.array([0, 0, 90, 100, 110], dtype)[:, None], 129 * 3, axis=1)
            mask = np.ones_like(stack, dtype=np.uint8)
            mask[:2, 1::3] = 0
            mask[:, 2::3] = 0
            for valid in (None, mask):
                # With one channel the same data takes the independent generic loop.
                expected = fused(stack, 3.0, 3.0, 5, valid, False, 1)
                actual = fused(stack, 3.0, 3.0, 5, valid, False, 3)
                for got, ref in zip(actual, expected, strict=True):
                    np.testing.assert_array_equal(got, ref)
                np.testing.assert_array_equal(actual[2][::3], 5)
                np.testing.assert_array_equal(actual[0][::3], 300)
            # channels is only a hint when skip_zero_rgb is disabled.
            partial = np.ascontiguousarray(stack[:, :-1])
            for got, ref in zip(fused(partial, 3., 3., 5, None, False, 3),
                                fused(partial, 3., 3., 5, None, False, 1), strict=True):
                np.testing.assert_array_equal(got, ref)

    def test_rgb_window_matches_numpy_with_spatial_masks(self) -> None:
        kernel = self._compiled_module().sigma_clip_rgb_window
        rng = np.random.default_rng(739)
        for dtype in (np.uint8, np.uint16):
            stack = rng.integers(0, 255, (5, 2, 129, 3), dtype=dtype)
            stack[0, :, ::2] = 0
            stack[:, 0, 0] = np.array([1, 8, 20, 22, 24])[:, None]
            stack[:, 0, 1] = np.iinfo(dtype).max
            stack[:, 0, 2] = [[0, 1, 2], [1, 2, 3], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
            masks = rng.choice(np.array([0, 1, 255], np.uint8), size=stack.shape[:3])
            masks[:, 0, :4] = 255
            masks[2:, 0, 2] = 0
            masks[:, 0, 3] = 0
            frames = tuple(frame.copy() for frame in stack)
            for mask in (None, masks[0], masks):
                valid = np.broadcast_to(1 if mask is None else mask, stack.shape[:3])
                expanded = np.repeat(valid.reshape(5, -1), 3, axis=1).astype(np.uint8)
                sums, _, counts = sigma_clip_chunk_ops.sigma_clip_fused_chunk_numpy(
                    stack.reshape(5, -1), 3., 1.4, 5, expanded, False, 3)
                expected = np.rint(sums / np.maximum(counts, 1)).reshape(stack.shape[1:])
                result = kernel(frames, mask, 3., 1.4, 5)
                np.testing.assert_array_equal(result, expected.astype(dtype), strict=True)
            np.testing.assert_array_equal(result[0, 2], [0, 2, 2])
            np.testing.assert_array_equal(result[0, 3], 0)
            np.testing.assert_array_equal(frames, stack)

    def test_rgb_window_validates_frames_and_masks(self) -> None:
        kernel = self._compiled_module().sigma_clip_rgb_window
        frame = np.zeros((2, 4, 3), np.uint16)
        with self.assertRaisesRegex(ValueError, "frames"):
            kernel((frame, frame[:1]), None, 3., 3., 5)
        with self.assertRaisesRegex(ValueError, "masks"):
            kernel((frame,), np.ones((2, 2, 4), np.uint8), 3., 3., 5)
        with self.assertRaises(TypeError):
            kernel((frame[:, ::-1],), None, 3., 3., 5)

    def test_window_backend_and_fallback(self) -> None:
        ops = sigma_clip_chunk_ops
        frames = tuple(np.full((2, 7, 3), x, np.uint16) for x in (0, 10, 20))
        mask = np.ones((2, 7), bool)
        mask[0, 0] = False
        expected = frames[1].copy()
        expected[0, 0] = 0
        with mock.patch.object(ops, "_fallback_preference", return_value="numpy"):
            np.testing.assert_array_equal(ops.sigma_clip_window(frames, mask), expected)
            np.testing.assert_array_equal(ops.sigma_clip_window(
                np.stack(frames), np.stack([mask] * 3)), expected)
        module = self._compiled_module()
        with mock.patch.object(ops, "_fallback_preference", return_value="cpu"):
            with mock.patch.object(ops, "_run_fused_chunk", side_effect=AssertionError):
                np.testing.assert_array_equal(ops.sigma_clip_window(frames, mask), expected)
            with mock.patch.object(module, "sigma_clip_rgb_window",
                                   side_effect=RuntimeError("clip failed")):
                with self.assertRaisesRegex(RuntimeError, "clip failed"):
                    ops.sigma_clip_window(frames, mask)
            with mock.patch.object(module, "sigma_clip_rgb_window", None):
                np.testing.assert_array_equal(ops.sigma_clip_window(frames, mask), expected)

    def test_short_window_mean_matches_full_clipping(self) -> None:
        ops = sigma_clip_chunk_ops
        rng = np.random.default_rng(821)
        for dtype in (np.uint8, np.uint16):
            limit = np.iinfo(dtype).max
            for n in range(1, 11):
                stack = rng.integers(0, limit + 1, (n, 1, 129, 3), dtype=dtype)
                stack[:, 0, :3] = (0, limit, limit)
                stack[0, 0, 0] = (limit, 0, limit - 1)
                stack[:, 0, 1] = 0
                stack[0, 0, 2] = limit - 1
                masks = rng.choice(np.array([0, 1, 255], np.uint8), size=stack.shape[:3])
                masks[:, :, :3] = 255
                masks[:, :, 3] = 0
                for mask in (None, masks[0], masks):
                    valid = np.broadcast_to(1 if mask is None else mask, stack.shape[:3])
                    expanded = np.repeat(valid.reshape(n, -1), 3, axis=1).astype(np.uint8)
                    sums, _, counts = ops.sigma_clip_fused_chunk_numpy(
                        stack.reshape(n, -1), 3., 3., 5, expanded, channels=3)
                    expected = np.rint(sums / np.maximum(counts, 1)).reshape(stack.shape[1:])
                    with self.subTest(dtype=dtype, n=n, mask_dim=np.ndim(mask)):
                        actual = ops.sigma_clip_window(tuple(stack), mask)
                        np.testing.assert_array_equal(actual, expected.astype(dtype), strict=True)

    def test_short_window_parallel_zero_pass_with_spatial_masks(self) -> None:
        kernel = self._compiled_module().sigma_clip_rgb_window
        rng = np.random.default_rng(452)
        # Cross the 16,384-pixel OpenMP threshold with an uneven row width.
        for dtype in (np.uint8, np.uint16):
            stack = rng.integers(0, np.iinfo(dtype).max + 1, (5, 130, 131, 3), dtype=dtype)
            masks = rng.choice(np.array([0, 255], np.uint8), size=stack.shape[:3])
            valid = masks[..., None] != 0
            sums = np.sum(stack, axis=0, where=valid)
            expected = np.rint(sums / np.maximum(valid.sum(axis=0), 1)).astype(dtype)
            actual = kernel(tuple(stack), masks, 3., 3., 0)
            np.testing.assert_array_equal(actual, expected, strict=True)

    def test_short_window_auto_prefers_zero_pass_cpu(self) -> None:
        ops = sigma_clip_chunk_ops
        module = self._compiled_module()
        # Independent even counts test 0.5 -> 0 and 2.5 -> 2, including a shortened edge.
        frames = np.repeat(np.array([[1, 2], [0, 3], [0, 9], [1, 9]], np.uint16)
                           [:, None, :, None], 3, axis=3)
        masks = np.full(frames.shape[:3], 255, np.uint8)
        masks[2:, :, 1] = 0
        with (
            mock.patch.object(ops, "_fallback_preference", return_value="auto"),
            mock.patch.object(module, "sigma_clip_rgb_window", wraps=module.sigma_clip_rgb_window) as kernel,
        ):
            result, path = ops._run_window(frames, masks, 3., 3., 5)
        self.assertEqual(path, "cpu_rgb_window")
        self.assertEqual(kernel.call_args.args[-1], 0)
        np.testing.assert_array_equal(result[0, :, 0], [0, 2])

    def test_window_must_still_reject_outliers(self) -> None:
        for n, high, low, outlier, background in (
            (11, 3., 3., 60000, 0),
            (5, 1.4, 3., 60000, 0),
            (5, 3., 1.4, 0, 60000),
        ):
            with self.subTest(n=n, high=high, low=low):
                frames = np.full((n, 1, 17, 3), background, np.uint16)
                frames[0] = outlier
                actual = sigma_clip_chunk_ops.sigma_clip_window(frames, None, high, low)
                np.testing.assert_array_equal(actual, background)

    def test_short_window_preserves_auto_without_direct_rgb(self) -> None:
        ops = sigma_clip_chunk_ops
        stack = np.arange(5 * 2 * 7 * 3, dtype=np.uint16).reshape(5, 2, 7, 3)
        with (
            mock.patch.object(ops, "_fallback_preference", return_value="auto"),
            mock.patch.object(ops, "_load_compiled_module_result", return_value=(object(), None)),
            mock.patch.object(ops, "_select_sigma_clip_fused_chunk_backend",
                              wraps=ops._select_sigma_clip_fused_chunk_backend) as select,
        ):
            for data in (stack, stack[:, :, ::-1], stack[..., 0], np.repeat(stack[..., :1], 4, axis=3)):
                result, path = ops._run_window(data, None, 3., 3., 5)
                self.assertEqual(select.call_args.args[0], "auto")
                self.assertEqual(path, "numpy")
                np.testing.assert_array_equal(result, np.rint(data.mean(axis=0)))

    def test_window_cuda_selection_preserves_spatial_masks(self) -> None:
        ops = sigma_clip_chunk_ops
        module = self._compiled_module()
        if not build_info().get("cuda") or not module.cuda_memory_info().get("available"):
            self.skipTest("CUDA runtime unavailable")
        stack = np.broadcast_to(np.array([0, 10, 20], np.uint16)[:, None, None, None],
                                (3, 2, 7, 3)).copy()
        masks = np.ones(stack.shape[:3], np.uint8)
        masks[0, 0] = 0
        with mock.patch.object(ops, "_fallback_preference", return_value="auto"), \
                mock.patch.object(module, "sigma_clip_rgb_window_cuda",
                                  wraps=module.sigma_clip_rgb_window_cuda) as cuda:
            shared = ops.sigma_clip_window(tuple(stack), masks[0], 1., 1.)
            per_frame = ops.sigma_clip_window(stack, masks, 1., 1.)
        self.assertEqual(cuda.call_count, 2)
        np.testing.assert_array_equal(shared[0], 0)
        np.testing.assert_array_equal(per_frame[0], 15)
        np.testing.assert_array_equal(shared[1], 10)
        np.testing.assert_array_equal(per_frame[1], 10)

    def test_cuda_rgb_window_output_and_admission(self) -> None:
        ops = sigma_clip_chunk_ops
        module = self._compiled_module()
        if not build_info().get("cuda") or not module.cuda_memory_info().get("available"):
            self.skipTest("CUDA runtime unavailable")
        self.addCleanup(module.clear_cuda_host_io_cache)
        rng = np.random.default_rng(451)
        for dtype in (np.uint8, np.uint16):
            for n, sigma in ((5, 1.4), (11, 3.)):
                stack = rng.integers(0, np.iinfo(dtype).max + 1, (n, 3, 257, 3), dtype=dtype)
                stack[:, 0, :2] = 0
                stack[0, 0, 0] = np.iinfo(dtype).max
                stack[:2, 0, 1] = [[1, 2, 7], [2, 3, 8]]
                masks = rng.choice(np.array([0, 1, 255], np.uint8), size=stack.shape[:3])
                masks[:, 0, :3] = 255
                masks[2:, 0, 1] = 0
                masks[:, 0, 2] = 0
                frames = tuple(frame.copy() for frame in stack)
                for mask in (None, masks[0], masks):
                    with mock.patch.object(ops, "_fallback_preference", return_value="numpy"):
                        ref = ops.sigma_clip_window(stack, mask, sigma, sigma)
                    module.clear_cuda_host_io_cache()
                    with (
                        mock.patch.object(ops, "_fallback_preference", return_value="auto"),
                        mock.patch.object(ops, "_run_admitted_cuda", wraps=ops._run_admitted_cuda) as admit,
                    ):
                        result, backend = ops._run_window(frames, mask, sigma, sigma, 5)
                    self.assertEqual(backend, "cuda_rgb_window")
                    np.testing.assert_array_equal(result, ref, strict=True)
                    peak = stack.nbytes + result.nbytes + (0 if mask is None else mask.nbytes)
                    self.assertEqual(admit.call_args.args[0].peak_device_bytes, peak)
                    self.assertEqual(module.cuda_host_io_cache_info()["last_device_peak_bytes"], peak)
                np.testing.assert_array_equal(frames, stack)

    def test_cuda_rgb_window_only_retries_typed_failures_on_direct_cpu(self) -> None:
        ops = sigma_clip_chunk_ops
        module = mock.Mock()
        module.sigma_clip_rgb_window_cuda = mock.Mock()
        module.sigma_clip_rgb_window = mock.Mock(return_value=np.zeros((1, 3, 3), np.uint16))
        selected = backend_registry.select_backend(
            "sigma_clip_window", load_module=lambda: (module, None), build_info={"cuda": True})
        frames = np.zeros((5, 1, 3, 3), np.uint16)
        with (
            mock.patch.object(ops, "_fallback_preference", return_value="auto"),
            mock.patch.object(ops, "_resolve_backend", return_value=selected),
            mock.patch.object(ops, "_load_compiled_module_result", return_value=(module, None)),
            mock.patch.object(ops, "_run_fused_chunk", side_effect=AssertionError),
            mock.patch.object(ops, "_run_admitted_cuda") as launch,
        ):
            launch.side_effect = CustomOpResourceExhaustedError("no VRAM")
            result, backend = ops._run_window(frames, None, 1.4, 1.4, 5)
            self.assertEqual(backend, "cpu_rgb_window")
            np.testing.assert_array_equal(result, 0)
            launch.side_effect = RuntimeError("kernel failed")
            with self.assertRaisesRegex(RuntimeError, "kernel failed"):
                ops.sigma_clip_window(frames, rej_high=1.4)
            module.sigma_clip_rgb_window.assert_called_once()
            self.assertEqual(launch.call_count, 2)

    def test_window_prefers_direct_cpu_over_stacked_cuda(self) -> None:
        ops = sigma_clip_chunk_ops
        stack = np.full((3, 2, 4, 3), 17, np.uint16)
        module = mock.Mock(spec=["sigma_clip_fused_chunk_cuda", "sigma_clip_rgb_window"])
        module.sigma_clip_fused_chunk_cuda = mock.Mock(side_effect=AssertionError)
        module.sigma_clip_rgb_window = mock.Mock(return_value=stack[0].copy())
        with (
            mock.patch.object(ops, "_fallback_preference", return_value="auto"),
            mock.patch.object(ops, "_load_compiled_module_result", return_value=(module, None)),
            mock.patch.object(ops, "_run_fused_chunk", side_effect=AssertionError),
        ):
            _, backend = ops._run_window(stack, None, 1., 1., 5)
        self.assertEqual(backend, "cpu_rgb_window")
        module.sigma_clip_rgb_window.assert_called_once()

    def test_window_logs_the_backend_that_completed_after_retry(self) -> None:
        ops = sigma_clip_chunk_ops
        cuda = backend_registry.BackendSelection(
            backend_registry.BackendCandidate(
                "sigma_clip_fused_chunk", "cuda_host_io", "sigma_clip_fused_chunk_cuda"),
            mock.Mock(),
        )
        frames = np.full((3, 2, 7, 4), 17, np.uint16)  # stacked fallback
        with (
            mock.patch.object(ops, "_resolve_backend", return_value=cuda),
            mock.patch.object(ops, "sigma_clip_fused_chunk_compiled_cuda",
                              side_effect=CustomOpResourceExhaustedError("too large")),
            mock.patch.object(backend_registry, "resolve_after_resource_exhausted",
                              return_value=backend_registry.BackendSelection(None, None)),
            mock.patch.object(ops, "debug_enabled", return_value=True),
            mock.patch.object(ops, "_debug_log") as log,
        ):
            result = ops.sigma_clip_window(frames, rej_high=1.)
        np.testing.assert_array_equal(result, 17)
        log.assert_called_with("sigma_clip_window: backend=numpy")

    def test_sigma_clip_fused_chunk_cuda_requires_full_pixels(self) -> None:
        """CUDA wrapper validates RGB zero-skip shape before launching kernels."""
        if not build_info().get("cuda"):
            self.skipTest("CUDA sigma clip backend is not built")
        stack = np.arange(40, dtype=np.uint16).reshape(4, 10)

        with self.assertRaisesRegex(ValueError, "divisible by channels"):
            sigma_clip_chunk_ops.sigma_clip_fused_chunk_compiled_cuda(
                stack, skip_zero_rgb=True, channels=3
            )

    def test_sigma_clip_fused_chunk_cuda_matches_numpy(self) -> None:
        """CUDA fused chunk backend matches numpy when a CUDA device is available."""
        if not build_info().get("cuda"):
            self.skipTest("CUDA sigma clip backend is not built")

        rng = np.random.default_rng(987)
        n_frames = 18
        spatial = 32
        channels = 3
        plane_size = spatial * channels
        stack = rng.integers(80, 140, size=(n_frames, plane_size), dtype=np.uint16)
        stack[0, 12] = 900
        stack[:, 21:24] = 0
        mask = (rng.random((n_frames, plane_size)) > 0.2).astype(np.uint8)

        try:
            c_sum, c_sq, c_n = (
                sigma_clip_chunk_ops.sigma_clip_fused_chunk_compiled_cuda(
                    stack, 3.0, 3.0, 5, mask=mask, skip_zero_rgb=True, channels=channels
                )
            )
        except RuntimeError as exc:
            if is_cuda_runtime_unavailable_error(exc):
                self.skipTest(f"CUDA sigma clip runtime unavailable: {exc}")
            raise

        n_sum, n_sq, n_n = sigma_clip_chunk_ops.sigma_clip_fused_chunk_numpy(
            stack, 3.0, 3.0, 5, mask=mask, skip_zero_rgb=True, channels=channels
        )

        np.testing.assert_array_equal(c_n, n_n)
        np.testing.assert_allclose(c_sum, n_sum, rtol=1e-10)
        np.testing.assert_allclose(c_sq, n_sq, rtol=1e-10)

    def test_cuda_mean_only_rounding_and_workspace(self) -> None:
        module = self._compiled_module()
        if not build_info().get("cuda") or not module.cuda_memory_info().get("available"):
            self.skipTest("CUDA sigma clip runtime unavailable")
        self.addCleanup(module.clear_cuda_host_io_cache)
        for dtype in (np.uint8, np.uint16):
            stack = np.array([[1, 2, 7, 0, 0, 0], [2, 3, 8, 4, 5, 6]], dtype=dtype)
            mask = np.ones_like(stack, dtype=np.uint8)
            mask[:, 4] = 0
            module.clear_cuda_host_io_cache()
            with mock.patch.object(sigma_clip_chunk_ops, "_run_admitted_cuda",
                                   wraps=sigma_clip_chunk_ops._run_admitted_cuda) as admitted:
                mean = sigma_clip_chunk_ops.sigma_clip_fused_chunk_compiled_cuda(
                    stack, 0., 0., mask=mask, skip_zero_rgb=True, channels=3,
                    mean_only=True)
            np.testing.assert_array_equal(mean, [2, 2, 8, 4, 0, 6])
            self.assertEqual(mean.dtype, np.float64)
            expected = stack.nbytes + mask.nbytes + mean.nbytes
            self.assertEqual(admitted.call_args.args[0].peak_device_bytes, expected)
            self.assertEqual(module.cuda_host_io_cache_info()["last_device_peak_bytes"], expected)

    def test_sigma_clip_fused_chunk_cuda_runtime_falls_back_to_cpu(self) -> None:
        """Public fused dispatch falls back to CPU when CUDA runtime is unavailable."""
        stack = np.arange(24, dtype=np.uint16).reshape(4, 6)
        expected = tuple(
            np.full(6, value, dtype=np.float64) for value in (1.0, 2.0, 3.0)
        )
        cuda_candidate = backend_registry.BackendCandidate(
            "sigma_clip_fused_chunk",
            "cuda_host_io",
            "sigma_clip_fused_chunk_cuda",
            priority=10,
            build_flag="cuda",
        )
        cuda_selection = backend_registry.BackendSelection(
            cuda_candidate,
            mock.Mock(),
        )

        with mock.patch.object(
            sigma_clip_chunk_ops, "_resolve_backend", return_value=cuda_selection
        ):
            with mock.patch.object(
                sigma_clip_chunk_ops,
                "sigma_clip_fused_chunk_compiled_cuda",
                side_effect=RuntimeError(
                    "sigma_clip_fused_chunk_cuda cudaGetDevice: no CUDA-capable device is detected"
                ),
            ):
                cpu_fallback = mock.Mock(return_value=expected)
                with mock.patch.object(
                    backend_registry,
                    "resolve_after_runtime_unavailable",
                    return_value=backend_registry.BackendSelection(
                        backend_registry.BackendCandidate(
                            "sigma_clip_fused_chunk",
                            "openmp_cpu",
                            "sigma_clip_fused_chunk",
                        ),
                        mock.Mock(),
                    ),
                ):
                    with mock.patch.object(
                        sigma_clip_chunk_ops,
                        "sigma_clip_fused_chunk_compiled",
                        cpu_fallback,
                    ):
                        got = sigma_clip_chunk_ops.sigma_clip_fused_chunk(stack)

        for actual, expected_arr in zip(got, expected, strict=True):
            np.testing.assert_array_equal(actual, expected_arr)
        cpu_fallback.assert_called_once()

    def test_sigma_clip_fused_chunk_cpu_backend_error_propagates(self) -> None:
        """Direct CPU backend failures are not silently converted to numpy."""
        stack = np.arange(24, dtype=np.uint16).reshape(4, 6)
        cpu_candidate = backend_registry.BackendCandidate(
            "sigma_clip_fused_chunk",
            "openmp_cpu",
            "sigma_clip_fused_chunk",
            priority=1,
        )
        cpu_selection = backend_registry.BackendSelection(
            cpu_candidate,
            mock.Mock(),
        )

        with mock.patch.object(
            sigma_clip_chunk_ops, "_resolve_backend", return_value=cpu_selection
        ):
            with mock.patch.object(
                sigma_clip_chunk_ops,
                "sigma_clip_fused_chunk_compiled",
                side_effect=RuntimeError("native CPU bug"),
            ):
                with mock.patch.object(
                    sigma_clip_chunk_ops,
                    "sigma_clip_fused_chunk_numpy",
                    side_effect=AssertionError("numpy backend should not be called"),
                ):
                    with self.assertRaisesRegex(RuntimeError, "native CPU bug"):
                        sigma_clip_chunk_ops.sigma_clip_fused_chunk(stack)

    def test_sigma_clip_fused_chunk_cuda_runtime_falls_back_to_numpy(self) -> None:
        """Public fused dispatch falls back to numpy if CUDA and CPU are unavailable."""
        stack = np.arange(24, dtype=np.uint16).reshape(4, 6)
        expected = sigma_clip_chunk_ops.sigma_clip_fused_chunk_numpy(stack)
        cuda_candidate = backend_registry.BackendCandidate(
            "sigma_clip_fused_chunk",
            "cuda_host_io",
            "sigma_clip_fused_chunk_cuda",
            priority=10,
            build_flag="cuda",
        )
        cuda_selection = backend_registry.BackendSelection(
            cuda_candidate,
            mock.Mock(),
        )

        with mock.patch.object(
            sigma_clip_chunk_ops, "_resolve_backend", return_value=cuda_selection
        ):
            with mock.patch.object(
                sigma_clip_chunk_ops,
                "sigma_clip_fused_chunk_compiled_cuda",
                side_effect=RuntimeError(
                    "sigma_clip_fused_chunk_cuda cudaGetDevice: no CUDA-capable device is detected"
                ),
            ):
                with mock.patch.object(
                    backend_registry,
                    "resolve_after_runtime_unavailable",
                    return_value=backend_registry.BackendSelection(
                        None,
                        mock.Mock(),
                        "mock CPU backend unavailable",
                    ),
                ):
                    got = sigma_clip_chunk_ops.sigma_clip_fused_chunk(stack)

        for actual, expected_arr in zip(got, expected, strict=True):
            np.testing.assert_array_equal(actual, expected_arr)

    def test_sigma_clip_fused_chunk_cuda_fallback_propagates_cpu_value_error(
        self,
    ) -> None:
        """CUDA runtime fallback does not hide CPU validation failures."""
        stack = np.arange(24, dtype=np.uint16).reshape(4, 6)
        cuda_candidate = backend_registry.BackendCandidate(
            "sigma_clip_fused_chunk",
            "cuda_host_io",
            "sigma_clip_fused_chunk_cuda",
            priority=10,
            build_flag="cuda",
        )
        cuda_selection = backend_registry.BackendSelection(
            cuda_candidate,
            mock.Mock(),
        )

        with mock.patch.object(
            sigma_clip_chunk_ops, "_resolve_backend", return_value=cuda_selection
        ):
            with mock.patch.object(
                sigma_clip_chunk_ops,
                "sigma_clip_fused_chunk_compiled_cuda",
                side_effect=RuntimeError(
                    "sigma_clip_fused_chunk_cuda cudaGetDevice: no CUDA-capable device is detected"
                ),
            ):
                cpu_fallback = mock.Mock(
                    side_effect=ValueError("bad CPU fallback input")
                )
                with mock.patch.object(
                    backend_registry,
                    "resolve_after_runtime_unavailable",
                    return_value=backend_registry.BackendSelection(
                        backend_registry.BackendCandidate(
                            "sigma_clip_fused_chunk",
                            "openmp_cpu",
                            "sigma_clip_fused_chunk",
                        ),
                        mock.Mock(),
                    ),
                ):
                    with mock.patch.object(
                        sigma_clip_chunk_ops,
                        "sigma_clip_fused_chunk_compiled",
                        cpu_fallback,
                    ):
                        with mock.patch.object(
                            sigma_clip_chunk_ops,
                            "sigma_clip_fused_chunk_numpy",
                            side_effect=AssertionError(
                                "numpy backend should not be called"
                            ),
                        ):
                            with self.assertRaisesRegex(
                                ValueError, "bad CPU fallback input"
                            ):
                                sigma_clip_chunk_ops.sigma_clip_fused_chunk(stack)

    def test_sigma_clip_fused_chunk_cuda_fallback_propagates_cpu_runtime_error(
        self,
    ) -> None:
        """CUDA runtime fallback does not hide CPU kernel RuntimeError failures."""
        stack = np.arange(24, dtype=np.uint16).reshape(4, 6)
        cuda_candidate = backend_registry.BackendCandidate(
            "sigma_clip_fused_chunk",
            "cuda_host_io",
            "sigma_clip_fused_chunk_cuda",
            priority=10,
            build_flag="cuda",
        )
        cuda_selection = backend_registry.BackendSelection(
            cuda_candidate,
            mock.Mock(),
        )

        with mock.patch.object(
            sigma_clip_chunk_ops, "_resolve_backend", return_value=cuda_selection
        ):
            with mock.patch.object(
                sigma_clip_chunk_ops,
                "sigma_clip_fused_chunk_compiled_cuda",
                side_effect=RuntimeError(
                    "sigma_clip_fused_chunk_cuda cudaGetDevice: no CUDA-capable device is detected"
                ),
            ):
                cpu_fallback = mock.Mock(side_effect=RuntimeError("native CPU bug"))
                with mock.patch.object(
                    backend_registry,
                    "resolve_after_runtime_unavailable",
                    return_value=backend_registry.BackendSelection(
                        backend_registry.BackendCandidate(
                            "sigma_clip_fused_chunk",
                            "openmp_cpu",
                            "sigma_clip_fused_chunk",
                        ),
                        mock.Mock(),
                    ),
                ):
                    with mock.patch.object(
                        sigma_clip_chunk_ops,
                        "sigma_clip_fused_chunk_compiled",
                        cpu_fallback,
                    ):
                        with mock.patch.object(
                            sigma_clip_chunk_ops,
                            "sigma_clip_fused_chunk_numpy",
                            side_effect=AssertionError(
                                "numpy backend should not be called"
                            ),
                        ):
                            with self.assertRaisesRegex(RuntimeError, "native CPU bug"):
                                sigma_clip_chunk_ops.sigma_clip_fused_chunk(stack)

    def test_sigma_clip_fused_chunk_does_not_cache_runtime_decision(self) -> None:
        stack = np.arange(24, dtype=np.uint16).reshape(4, 6)
        cpu_selection = backend_registry.BackendSelection(
            backend_registry.BackendCandidate(
                "sigma_clip_fused_chunk",
                "openmp_cpu",
                "sigma_clip_fused_chunk",
            ),
            mock.Mock(),
        )
        cuda_selection = backend_registry.BackendSelection(
            backend_registry.BackendCandidate(
                "sigma_clip_fused_chunk",
                "cuda_host_io",
                "sigma_clip_fused_chunk_cuda",
            ),
            mock.Mock(),
        )
        cpu_result = tuple(
            np.full(6, value, dtype=np.float64) for value in (1.0, 2.0, 3.0)
        )
        cuda_result = tuple(
            np.full(6, value, dtype=np.float64) for value in (4.0, 5.0, 6.0)
        )

        with mock.patch.object(
            sigma_clip_chunk_ops,
            "_resolve_backend",
            side_effect=[cpu_selection, cuda_selection],
        ) as resolver:
            with mock.patch.object(
                sigma_clip_chunk_ops,
                "sigma_clip_fused_chunk_compiled",
                return_value=cpu_result,
            ):
                with mock.patch.object(
                    sigma_clip_chunk_ops,
                    "sigma_clip_fused_chunk_compiled_cuda",
                    return_value=cuda_result,
                ) as cuda_backend:
                    first = sigma_clip_chunk_ops.sigma_clip_fused_chunk(stack)
                    second = sigma_clip_chunk_ops.sigma_clip_fused_chunk(stack)

        self.assertEqual(resolver.call_count, 2)
        cuda_backend.assert_called_once()
        np.testing.assert_array_equal(first[0], cpu_result[0])
        np.testing.assert_array_equal(second[0], cuda_result[0])

    def test_sigma_clip_fused_chunk_unstructured_oom_error_propagates(self) -> None:
        stack = np.arange(24, dtype=np.uint16).reshape(4, 6)
        cuda_selection = backend_registry.BackendSelection(
            backend_registry.BackendCandidate(
                "sigma_clip_fused_chunk",
                "cuda_host_io",
                "sigma_clip_fused_chunk_cuda",
            ),
            mock.Mock(),
        )

        with mock.patch.object(
            sigma_clip_chunk_ops,
            "_resolve_backend",
            return_value=cuda_selection,
        ):
            with mock.patch.object(
                sigma_clip_chunk_ops,
                "sigma_clip_fused_chunk_compiled_cuda",
                side_effect=RuntimeError("cudaMalloc: out of memory"),
            ):
                with mock.patch.object(
                    sigma_clip_chunk_ops,
                    "sigma_clip_fused_chunk_numpy",
                    side_effect=AssertionError("numpy backend should not run"),
                ):
                    with self.assertRaisesRegex(RuntimeError, "out of memory"):
                        sigma_clip_chunk_ops.sigma_clip_fused_chunk(stack)

    def test_sigma_clip_fused_chunk_typed_resource_error_falls_back_to_cpu(
        self,
    ) -> None:
        self._compiled_module()
        stack = np.arange(10, dtype=np.uint16).reshape(2, 5)
        cuda_selection = backend_registry.BackendSelection(
            backend_registry.BackendCandidate(
                "sigma_clip_fused_chunk",
                "cuda_host_io",
                "sigma_clip_fused_chunk_cuda",
            ),
            mock.Mock(),
        )
        cpu_selection = backend_registry.BackendSelection(
            backend_registry.BackendCandidate(
                "sigma_clip_fused_chunk",
                "openmp_cpu",
                "sigma_clip_fused_chunk",
            ),
            mock.Mock(),
        )
        with mock.patch.object(
            sigma_clip_chunk_ops,
            "_resolve_backend",
            return_value=cuda_selection,
        ):
            with mock.patch.object(
                sigma_clip_chunk_ops,
                "sigma_clip_fused_chunk_compiled_cuda",
                side_effect=CustomOpResourceExhaustedError(
                    "estimated VRAM is insufficient"
                ),
            ):
                with mock.patch.object(
                    backend_registry,
                    "resolve_after_resource_exhausted",
                    return_value=cpu_selection,
                ) as resource_resolver:
                    with mock.patch.object(
                        sigma_clip_chunk_ops,
                        "sigma_clip_fused_chunk_compiled",
                        wraps=sigma_clip_chunk_ops.sigma_clip_fused_chunk_compiled,
                    ) as cpu_backend:
                        result = sigma_clip_chunk_ops.sigma_clip_fused_chunk(stack, mean_only=True)

        np.testing.assert_array_equal(result, np.rint(stack.mean(axis=0)))
        resource_resolver.assert_called_once()
        cpu_backend.assert_called_once()

    @staticmethod
    def _compiled_module():
        module, error = sigma_clip_chunk_ops._load_compiled_module_result()
        if module is None:
            raise unittest.SkipTest(error or "compiled custom ops unavailable")
        return module

    def test_sigma_clip_fused_chunk_native_rejects_partial_rgb_pixels(self) -> None:
        """Native binding validates RGB zero-skip shape without the wrapper."""
        module = self._compiled_module()
        stack = np.arange(40, dtype=np.uint16).reshape(4, 10)

        with self.assertRaisesRegex(ValueError, "divisible by channels"):
            module.sigma_clip_fused_chunk(
                stack, 3.0, 3.0, 5, None, True, 3
            )

    def test_sigma_clip_iterative_chunk_native_rejects_partial_rgb_pixels(self) -> None:
        """Native iterative binding validates RGB zero-skip shape too."""
        module = self._compiled_module()
        plane_size = 10
        stack = np.arange(4 * plane_size, dtype=np.uint16).reshape(4, plane_size)
        total_sum = np.zeros(plane_size, dtype=np.float64)
        total_sq = np.zeros(plane_size, dtype=np.float64)
        total_n = np.zeros(plane_size, dtype=np.float64)

        with self.assertRaisesRegex(ValueError, "divisible by channels"):
            module.sigma_clip_iterative_chunk(
                stack, total_sum, total_sq, total_n, 3.0, 3.0, 5, None, True, 3
            )
