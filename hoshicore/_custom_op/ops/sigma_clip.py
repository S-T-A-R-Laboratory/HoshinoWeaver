"""Sigma-clip iterative chunk custom-op runtime backends."""

from __future__ import annotations

from functools import partial
from typing import Callable, Sequence

import numpy as np

from hoshicore._custom_op._dispatch import apply_compiled_threads as _apply_compiled_threads
from hoshicore._custom_op._dispatch import debug_enabled, debug_log
from hoshicore._custom_op._dispatch import fallback_preference as _fallback_preference
from hoshicore._custom_op._dispatch import load_compiled_module as _load_compiled_module_result
from hoshicore._custom_op.backend_registry import BackendSelection
from hoshicore._custom_op.backend_registry import native_backend_available as _native_backend_available
from hoshicore._custom_op.backend_registry import run_with_accelerator_fallback
from hoshicore._custom_op.backend_registry import resolve_backend as _resolve_backend
from hoshicore._custom_op.cuda_memory import cuda_chunk_memory_model, estimate_sigma_clip_window
from hoshicore._custom_op.cuda_memory import run_admitted_cuda as _run_admitted_cuda
from hoshicore.component.data_container import FastGaussianParam


_debug_log = partial(debug_log, "sigma_clip")


_SUPPORTED_DTYPES = (np.uint8, np.uint16)


def _compiled_backend_available(logical_op: str) -> tuple[bool, str | None]:
    return _native_backend_available(
        logical_op,
        _fallback_preference(),
        load_module=_load_compiled_module_result,
    )


def sigma_clip_iterative_chunk_native_available() -> bool:
    available, _ = _compiled_backend_available("sigma_clip_iterative_chunk")
    return available


def _validate_inputs(
    stack: np.ndarray,
    total_sum: np.ndarray,
    total_sq: np.ndarray,
    total_n: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    if stack.ndim != 2:
        raise ValueError(
            "sigma_clip_iterative_chunk: stack must be 2D (n_frames, plane_size)")
    if stack.shape[0] <= 0:
        raise ValueError(
            "sigma_clip_iterative_chunk: n_frames must be > 0")
    if stack.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            "sigma_clip_iterative_chunk: unsupported stack dtype; "
            "expected uint8/uint16")
    plane_size = stack.shape[1]
    if total_sum.size != plane_size or total_sq.size != plane_size or total_n.size != plane_size:
        raise ValueError(
            "sigma_clip_iterative_chunk: total stats size must match plane_size")

    if not stack.flags.c_contiguous:
        stack = np.ascontiguousarray(stack)
    total_sum = np.ascontiguousarray(total_sum, dtype=np.float64)
    total_sq = np.ascontiguousarray(total_sq, dtype=np.float64)
    total_n = np.ascontiguousarray(total_n, dtype=np.float64)

    if mask is not None:
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        if mask.ndim != 2 or mask.shape[0] != stack.shape[0] or mask.shape[1] != plane_size:
            raise ValueError(
                "sigma_clip_iterative_chunk: mask must have shape (n_frames, plane_size)")

    return stack, total_sum, total_sq, total_n, mask


def sigma_clip_iterative_chunk_numpy(
    stack: np.ndarray,
    total_sum: np.ndarray,
    total_sq: np.ndarray,
    total_n: np.ndarray,
    rej_high: float = 3.0,
    rej_low: float = 3.0,
    max_iter: int = 5,
    mask: np.ndarray | None = None,
    skip_zero_rgb: bool = False,
    channels: int = 1,
    *,
    _stack_f64: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Numpy fallback: per-pixel iterative sigma clip on a chunk."""
    stack, total_sum, total_sq, total_n, mask = _validate_inputs(
        stack, total_sum, total_sq, total_n, mask)

    n_frames, plane_size = stack.shape
    stack_f64 = _stack_f64
    if stack_f64 is None:
        stack_f64 = stack.astype(np.float64)
    elif stack_f64.shape != stack.shape or stack_f64.dtype != np.float64:
        raise ValueError(
            "sigma_clip_iterative_chunk: _stack_f64 must be float64 with stack shape")

    # Build zero-pixel mask for skip_zero_rgb (flattened data needs explicit channels)
    zero_frame_mask = None
    if skip_zero_rgb and channels >= 3:
        spatial = plane_size // channels
        stack_3d = stack.reshape(n_frames, spatial, channels)
        pixel_zero = np.all(stack_3d[..., :3] == 0, axis=-1)
        zero_frame_mask = np.broadcast_to(
            pixel_zero[..., np.newaxis], (n_frames, spatial, channels)
        ).reshape(n_frames, plane_size).astype(np.uint8)

    cur_sum = total_sum.copy()
    cur_sq = total_sq.copy()
    cur_n = total_n.copy()
    converged = np.zeros(plane_size, dtype=np.bool_)

    for _ in range(max_iter):
        # A singleton has no sample variance. Keep its last accepted statistics
        # even when other pixels need more iterations.
        converged |= cur_n <= 1
        if converged.all():
            break
        # Compute thresholds
        safe_n = np.where(cur_n > 1, cur_n, 2.0)
        mu = cur_sum / safe_n
        var = (cur_sq - cur_sum * cur_sum / safe_n) / (safe_n - 1.0)
        std = np.sqrt(np.maximum(var, 0.0))
        high = np.floor(mu + std * rej_high)
        low = np.ceil(mu - std * rej_low)

        # Scan all frames
        rej_sum = np.zeros(plane_size)
        rej_sq = np.zeros(plane_size)
        rej_n = np.zeros(plane_size)
        for f in range(n_frames):
            vals = stack_f64[f]
            valid = ~converged
            if mask is not None:
                valid = valid & (mask[f].astype(np.bool_))
            if zero_frame_mask is not None:
                valid = valid & (~zero_frame_mask[f].astype(np.bool_))
            rejected = valid & ((vals < low) | (vals > high))
            rej_sum += vals * rejected
            rej_sq += (vals * vals) * rejected
            rej_n += rejected

        # Update accepted
        new_n = total_n - rej_n
        new_sum = total_sum - rej_sum
        new_sq = total_sq - rej_sq

        # Convergence: n, sum, and sq all unchanged
        unchanged = (
            (new_n == cur_n) & (new_sum == cur_sum) & (new_sq == cur_sq)
        ) | converged
        converged |= unchanged & (~converged)

        # Handle all-rejected pixels: restore total stats
        all_rejected = (new_n <= 0) & (~converged)
        cur_sum[all_rejected] = total_sum[all_rejected]
        cur_sq[all_rejected] = total_sq[all_rejected]
        cur_n[all_rejected] = total_n[all_rejected]
        converged |= all_rejected

        # Update non-converged
        active = ~converged
        cur_sum[active] = new_sum[active]
        cur_sq[active] = new_sq[active]
        cur_n[active] = new_n[active]

        if converged.all():
            break

    return cur_sum, cur_sq, cur_n


def sigma_clip_iterative_chunk_compiled(
    stack: np.ndarray,
    total_sum: np.ndarray,
    total_sq: np.ndarray,
    total_n: np.ndarray,
    rej_high: float = 3.0,
    rej_low: float = 3.0,
    max_iter: int = 5,
    mask: np.ndarray | None = None,
    skip_zero_rgb: bool = False,
    channels: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compiled backend: delegates to C++ kernel."""
    module, _ = _load_compiled_module_result()
    if module is None or not hasattr(module, "sigma_clip_iterative_chunk"):
        raise RuntimeError("compiled custom op backend is unavailable")
    stack, total_sum, total_sq, total_n, mask = _validate_inputs(
        stack, total_sum, total_sq, total_n, mask)
    _apply_compiled_threads("sigma_clip_iterative_chunk", stack)
    return module.sigma_clip_iterative_chunk(
        stack, total_sum, total_sq, total_n,
        rej_high, rej_low, max_iter, mask,
        skip_zero_rgb, channels)


def sigma_clip_iterative_chunk(
    stack: np.ndarray,
    total_sum: np.ndarray,
    total_sq: np.ndarray,
    total_n: np.ndarray,
    rej_high: float = 3.0,
    rej_low: float = 3.0,
    max_iter: int = 5,
    mask: np.ndarray | None = None,
    skip_zero_rgb: bool = False,
    channels: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Iterative sigma clip on a 2D chunk stack.

    Args:
        stack: (n_frames, plane_size) uint8/uint16, C-contiguous
        total_sum: (plane_size,) float64 — total FGP sum_mu for this chunk
        total_sq: (plane_size,) float64 — total FGP square_sum
        total_n: (plane_size,) float64 — total FGP n
        rej_high: rejection threshold (sigma units, upper)
        rej_low: rejection threshold (sigma units, lower)
        max_iter: maximum iterations
        mask: optional (n_frames, plane_size) uint8, 1=valid 0=excluded
        skip_zero_rgb: skip pixels where R=G=B=0
        channels: number of channels (needed since data is flattened)

    Returns:
        (accepted_sum, accepted_sq, accepted_n) as float64 arrays
    """
    available, compiled_error = _compiled_backend_available("sigma_clip_iterative_chunk")
    if available:
        return sigma_clip_iterative_chunk_compiled(
            stack, total_sum, total_sq, total_n,
            rej_high, rej_low, max_iter, mask,
            skip_zero_rgb, channels)
    if compiled_error:
        _debug_log(f"compiled backend unavailable, reason: {compiled_error}")
    return sigma_clip_iterative_chunk_numpy(
        stack, total_sum, total_sq, total_n,
        rej_high, rej_low, max_iter, mask,
        skip_zero_rgb, channels)


# --- Fused variant: mean + iterative clip in one call ---


def _fused_output(output: tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray,
                  mean_only: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray:
    if mean_only and isinstance(output, tuple):
        return FastGaussianParam.rounded_mean(output[0], output[2])
    return output


def sigma_clip_fused_chunk_numpy(
    stack: np.ndarray,
    rej_high: float = 3.0,
    rej_low: float = 3.0,
    max_iter: int = 5,
    mask: np.ndarray | None = None,
    skip_zero_rgb: bool = False,
    channels: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Numpy fallback: compute mean then iterative clip."""
    if stack.ndim != 2:
        raise ValueError(
            "sigma_clip_fused_chunk: stack must be 2D (n_frames, plane_size)")
    if stack.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            "sigma_clip_fused_chunk: unsupported stack dtype; expected uint8/uint16")
    if not stack.flags.c_contiguous:
        stack = np.ascontiguousarray(stack)

    n_frames, plane_size = stack.shape
    if skip_zero_rgb and channels >= 3 and plane_size % channels != 0:
        raise ValueError(
            "sigma_clip_fused_chunk: plane_size must be divisible by channels "
            "when skip_zero_rgb is true")
    stack_f64 = stack.astype(np.float64)

    # Compute masked totals. RGB 全零像素与 C++ 路径一致，作为无效样本排除。
    zero_frame_mask = None
    if skip_zero_rgb and channels >= 3:
        spatial = plane_size // channels
        stack_3d = stack.reshape(n_frames, spatial, channels)
        pixel_zero = np.all(stack_3d[..., :3] == 0, axis=-1)
        zero_frame_mask = np.broadcast_to(
            pixel_zero[..., np.newaxis], (n_frames, spatial, channels)
        ).reshape(n_frames, plane_size)

    if mask is not None:
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        if mask.ndim != 2 or mask.shape[0] != n_frames or mask.shape[1] != plane_size:
            raise ValueError(
                "sigma_clip_fused_chunk: mask must have shape (n_frames, plane_size)")
        active = mask.astype(np.bool_)
    else:
        active = None

    if zero_frame_mask is not None:
        active = ~zero_frame_mask if active is None else active & ~zero_frame_mask

    if active is not None:
        active_f64 = active.astype(np.float64)
        total_sum = (stack_f64 * active_f64).sum(axis=0)
        total_sq = (stack_f64 ** 2 * active_f64).sum(axis=0)
        total_n = active_f64.sum(axis=0)
    else:
        total_sum = stack_f64.sum(axis=0)
        total_sq = (stack_f64 ** 2).sum(axis=0)
        total_n = np.full(plane_size, float(n_frames))

    return sigma_clip_iterative_chunk_numpy(
        stack, total_sum, total_sq, total_n, rej_high, rej_low, max_iter, mask,
        skip_zero_rgb, channels, _stack_f64=stack_f64)


def _validate_fused_inputs(
    stack: np.ndarray,
    mask: np.ndarray | None = None,
    skip_zero_rgb: bool = False,
    channels: int = 1,
) -> tuple[np.ndarray, np.ndarray | None]:
    if stack.ndim != 2:
        raise ValueError(
            "sigma_clip_fused_chunk: stack must be 2D (n_frames, plane_size)")
    if stack.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            "sigma_clip_fused_chunk: unsupported stack dtype; expected uint8/uint16")
    if not stack.flags.c_contiguous:
        stack = np.ascontiguousarray(stack)
    if skip_zero_rgb and channels >= 3 and stack.shape[1] % channels != 0:
        raise ValueError(
            "sigma_clip_fused_chunk: plane_size must be divisible by channels "
            "when skip_zero_rgb is true")
    if mask is not None:
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        if mask.ndim != 2 or mask.shape[0] != stack.shape[0] or mask.shape[1] != stack.shape[1]:
            raise ValueError(
                "sigma_clip_fused_chunk: mask must have shape (n_frames, plane_size)")
    return stack, mask


def sigma_clip_fused_chunk_compiled(
    stack: np.ndarray,
    rej_high: float = 3.0,
    rej_low: float = 3.0,
    max_iter: int = 5,
    mask: np.ndarray | None = None,
    skip_zero_rgb: bool = False,
    channels: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compiled CPU backend: delegates to the OpenMP fused kernel."""
    module, _ = _load_compiled_module_result()
    if module is None or not hasattr(module, "sigma_clip_fused_chunk"):
        raise RuntimeError("compiled custom op backend is unavailable")
    stack, mask = _validate_fused_inputs(stack, mask, skip_zero_rgb, channels)
    _apply_compiled_threads("sigma_clip_fused_chunk", stack)
    return module.sigma_clip_fused_chunk(stack, rej_high, rej_low, max_iter, mask,
                                         skip_zero_rgb, channels)


def sigma_clip_cuda_mean_kernel(module: object) -> Callable[..., np.ndarray] | None:
    kernel = getattr(module, "sigma_clip_fused_chunk_mean_cuda", None)
    return kernel if callable(kernel) else None


def sigma_clip_fused_chunk_compiled_cuda(
    stack: np.ndarray,
    rej_high: float = 3.0,
    rej_low: float = 3.0,
    max_iter: int = 5,
    mask: np.ndarray | None = None,
    skip_zero_rgb: bool = False,
    channels: int = 1,
    *,
    mean_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray:
    """Compiled CUDA host-in/out backend."""
    module, _ = _load_compiled_module_result()
    if module is None or not hasattr(module, "sigma_clip_fused_chunk_cuda"):
        raise RuntimeError("compiled CUDA custom op backend is unavailable")
    stack_arr, mask_arr = _validate_fused_inputs(
        stack, mask, skip_zero_rgb, channels)
    mean_kernel = sigma_clip_cuda_mean_kernel(module) if mean_only else None
    model = cuda_chunk_memory_model(
        "sigma_clip_fused_chunk",
        n_frames=stack_arr.shape[0],
        row_bytes=stack_arr.shape[1] * stack_arr.dtype.itemsize,
        dtype_bytes=stack_arr.dtype.itemsize,
        include_mask=mask_arr is not None,
        mean_only=mean_kernel is not None,
    )
    # The flattened plane is one modeled row, so estimate(1) covers this chunk.
    output = _run_admitted_cuda(
        model.estimate(1),
        mean_kernel or module.sigma_clip_fused_chunk_cuda,
        stack_arr,
        rej_high,
        rej_low,
        max_iter,
        mask_arr,
        skip_zero_rgb,
        channels,
    )
    return output if mean_kernel is not None else _fused_output(output, mean_only)


def _select_sigma_clip_fused_chunk_backend(
    preference: str,
) -> BackendSelection:
    selection = _resolve_backend(
        "sigma_clip_fused_chunk",
        preference,
        load_module=_load_compiled_module_result,
    )
    if selection.reason:
        _debug_log(f"compiled backend unavailable, reason: {selection.reason}")
    return selection


def _sigma_clip_fused_chunk_backend(
    selection: BackendSelection,
    *, mean_only: bool,
) -> tuple[str, Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray]]:
    if not selection.native or selection.candidate is None:
        return "numpy", sigma_clip_fused_chunk_numpy
    if selection.candidate.kernel_name == "sigma_clip_fused_chunk_cuda":
        return "cuda", partial(sigma_clip_fused_chunk_compiled_cuda, mean_only=mean_only)
    if selection.candidate.kernel_name == "sigma_clip_fused_chunk":
        return "cpu", sigma_clip_fused_chunk_compiled
    raise RuntimeError(
        f"unknown sigma_clip_fused_chunk backend candidate: {selection.candidate}"
    )


def sigma_clip_fused_chunk(
    stack: np.ndarray,
    rej_high: float = 3.0,
    rej_low: float = 3.0,
    max_iter: int = 5,
    mask: np.ndarray | None = None,
    skip_zero_rgb: bool = False,
    channels: int = 1,
    *,
    mean_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray:
    """Fused mean + iterative sigma clip on a 2D chunk stack.

    Args:
        stack: (n_frames, plane_size) uint8/uint16, C-contiguous
        rej_high: rejection threshold (sigma units, upper)
        rej_low: rejection threshold (sigma units, lower)
        max_iter: maximum iterations
        mask: optional (n_frames, plane_size) uint8, 1=valid 0=excluded
        skip_zero_rgb: skip pixels where R=G=B=0
        channels: number of channels (needed since data is flattened)

    Returns:
        Rounded float64 mean if mean_only, otherwise (accepted_sum, accepted_sq, accepted_n).
    """
    result, _ = _run_fused_chunk(stack, rej_high, rej_low, max_iter, mask,
                                 skip_zero_rgb, channels, mean_only)
    return result


def _run_fused_chunk(
    stack: np.ndarray, rej_high: float, rej_low: float,
    max_iter: int, mask: np.ndarray | None, skip_zero_rgb: bool, channels: int, mean_only: bool,
    *, selection: BackendSelection | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray, str]:
    if selection is None:
        selection = _select_sigma_clip_fused_chunk_backend(_fallback_preference())

    def bind(selected: BackendSelection):
        # A retry binds a different kernel. Return the label with the successful result.
        name, kernel = _sigma_clip_fused_chunk_backend(selected, mean_only=mean_only)

        def run():
            return kernel(stack, rej_high, rej_low, max_iter, mask, skip_zero_rgb, channels), name

        return name, run

    output, backend = run_with_accelerator_fallback(
        "sigma_clip_fused_chunk",
        selection,
        bind,
        lambda run: run(),
        load_module=_load_compiled_module_result,
        log=_debug_log,
    )
    return _fused_output(output, mean_only), backend


def select_masked_mean_window() -> Callable[[np.ndarray, np.ndarray], np.ndarray] | None:
    """Resolve before allocating a projected RGB stack so fallback can stream."""
    if _fallback_preference() == "numpy":
        return None
    selected = _resolve_backend("sigma_clip_window", "cpu", load_module=_load_compiled_module_result)
    kernel = getattr(selected.module, "sigma_clip_rgb_window", None)
    if not selected.native or not callable(kernel):
        return None

    def reduce(stack: np.ndarray, masks: np.ndarray) -> np.ndarray:
        _apply_compiled_threads("sigma_clip_window", stack[0])
        # Zero iterations select the integer mean with no clipping.
        return kernel(tuple(stack), masks, 3., 3., 0)

    return reduce


def sigma_clip_window(
    frames: Sequence[np.ndarray] | np.ndarray,
    masks: np.ndarray | None = None,
    rej_high: float = 3.0,
    rej_low: float = 3.0,
    max_iter: int = 5,
) -> np.ndarray:
    """Return the rounded window mean with shared or per-frame spatial masks.

    A black pixel is valid unless masked. CPU and CUDA read independent RGB
    frames with spatial masks. Other layouts use the stacked chunk backend.
    """
    result, backend = _run_window(frames, masks, rej_high, rej_low, max_iter)
    if debug_enabled():
        _debug_log(f"sigma_clip_window: backend={backend}")
    return result


def _run_window(
    frames: Sequence[np.ndarray] | np.ndarray, masks: np.ndarray | None,
    rej_high: float, rej_low: float, max_iter: int,
) -> tuple[np.ndarray, str]:
    n = len(frames)
    if not n or frames[0].ndim not in (2, 3) or not frames[0].size:
        raise ValueError("sigma_clip_window: expected nonempty 2D or 3D frames")
    shape, dtype = frames[0].shape, frames[0].dtype
    if dtype not in _SUPPORTED_DTYPES or any(f.shape != shape or f.dtype != dtype for f in frames):
        raise ValueError("sigma_clip_window: expected matching uint8 or uint16 frames")
    if masks is not None:
        if masks.shape not in (shape[:2], (n, *shape[:2])):
            raise ValueError("sigma_clip_window: expected (H,W) or (N,H,W) masks")
        if masks.dtype not in (np.bool_, np.uint8):
            masks = masks != 0
        masks = np.ascontiguousarray(masks).view(np.uint8)

    # With sample standard deviation, |x - mean| / s <= (k - 1) / sqrt(k).
    # Masks can only reduce k. For k <= 10 the bound is strictly below 3,
    # so the initial statistics already give the final rounded mean.
    no_rejection = n <= 10 and rej_high >= 3.0 and rej_low >= 3.0
    if no_rejection:
        max_iter = 0

    channels = shape[2] if len(shape) == 3 else 1
    direct_rgb = channels == 3 and all(f.flags.c_contiguous and f.flags.aligned for f in frames)
    preference = _fallback_preference()
    if direct_rgb and preference != "numpy":
        selected = _resolve_backend(
            "sigma_clip_window", "cpu" if no_rejection else preference,
            load_module=_load_compiled_module_result,
        )
        if selected.native:
            result = _run_rgb_window(selected, tuple(frames), masks, rej_high, rej_low, max_iter)
            if result is not None:
                return result
            # Do not retry an exhausted accelerator through the chunk interface.
            preference = "cpu"

    selection = _select_sigma_clip_fused_chunk_backend(preference)
    stack = np.asarray(frames).reshape(n, -1)
    # A shared mask only affects the final image. No per-frame expansion is needed.
    flat_masks = None
    if masks is not None and masks.ndim == 3:
        flat_masks = masks.reshape(n, -1)
        if channels > 1:
            flat_masks = np.repeat(flat_masks, channels, axis=1)
    mean, backend = _run_fused_chunk(stack, rej_high, rej_low, max_iter, flat_masks,
                                     False, channels, True, selection=selection)
    result = mean.reshape(shape).astype(dtype)
    if masks is not None and masks.ndim == 2:
        result[masks == 0] = 0
    return result, backend


def _run_rgb_window(
    selection: BackendSelection, frames: tuple[np.ndarray, ...], masks: np.ndarray | None,
    rej_high: float, rej_low: float, max_iter: int,
) -> tuple[np.ndarray, str] | None:
    """Retry a typed accelerator failure directly on the original, unstacked frames."""
    args = (frames, masks, rej_high, rej_low, max_iter)

    def bind(choice: BackendSelection):
        if choice.candidate is None:
            return "numpy", lambda: None
        kernel = getattr(choice.module, choice.candidate.kernel_name, None)
        if not callable(kernel):
            return "unavailable", lambda: None
        if choice.backend == "cuda_host_io":
            estimate = estimate_sigma_clip_window(
                n_frames=len(frames), plane_size=frames[0].size, dtype_bytes=frames[0].itemsize,
                mask_bytes=0 if masks is None else masks.nbytes,
            )
            return "cuda", lambda: (_run_admitted_cuda(estimate, kernel, *args), "cuda_rgb_window")
        _apply_compiled_threads("sigma_clip_window", frames[0])
        return "cpu", lambda: (kernel(*args), "cpu_rgb_window")

    return run_with_accelerator_fallback(
        "sigma_clip_window", selection, bind, lambda run: run(),
        load_module=_load_compiled_module_result, log=_debug_log,
    )
