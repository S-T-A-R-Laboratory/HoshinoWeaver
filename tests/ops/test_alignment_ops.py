import asyncio
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import hoshicore.ops.bundle_ops as bundle_ops
from hoshicore.component.norma.bundle import (BAAlignmentPlan, FrameAlignment,
                                               FrameAlignmentStatus)
from hoshicore.component.norma.bundle_window import (
    BundleWindowSource, BundleWindowSpec, build_bundle_window_schedule,
)
from hoshicore.component.norma.types import CameraModel, Distortion, Intrinsics
from hoshicore.component.queue import StreamExhausted
from hoshicore.ops.bundle_ops import (BundleAdjustmentOp,
                                      BundleReferenceRemapOp,
                                      BundleRemapReport,
                                      BundleWindowMaxStackOp,
                                      BundleWindowMeanStackOp,
                                      BundleWindowMedianStackOp,
                                      BundleWindowSigmaClipStackOp,
                                      BundleWindowReport, WindowFrame,
                                      WindowFrameFilterGateOp,
                                      WindowFrameMaskedBlendOp,
                                      WindowFrameStatus)


class _Camera:
    def __init__(self, calls):
        self.intrinsics = SimpleNamespace(
            image_height_px=8, image_width_px=12)
        self.calls = calls

    def project_image_from_camera(
        self,
        camera,
        image,
        output_size,
        *,
        rotation_dst_to_src,
        map_scale,
    ):
        self.calls.append((image, output_size, rotation_dst_to_src, map_scale))
        assert camera is self
        return image + 10


@pytest.mark.parametrize("recovery_enabled", [False, True])
def test_pair_alignment_passes_recovery_switch_to_reference_and_source(
        monkeypatch, recovery_enabled):
    import hoshicore.ops.alignment_ops as module
    from hoshicore.component.norma.detection import DetectedStars

    op = module.StarAlignmentOp("pair")
    op.length = 1
    op.tracker = Mock()
    op.inputs["exifs"] = SimpleNamespace(active=False)
    reference = np.zeros((8, 12), np.uint16)
    source = np.ones_like(reference)
    camera = CameraModel(Intrinsics(20, 36, 24, 12, 8), Distortion())
    candidate = SimpleNamespace(camera=camera, init_source="manual")
    stars = DetectedStars(np.array([[3., 4.]]), np.ones(1))
    observed = {}

    async def ready(value):
        return value

    async def run_cpu(function, *args, **kwargs):
        return function(*args, **kwargs)

    async def broadcast(outputs):
        observed["outputs"] = outputs

    def cache(image, **kwargs):
        assert image is reference
        observed["reference_switch"] = kwargs["star_detection_recovery"]
        return SimpleNamespace(pywt_stars=stars)

    def align(frame, ref_geo, *args, **kwargs):
        assert frame is source and ref_geo.stars is stars
        observed["source_switch"] = kwargs["star_detection_recovery"]
        return frame.copy()

    monkeypatch.setattr(op, "_async_convert_inputs", lambda: {"data": ready(source)})
    monkeypatch.setattr(op, "_run_cpu", run_cpu)
    monkeypatch.setattr(op, "_broadcast_outputs", broadcast)
    monkeypatch.setattr(module, "build_camera_candidate", lambda *args: candidate)
    monkeypatch.setattr(module.StarDetectionCache, "from_image", staticmethod(cache))
    monkeypatch.setattr(module, "align_frame_camera_model", align)
    asyncio.run(op._async_filter({
        "reference": reference,
        "method": "distortion",
        "star_detection_recovery": recovery_enabled,
    }))
    assert observed["reference_switch"] is recovery_enabled
    assert observed["source_switch"] is recovery_enabled
    np.testing.assert_array_equal(observed["outputs"]["result"], source)

class _WindowCamera:
    def __init__(self):
        self.intrinsics = SimpleNamespace(
            image_height_px=8, image_width_px=12)
        self.calls = []

    def project_image_from_camera(
        self,
        camera,
        image,
        output_size,
        *,
        rotation_dst_to_src,
        map_scale,
    ):
        assert camera is self
        self.calls.append((rotation_dst_to_src, map_scale, image.shape))
        return image.copy()


class _PartialCoverageCamera(_WindowCamera):
    def project_image_from_camera(self, *args, **kwargs):
        result = super().project_image_from_camera(*args, **kwargs)
        result[:, 0] //= 2
        return result


def _plan(camera, frames, reference=0):
    return BAAlignmentPlan(
        reference_frame_index=reference,
        shared_camera=camera,
        frames=tuple(frames),
        accepted_edge_count=1,
        rejected_edge_count=0,
        active_camera_parameter_count=0,
        observability_condition=None,
    )


def _frame(index, status=FrameAlignmentStatus.SOLVED, rotation=None,
           reason=None):
    if rotation is None and status == FrameAlignmentStatus.SOLVED:
        rotation = np.eye(3)
    return FrameAlignment(
        index=index,
        status=status,
        rotation_ref_to_src=rotation,
        pose_source="bundle" if status == FrameAlignmentStatus.SOLVED else "none",
        reason=reason,
    )


@pytest.mark.parametrize(
    (
        "configured_reference",
        "expected_reference",
        "camera_setup_mode",
        "expected_camera_tags",
        "expected_focal",
    ),
    [
        (1, 1, None, {"frame": 1}, 14.0),
        # ``auto`` keeps EXIF as the primary source and passes the configured
        # focal as its fallback for sequences whose EXIF has no usable value.
        (None, 2, "auto", {"frame": 2}, 14.0),
        (None, 2, "manual", None, 14.0),
    ],
)
def test_bundle_adjustment_uses_reference_camera_for_every_frame(
        monkeypatch,
        configured_reference,
        expected_reference,
        camera_setup_mode,
        expected_camera_tags,
        expected_focal,
):
    op = BundleAdjustmentOp("bundle")
    op.length = 4
    op.display_name = "Bundle adjustment"
    op.tracker = Mock()
    op.inputs["exifs"] = SimpleNamespace(active=True)
    images = [np.zeros((8, 12), dtype=np.uint16) for _ in range(4)]
    exifs = [SimpleNamespace(exif={"frame": index}) for index in range(4)]
    position = 0

    async def ready(value):
        return value

    def inputs():
        nonlocal position
        current = position
        position += 1
        return {"data": ready(images[current]), "exifs": ready(exifs[current])}

    async def run_cpu(function, *args, **kwargs):
        return function(*args, **kwargs)

    shared_candidate = SimpleNamespace(
        camera=CameraModel(Intrinsics(expected_focal, 36, 24, 12, 8), Distortion()),
        init_source="manual",
    )
    expected_plan = _plan(
        shared_candidate.camera, [_frame(i) for i in range(4)],
        reference=expected_reference)
    candidate_calls = []
    detection_masks = []

    def build_candidate(tags, shape, method, distortion, focal, policy):
        candidate_calls.append((tags, shape, method, distortion, focal, policy))
        return shared_candidate

    captured = {}

    def build_plan(frames, **kwargs):
        captured["frames"] = frames
        captured["kwargs"] = kwargs
        for _ in range(5):
            kwargs["edge_completed"]()
        return expected_plan

    async def broadcast(result):
        captured["output"] = result

    monkeypatch.setattr(op, "_async_convert_inputs", inputs)
    monkeypatch.setattr(op, "_run_cpu", run_cpu)
    monkeypatch.setattr(op, "_broadcast_outputs", broadcast)
    monkeypatch.setattr(
        bundle_ops.StarDetectionCache, "from_image",
        staticmethod(lambda image, mask, **kwargs: (
            detection_masks.append(mask)
            or SimpleNamespace(pywt_stars=object()))))
    monkeypatch.setattr(bundle_ops, "build_camera_candidate", build_candidate)
    monkeypatch.setattr(bundle_ops, "build_bundle_plan", build_plan)

    configs = {
        "method": "distortion",
        "star_detection_recovery": False,
        "camera_setup_mode": camera_setup_mode,
        "focal_length_mm": 14.0,
        "crop_factor": 1.0,
        "fallback_focal_equiv_mm": 20.0,
        "pair_offsets": [1, 2],
        "random_seed": 7,
        "mask": np.ones((4, 6, 3), dtype=np.float32),
    }
    if configured_reference is not None:
        configs["reference_frame_index"] = configured_reference
    asyncio.run(op._async_execute(configs))

    assert len(candidate_calls) == 1
    assert candidate_calls[0][0] == expected_camera_tags
    assert candidate_calls[0][4] == expected_focal
    assert all(frame.candidate is shared_candidate for frame in captured["frames"])
    assert len(detection_masks) == 4
    assert all(mask.shape == (8, 12) and mask.dtype == np.bool_
               and np.all(mask) for mask in detection_masks)
    edge_completed = captured["kwargs"].pop("edge_completed")
    assert callable(edge_completed)
    assert captured["kwargs"] == {
        "reference_frame_index": expected_reference,
        "pair_offsets": (1, 2),
        "max_pairs_per_edge": 128,
        "random_seed": 7,
        "camera_solve_frames": None,
        "edge_topology": "dense",
        "max_pair_offset": None,
        "max_nfev": 2000,
    }
    assert set(captured["output"]) == {"alignment_plan"}
    assert captured["output"]["alignment_plan"] is expected_plan
    op.tracker.create_bar.assert_called_once_with(
        "bundle", 10, desc="Bundle adjustment")
    op.tracker.reset_bar.assert_not_called()
    assert op.tracker.update.call_count == 10
    op.tracker.close_bar.assert_called_once_with("bundle")


@pytest.mark.parametrize(("votes", "length"), [
    (votes, count if count < 3 else 4)
    for count in (1, 2, 3) for votes in product((False, True), repeat=count)
] + [pytest.param((False, True, True), None, id="unknown-length-relaxed-majority")])
def test_auto_recovery_locks_one_profile_for_all_frames(monkeypatch, votes, length):
    from hoshicore.component.norma.detection import DetectedStars
    from hoshicore.component.norma.wavelet_recovery import WaveletRecoveryProbe, WaveletRecoveryStats
    op = BundleAdjustmentOp("bundle")
    op.length = length
    frame_count = len(votes) if length is None else length
    op.display_name = "Bundle"
    op.tracker = Mock()
    op.inputs["exifs"] = SimpleNamespace(active=False)
    position = 0
    observed = {}
    relaxed_probes = []
    def stars(x):return DetectedStars(np.array([[x, 2.]]), np.ones(1))
    async def read_image():
        nonlocal position
        if position == frame_count:
            raise StreamExhausted
        image = np.full((8, 12), position, np.uint8)
        position += 1
        return image
    async def run_cpu(function, *args, **kwargs):return function(*args, **kwargs)
    async def broadcast(outputs):observed.update(outputs)
    def cache(image, mask, **kwargs):
        assert kwargs["star_detection_recovery"] is False
        index = int(image[0, 0])

        def probe(*, only_if_needed):
            needs_recovery = votes[index]
            stats = (WaveletRecoveryStats(128, 64, 64) if needs_recovery
                     else WaveletRecoveryStats(128, 120, 8))
            strict = stars(100 + index)
            relaxed = stars(200 + index) if needs_recovery or not only_if_needed else strict
            relaxed_probes.append(relaxed is not strict)
            return WaveletRecoveryProbe(strict, relaxed, stats)

        return SimpleNamespace(
            pywt_stars=stars(100+index),
            recovered_pywt_stars=stars(200+index),
            probe_wavelet_recovery=probe)
    def build(frames, **kwargs):
        observed["positions"] = [f.stars.positions[0, 0] for f in frames]
        camera = CameraModel(Intrinsics(20, 36, 24, 12, 8), Distortion())
        return _plan(camera, [_frame(i) for i in range(frame_count)])
    monkeypatch.setattr(op, "_async_convert_inputs", lambda: {"data": read_image()})
    monkeypatch.setattr(op, "_run_cpu", run_cpu)
    monkeypatch.setattr(op, "_broadcast_outputs", broadcast)
    monkeypatch.setattr(bundle_ops.StarDetectionCache, "from_image", staticmethod(cache))
    monkeypatch.setattr(bundle_ops, "build_camera_candidate", lambda *args: object())
    monkeypatch.setattr(bundle_ops, "build_bundle_plan", build)
    asyncio.run(op._async_execute({"star_detection_recovery": True}))
    profile = "relaxed" if 2 * sum(votes) > len(votes) else "strict"
    offset = 200 if profile == "relaxed" else 100
    assert observed["positions"] == [offset + index for index in range(frame_count)]
    assert observed["alignment_plan"].star_detection_profile == profile
    expected = tuple(.5 if vote else .0625 for vote in votes)
    assert observed["alignment_plan"].star_recovery_probe_fractions == expected
    if votes == (False, False, False):
        assert relaxed_probes == [True, False, False]
    if votes == (False, True):
        assert relaxed_probes == [False, True]


def test_bundle_reference_remap_streams_in_order_and_skips_excluded(monkeypatch):
    op = BundleReferenceRemapOp("remap")
    op.length = 4
    op.display_name = "Bundle remap"
    op.tracker = Mock()
    op.inputs["exifs"] = SimpleNamespace(active=True)
    images = [np.full((8, 12), index, dtype=np.uint16)
              for index in range(4)]
    exifs = [object() for _ in images]
    position = 0

    async def ready(value):
        return value

    def inputs():
        nonlocal position
        current = position
        position += 1
        return {
            "data": ready(images[current]),
            "exifs": ready(exifs[current]),
        }

    async def run_cpu(function, *args, **kwargs):
        return function(*args, **kwargs)

    broadcasts = []

    async def broadcast(result):
        broadcasts.append(result)

    remap_calls = []
    camera = _Camera(remap_calls)
    plan = _plan(camera, (
        _frame(0),
        _frame(1, FrameAlignmentStatus.EXCLUDED, reason="disconnected"),
        _frame(2),
        _frame(3),
    ), reference=2)
    monkeypatch.setattr(op, "_async_convert_inputs", inputs)
    monkeypatch.setattr(op, "_run_cpu", run_cpu)
    monkeypatch.setattr(op, "_broadcast_outputs", broadcast)

    asyncio.run(op._async_filter({
        "alignment_plan": plan,
        "remap_map_scale": 0.25,
    }))

    frame_outputs = broadcasts[:-1]
    assert [int(result["result"][0, 0]) for result in frame_outputs] == [10, 2, 13]
    assert [result["aligned_exifs"] for result in frame_outputs] == [
        exifs[0], exifs[2], exifs[3]]
    assert len(remap_calls) == 2
    assert [int(call[0][0, 0]) for call in remap_calls] == [0, 3]
    assert all(call[1] == (12, 8) and call[3] == 0.25
               for call in remap_calls)

    report = broadcasts[-1]["remap_report"]
    assert isinstance(report, BundleRemapReport)
    assert [item.index for item in report.frames] == [0, 1, 2, 3]
    assert [item.emitted for item in report.frames] == [True, False, True, True]
    assert report.frames[1].reason == "disconnected"
    op.tracker.create_bar.assert_called_once_with(
        "remap", 4, desc="Bundle remap")
    assert op.tracker.update.call_count == 4
    op.tracker.close_bar.assert_called_once_with("remap")


def test_bundle_reference_remap_rejects_solved_frame_without_pose(monkeypatch):
    op = BundleReferenceRemapOp("remap")
    op.length = 1
    op.inputs["exifs"] = SimpleNamespace(active=False)
    image = np.zeros((8, 12), dtype=np.uint16)

    async def ready(value):
        return value

    monkeypatch.setattr(
        op, "_async_convert_inputs", lambda: {"data": ready(image)})
    camera = _Camera([])
    missing_pose = FrameAlignment(
        index=0,
        status=FrameAlignmentStatus.SOLVED,
        rotation_ref_to_src=None,
        pose_source="bundle",
    )

    with np.testing.assert_raises_regex(
            ValueError, "solved frame 0 has no reference-relative pose"):
        asyncio.run(op._async_filter({
            "alignment_plan": _plan(camera, (missing_pose,)),
        }))


def test_bundle_reference_remap_validates_second_load_geometry(monkeypatch):
    op = BundleReferenceRemapOp("remap")
    op.length = 1
    op.inputs["exifs"] = SimpleNamespace(active=False)

    async def ready(value):
        return value

    monkeypatch.setattr(
        op, "_async_convert_inputs",
        lambda: {"data": ready(np.zeros((7, 12), dtype=np.uint16))})
    camera = _Camera([])

    with np.testing.assert_raises_regex(
            ValueError, "geometry differs from AlignmentPlan"):
        asyncio.run(op._async_filter({
            "alignment_plan": _plan(camera, (_frame(0),)),
        }))


def test_bundle_reference_remap_resource_estimate_is_sequence_constant():
    assert BundleReferenceRemapOp.estimate_resources({}, 1024, 3) == (2048, 0)
    assert BundleReferenceRemapOp.estimate_resources({}, 1024, 300) == (2048, 0)


def test_bundle_window_mean_streams_shrinking_centered_windows(monkeypatch):
    op = BundleWindowMeanStackOp("window_mean")
    op.length = 3
    op.display_name = "Bundle window mean"
    op.tracker = Mock()
    op.inputs["exifs"] = SimpleNamespace(active=True)
    images = [np.full((8, 12), value, dtype=np.uint16)
              for value in (10, 20, 30)]
    exifs = [object() for _ in images]
    position = 0

    async def ready(value):
        return value

    def inputs():
        nonlocal position
        current = position
        position += 1
        return {
            "data": ready(images[current]),
            "exifs": ready(exifs[current]),
        }

    async def run_cpu(function, *args, **kwargs):
        return function(*args, **kwargs)

    broadcasts = []

    async def broadcast(result):
        broadcasts.append(result)

    camera = _WindowCamera()
    plan = _plan(camera, (_frame(0), _frame(1), _frame(2)))
    monkeypatch.setattr(op, "_async_convert_inputs", inputs)
    monkeypatch.setattr(op, "_run_cpu", run_cpu)
    monkeypatch.setattr(op, "_broadcast_outputs", broadcast)

    asyncio.run(op._async_execute({
        "alignment_plan": plan,
        "window_size": 3,
        "min_contributors": 2,
        "remap_map_scale": 0.25,
    }))

    outputs = broadcasts[:-1]
    frames = [item["result"] for item in outputs]
    assert [item.center_index for item in frames] == [0, 1, 2]
    assert [int(item.image[0, 0]) for item in frames] == [15, 20, 25]
    assert [item.exif for item in frames] == exifs
    assert all(item.status == WindowFrameStatus.READY for item in frames)
    assert len(camera.calls) == 4
    assert all(call[1] == 0.25 for call in camera.calls)
    assert all(call[2] == (8, 12, 2) for call in camera.calls)

    report = broadcasts[-1]["window_report"]
    assert isinstance(report, BundleWindowReport)
    assert [item.contributor_indices for item in report.frames] == [
        (0, 1), (0, 1, 2), (1, 2)]
    op.tracker.create_bar.assert_called_once_with(
        "window_mean", 3, desc="Bundle window mean")
    assert op.tracker.update.call_count == 3
    op.tracker.close_bar.assert_called_once_with("window_mean")


def test_bundle_window_keeps_excluded_center_as_invalid_position(monkeypatch):
    op = BundleWindowMeanStackOp("window_mean")
    op.length = 3
    op.tracker = Mock()
    op.inputs["exifs"] = SimpleNamespace(active=False)
    images = [np.full((8, 12), value, dtype=np.uint16)
              for value in (10, 20, 30)]
    position = 0

    async def ready(value):
        return value

    def inputs():
        nonlocal position
        image = images[position]
        position += 1
        return {"data": ready(image)}

    async def run_cpu(function, *args, **kwargs):
        return function(*args, **kwargs)

    broadcasts = []
    camera = _WindowCamera()
    plan = _plan(camera, (
        _frame(0),
        _frame(1, FrameAlignmentStatus.EXCLUDED, reason="disconnected"),
        _frame(2),
    ))
    monkeypatch.setattr(op, "_async_convert_inputs", inputs)
    monkeypatch.setattr(op, "_run_cpu", run_cpu)
    monkeypatch.setattr(
        op, "_broadcast_outputs", lambda result: _append_async(broadcasts, result))

    asyncio.run(op._async_execute({
        "alignment_plan": plan,
        "window_size": 3,
        "min_contributors": 1,
        "remap_map_scale": 0.5,
    }))

    frames = [item["result"] for item in broadcasts[:-1]]
    assert len(frames) == 3
    assert frames[1].center_index == 1
    assert frames[1].image is None
    assert frames[1].status == WindowFrameStatus.EXCLUDED
    assert frames[1].reason == "disconnected"


async def _append_async(items, value):
    items.append(value)


@pytest.mark.asyncio
@pytest.mark.parametrize(('dtype', 'minimum'), [(np.uint8, 1), (np.uint16, 4)])
async def test_ground_mean_reuses_overlapping_integer_windows(monkeypatch, dtype, minimum):
    from hoshicore.engine.build import validate_and_build_order
    from hoshicore.engine.wiring import run_dag

    dag = validate_and_build_order({
        'inputs': {'frames': {'type': 'sequence'}},
        'configs': {'mask': {'type': 'image'}, 'minimum': {'type': 'int'}},
        'nodes': {'ground': {'op': 'BundleWindowMeanStackOp',
                             'inputs': {'data': 'inputs.frames'},
                             'configs': {'mask': 'configs.mask',
                                         'min_contributors': 'configs.minimum'},
                             'outputs': {'result': {'type': 'sequence'}}}},
        'outputs': {'frames': 'ground.result'},
    })
    frames = [np.full((2, 3, 3), i, dtype) for i in range(7)]
    for frame in frames:
        frame[0, 0] = np.iinfo(dtype).max
    mask = np.array([[True, False, True], [False, True, False]])

    def unexpected_merge(*args, **kwargs):
        raise AssertionError("ground window rebuilt full mean and variance statistics")

    monkeypatch.setattr(bundle_ops.MeanMerger, 'merge', unexpected_merge)
    outputs = await run_dag(dag, {'frames': frames}, {'minimum': minimum, 'mask': mask},
                            progress=False)
    assert len(outputs['frames']) == len(frames)
    for i, window in enumerate(outputs['frames']):
        indices = tuple(range(max(0, i - 2), min(len(frames), i + 3)))
        if len(indices) < minimum:
            assert window.image is None
            assert window.status == WindowFrameStatus.INSUFFICIENT_CONTRIBUTORS
            continue
        assert window.contributor_indices == indices
        expected = np.rint(np.mean([frames[j] for j in indices], axis=0)).astype(dtype)
        expected[~mask] = 0
        assert window.image.dtype == dtype
        np.testing.assert_array_equal(window.image, expected)


def test_ground_mean_large_uint8_window_does_not_wrap():
    frame = np.full((1, 1, 3), 255, np.uint8)
    op = BundleWindowMeanStackOp("window_mean")
    reducer = op._make_window_reducer(None, frame, 1., {"window_size": 259})
    images = dict.fromkeys(range(259), frame)
    result = reducer(SimpleNamespace(center_index=129), images, participation_mask=None)
    np.testing.assert_array_equal(result, frame, strict=True)


def test_bundle_window_identity_path_does_not_remap(monkeypatch):
    op = BundleWindowMeanStackOp("window_mean")
    op.length = 3
    op.tracker = Mock()
    op.inputs["exifs"] = SimpleNamespace(active=False)
    images = [np.full((8, 12), value, dtype=np.uint16)
              for value in (10, 20, 30)]
    position = 0

    async def ready(value):
        return value

    def inputs():
        nonlocal position
        image = images[position]
        position += 1
        return {"data": ready(image)}

    async def run_cpu(function, *args, **kwargs):
        return function(*args, **kwargs)

    broadcasts = []
    monkeypatch.setattr(op, "_async_convert_inputs", inputs)
    monkeypatch.setattr(op, "_run_cpu", run_cpu)
    monkeypatch.setattr(
        op, "_broadcast_outputs", lambda result: _append_async(broadcasts, result))

    asyncio.run(op._async_execute({
        "alignment_plan": None,
        "window_size": 3,
        "min_contributors": 1,
        "remap_map_scale": 0.5,
    }))

    frames = [item["result"] for item in broadcasts[:-1]]
    assert [int(frame.image[0, 0]) for frame in frames] == [15, 20, 25]
    assert all(frame.status == WindowFrameStatus.READY for frame in frames)


def test_bundle_window_identity_streams_unknown_length_and_flushes_edges(
        monkeypatch):
    op = BundleWindowMeanStackOp("window_mean")
    op.length = None
    op.tracker = Mock()
    op.inputs["exifs"] = SimpleNamespace(active=False)
    images = [np.full((8, 12), value, dtype=np.uint16)
              for value in (10, 20, 30, 40)]
    position = 0

    async def ready(value):
        return value

    async def exhausted():
        raise StreamExhausted

    def inputs():
        nonlocal position
        if position == len(images):
            return {"data": exhausted()}
        image = images[position]
        position += 1
        return {"data": ready(image)}

    async def run_cpu(function, *args, **kwargs):
        return function(*args, **kwargs)

    broadcasts = []
    monkeypatch.setattr(op, "_async_convert_inputs", inputs)
    monkeypatch.setattr(op, "_run_cpu", run_cpu)
    monkeypatch.setattr(
        op, "_broadcast_outputs", lambda result: _append_async(broadcasts, result))

    asyncio.run(op._async_execute({
        "alignment_plan": None,
        "window_size": 3,
        "min_contributors": 1,
        "remap_map_scale": 0.5,
    }))

    frames = [item["result"] for item in broadcasts[:-1]]
    assert [frame.center_index for frame in frames] == [0, 1, 2, 3]
    assert [int(frame.image[0, 0]) for frame in frames] == [15, 20, 30, 35]
    assert all(frame.status == WindowFrameStatus.READY for frame in frames)
    report = broadcasts[-1]["window_report"]
    assert len(report.frames) == 4
    op.tracker.create_bar.assert_not_called()
    assert op.tracker.update.call_count == 4
    op.tracker.close_bar.assert_not_called()


def test_window_frame_filter_gate_keeps_sidecars_aligned(monkeypatch):
    op = WindowFrameFilterGateOp("gate")
    op.length = 3
    op.tracker = Mock()
    frames = [
        WindowFrame(0, np.array([10]), "a", (0,), WindowFrameStatus.READY),
        WindowFrame(1, None, "b", (), WindowFrameStatus.EXCLUDED, "bad"),
        WindowFrame(2, np.array([30]), "c", (2,), WindowFrameStatus.READY),
    ]
    position = 0

    async def ready(value):
        return value

    def inputs():
        nonlocal position
        frame = frames[position]
        position += 1
        return {"data": ready(frame)}

    broadcasts = []
    monkeypatch.setattr(op, "_async_convert_inputs", inputs)
    monkeypatch.setattr(
        op, "_broadcast_outputs", lambda result: _append_async(broadcasts, result))

    asyncio.run(op._async_filter({}))

    assert [item["center_indices"] for item in broadcasts] == [0, 2]
    assert [item["aligned_exifs"] for item in broadcasts] == ["a", "c"]
    assert [int(item["result"][0]) for item in broadcasts] == [10, 30]


def test_window_mean_propagates_hard_mask_through_remap():
    camera = _WindowCamera()
    plan = _plan(camera, (_frame(0), _frame(1)))
    spec = build_bundle_window_schedule(
        plan, 3, min_contributors=2).windows[0]
    images = {
        0: np.full((8, 12), 10, dtype=np.uint16),
        1: np.full((8, 12), 20, dtype=np.uint16),
    }
    mask = np.zeros((8, 12), dtype=bool)
    mask[:, :6] = True

    result = bundle_ops._mean_bundle_window(
        camera, spec, images, (12, 8), 0.5, mask)

    np.testing.assert_array_equal(result[:, :6], 15)
    np.testing.assert_array_equal(result[:, 6:], 0)
    assert camera.calls[0][2] == (8, 12, 2)


@pytest.mark.parametrize("shape,dtype", [((2, 4), np.uint16), ((2, 4, 3), np.uint8),
                                         ((2, 4, 3), np.uint16)])
def test_window_frame_masked_blend_uses_center_index_and_hard_mask(
        monkeypatch, shape, dtype):
    op = WindowFrameMaskedBlendOp("blend")
    op.length = 1
    op.inputs["ground"] = SimpleNamespace(active=True)
    sky = WindowFrame(
        0, np.full(shape, 10, dtype), "sky", (0,),
        WindowFrameStatus.READY)
    ground = WindowFrame(
        0, np.full(shape, 20, dtype), None, (0,),
        WindowFrameStatus.READY)

    async def ready(value):
        return value

    monkeypatch.setattr(op, "_async_convert_inputs", lambda: {
        "sky": ready(sky), "ground": ready(ground)})
    broadcasts = []
    monkeypatch.setattr(
        op, "_broadcast_outputs", lambda result: _append_async(broadcasts, result))

    sky.image.flags.writeable = ground.image.flags.writeable = False
    copy_to = Mock(wraps=bundle_ops.cv2.copyTo)
    monkeypatch.setattr(bundle_ops.cv2, "copyTo", copy_to)
    asyncio.run(op._async_execute({"mask": np.array([[128, 127]], np.uint8)}))

    result = broadcasts[0]["result"]
    assert result.center_index == 0
    assert result.exif == "sky"
    expected = np.full(shape, 20, dtype)
    expected[:, :2] = 10
    np.testing.assert_array_equal(result.image, expected, strict=True)
    assert not np.shares_memory(result.image, sky.image)
    assert not np.shares_memory(result.image, ground.image)
    if len(shape) == 3:
        copy_to.assert_called_once()
        assert np.shares_memory(result.image, copy_to.call_args.args[2])
    else:
        copy_to.assert_not_called()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_window_blend_preserves_rgb_samples_and_input_ownership(dtype):
    rng = np.random.default_rng(52)
    sky, ground = rng.integers(0, np.iinfo(dtype).max + 1, (2, 17, 31, 3), dtype=dtype)
    sky[0] = 0
    ground[0] = np.iinfo(dtype).max
    sky.flags.writeable = ground.flags.writeable = False
    for density in (0., .5, 1.):
        mask = rng.random(sky.shape[:2]) < density
        mask.flags.writeable = False
        expected = np.where(mask[..., None], sky, ground)
        actual = bundle_ops._blend_window_images(sky, ground, mask)
        np.testing.assert_array_equal(actual, expected, strict=True)
        assert not np.shares_memory(actual, sky) and not np.shares_memory(actual, ground)


def test_window_blend_falls_back_for_mixed_depth_and_other_layouts(monkeypatch):
    monkeypatch.setattr(bundle_ops.cv2, "copyTo", Mock(side_effect=AssertionError))
    sky = np.arange(60, dtype=np.uint16).reshape(4, 5, 3)
    ground = sky + 500
    mask = sky[..., 0] % 2 == 0
    unaligned = np.ndarray(sky.shape, sky.dtype, buffer=bytearray(sky.nbytes + 1), offset=1)
    unaligned[:] = sky
    for a, b in (
        (sky.astype(np.uint8), ground), (sky.astype(np.float32), ground.astype(np.float32)),
        (sky[:, ::-1], ground), (sky, ground[::-1]), (unaligned, ground), (sky, unaligned),
        (sky[..., :1].copy(), ground[..., :1].copy()),
    ):
        actual = bundle_ops._blend_window_images(a, b, mask)
        np.testing.assert_array_equal(actual, np.where(mask[..., None], a, b), strict=True)


def test_bundle_window_mean_resource_estimate_scales_with_window_only():
    small = BundleWindowMeanStackOp.estimate_resources(
        {"window_size": 3}, 1024, 10, dtype_bytes=2)
    long_sequence = BundleWindowMeanStackOp.estimate_resources(
        {"window_size": 3}, 1024, 1000, dtype_bytes=2)
    wider_window = BundleWindowMeanStackOp.estimate_resources(
        {"window_size": 5}, 1024, 10, dtype_bytes=2)
    assert small == long_sequence
    assert wider_window[0] > small[0]


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("n", [1, 3, 9, 11])
@pytest.mark.parametrize("masked", [False, True])
def test_sky_mean_bounded_stack_matches_streaming(monkeypatch, dtype, n, masked):
    from hoshicore._custom_op import _dispatch

    camera = _PartialCoverageCamera()
    spec = build_bundle_window_schedule(
        _plan(camera, tuple(_frame(i) for i in range(n))), n).windows[n // 2]
    rng = np.random.default_rng(819)
    images = {i: rng.integers(0, np.iinfo(dtype).max + 1, (8, 12, 3), dtype=dtype)
              for i in range(n)}
    images[n // 2][0] = 0
    mask = rng.random((8, 12)) > .3 if masked else None
    args = camera, spec, images, (12, 8), .5, mask
    collect = Mock(wraps=bundle_ops._collect_bundle_window_stack)
    monkeypatch.setattr(bundle_ops, "_collect_bundle_window_stack", collect)
    monkeypatch.setattr(_dispatch, "_backend_preference_override", "numpy")
    expected = bundle_ops._mean_bundle_window(*args)
    collect.assert_not_called()
    monkeypatch.setattr(_dispatch, "_backend_preference_override", "cpu")
    native = bundle_ops.select_masked_mean_window() is not None
    actual = bundle_ops._mean_bundle_window(*args)
    assert collect.call_count == int(native and n <= 9)
    np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(actual[0, 0], 0)
    if masked:
        np.testing.assert_array_equal(actual[~mask], 0)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("n,center,lens", [(1, 0, "plain"), (3, 0, "plain"), (5, 2, "distorted"),
                                          (9, 8, "fisheye"), (11, 5, "distorted")])
@pytest.mark.parametrize("masked", [False, True])
def test_sky_shared_rays_match_per_frame_rgba(monkeypatch, dtype, n, center, lens, masked):
    from hoshicore._custom_op import _dispatch
    from hoshicore.component.norma.types import FisheyeCameraModel, FisheyeDistortion

    module, _ = _dispatch.load_compiled_module()
    if not hasattr(module, "camera_model_remap_window_cpu"):
        pytest.skip("CPU window remap is not built")
    monkeypatch.setattr(_dispatch, "_backend_preference_override", "cpu")
    h, w = 17, 23
    intrinsics = Intrinsics(20., 36., 24., w, h)
    if lens == "fisheye":
        camera = FisheyeCameraModel(intrinsics, FisheyeDistortion(.02, -.002, .0001, 0.))
    else:
        camera = CameraModel(intrinsics, Distortion(k1=-.04 if lens == "distorted" else 0.))
    rng = np.random.default_rng(731)
    images = {i: rng.integers(0, np.iinfo(dtype).max + 1, (h, w, 3), dtype=dtype)
              for i in range(n)}
    for image in images.values():
        image.flags.writeable = False
    mask = (rng.random((h, w)) > .2)[:, ::-1] if masked else None
    sources = []
    for i in range(n):
        angle = (i - center) * .14
        c, s = np.cos(angle), np.sin(angle)
        sources.append(BundleWindowSource(i, np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])))
    args = camera, BundleWindowSpec(center, tuple(sources)), images, (w, h), .5, mask

    def reductions():
        return (bundle_ops._mean_bundle_window(*args), bundle_ops._median_bundle_window(*args),
                bundle_ops._sigma_clip_bundle_window(*args[:-1], 1.4, 1.4, 5, mask))

    with monkeypatch.context() as fallback:
        fallback.setattr(bundle_ops, "try_remap_rgb_window", lambda *args: None)
        expected, coverage = bundle_ops._collect_bundle_window_stack(*args)
        reference = reductions()
    per_frame = Mock(wraps=bundle_ops._iter_bundle_window_samples)
    monkeypatch.setattr(bundle_ops, "_iter_bundle_window_samples", per_frame)
    stack, valid = bundle_ops._collect_bundle_window_stack(*args)
    assert per_frame.called == (n in (1, 11))
    np.testing.assert_array_equal(valid, coverage, strict=True)
    np.testing.assert_array_equal(stack[valid != 0], expected[coverage != 0], strict=True)
    np.testing.assert_array_equal(stack[center], images[center], strict=True)
    if not per_frame.called:
        skipped = valid == 0
        skipped[center] = False
        np.testing.assert_array_equal(stack[skipped], 0)
    for actual, ref in zip(reductions(), reference, strict=True):
        np.testing.assert_array_equal(actual, ref, strict=True)


def test_sky_camera_subclass_keeps_custom_projection(monkeypatch):
    class MirroredCamera(CameraModel):
        def project_image_from_camera(self, camera, img, output_size, **kwargs):
            return img[:, ::-1].copy()

    camera = MirroredCamera(Intrinsics(20., 36., 24., 12, 8), Distortion())
    spec = build_bundle_window_schedule(_plan(camera, (_frame(0), _frame(1))), 3).windows[0]
    images = {i: np.arange(8 * 12 * 3, dtype=np.uint16).reshape(8, 12, 3) + i for i in range(2)}
    shared = Mock(return_value=None)
    monkeypatch.setattr(bundle_ops, "try_remap_rgb_window", shared)

    stack, valid = bundle_ops._collect_bundle_window_stack(camera, spec, images, (12, 8), .5)

    shared.assert_not_called()
    np.testing.assert_array_equal(stack[0], images[0])
    np.testing.assert_array_equal(stack[1], images[1][:, ::-1])
    np.testing.assert_array_equal(valid, 1)


def test_sky_mean_missing_native_streams_without_stacking(monkeypatch):
    from hoshicore._custom_op.ops import sigma_clip

    camera = _WindowCamera()
    spec = build_bundle_window_schedule(_plan(camera, (_frame(0), _frame(1))), 3).windows[0]
    images = {i: np.full((8, 12, 3), [i, i + 1, i + 2], np.uint16) for i in range(2)}
    monkeypatch.setattr(sigma_clip, "_fallback_preference", lambda: "auto")
    monkeypatch.setattr(sigma_clip, "_load_compiled_module_result", lambda: (object(), None))
    monkeypatch.setattr(bundle_ops, "_collect_bundle_window_stack", Mock(side_effect=AssertionError))
    result = bundle_ops._mean_bundle_window(camera, spec, images, (12, 8), .5)
    np.testing.assert_array_equal(result[0, 0], [0, 2, 2])


def test_bundle_window_mean_coverage_channel_uses_real_camera_remap():
    camera = CameraModel(
        Intrinsics(20.0, 36.0, 24.0, 12, 8), Distortion())
    plan = _plan(camera, (_frame(0), _frame(1)))
    spec = build_bundle_window_schedule(
        plan, 3, min_contributors=2).windows[0]
    images = {
        0: np.full((8, 12, 3), 10, dtype=np.uint16),
        1: np.full((8, 12, 3), 20, dtype=np.uint16),
    }

    result = bundle_ops._mean_bundle_window(
        camera, spec, images, (12, 8), 0.5)

    np.testing.assert_array_equal(
        result, np.full((8, 12, 3), 15, np.uint16))


def test_bundle_window_mean_discards_partial_border_samples():
    camera = _PartialCoverageCamera()
    plan = _plan(camera, (_frame(0), _frame(1)))
    spec = build_bundle_window_schedule(
        plan, 3, min_contributors=2).windows[0]
    images = {
        0: np.full((8, 12), 10, dtype=np.uint16),
        1: np.full((8, 12), 20, dtype=np.uint16),
    }

    result = bundle_ops._mean_bundle_window(
        camera, spec, images, (12, 8), 0.5)

    np.testing.assert_array_equal(result[:, 0], 10)
    np.testing.assert_array_equal(result[:, 1:], 15)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("masked", [False, True])
def test_window_rgb_coverage_preserves_channels_and_rejects_partial_pixels(dtype, masked):
    camera = _PartialCoverageCamera()
    spec = build_bundle_window_schedule(
        _plan(camera, tuple(_frame(i) for i in range(3))), 3).windows[1]
    images = {i: np.full((8, 12, 3), (i, i + 1, i + 2), dtype) for i in range(3)}
    mask = np.ones((8, 12), bool) if masked else None
    if masked:
        mask[::2, 1::2] = False
    stack, masks = bundle_ops._collect_bundle_window_stack(
        camera, spec, images, (12, 8), 0.5, mask)
    for i, image in images.items():
        expected = image.copy()
        valid = mask.copy() if masked else np.ones(image.shape[:2], bool)
        if i != 1:
            expected[:, 0] //= 2
            valid[:, 0] = False
        np.testing.assert_array_equal(stack[i], expected, strict=True)
        np.testing.assert_array_equal(masks[i], valid.astype(np.uint8), strict=True)


def test_bundle_window_mean_preserves_float_values():
    camera = _WindowCamera()
    plan = _plan(camera, (_frame(0), _frame(1)))
    spec = build_bundle_window_schedule(
        plan, 3, min_contributors=2).windows[0]
    images = {
        0: np.full((8, 12), 0.25, dtype=np.float32),
        1: np.full((8, 12), 0.75, dtype=np.float32),
    }

    result = bundle_ops._mean_bundle_window(
        camera, spec, images, (12, 8), 0.5)

    np.testing.assert_allclose(result, 0.5)


@pytest.mark.parametrize(("op_class", "expected"), [
    (BundleWindowMaxStackOp, 30),
    (BundleWindowMedianStackOp, 20),
    (BundleWindowSigmaClipStackOp, 20),
])
def test_bundle_window_additional_reducers(op_class, expected):
    camera = _WindowCamera()
    plan = _plan(camera, (_frame(0), _frame(1), _frame(2)))
    spec = build_bundle_window_schedule(
        plan, 3, min_contributors=2).windows[1]
    images = {
        index: np.full((8, 12), value, dtype=np.uint16)
        for index, value in enumerate((10, 20, 30))
    }
    configs = {"rej_high": 3.0, "rej_low": 3.0, "max_iter": 5}

    result = op_class._reduce_window(
        camera, spec, images, (12, 8), 0.5, configs)

    np.testing.assert_array_equal(result, expected)


def test_ground_median_passes_cached_frames_and_one_mask(monkeypatch):
    spec = bundle_ops.build_identity_window_spec(7, 3, 5)
    images = {i: np.full((2, 17, 3), i, np.uint16) for i in range(7)}
    mask = np.ones((2, 17), bool)
    mask[0, ::2] = False
    reduce_frames = Mock(wraps=bundle_ops.masked_median_frames)
    monkeypatch.setattr(bundle_ops, "masked_median_frames", reduce_frames)
    result = BundleWindowMedianStackOp._reduce_window(
        None, spec, images, (17, 2), 0.5, {}, mask)
    reduce_frames.assert_called_once()
    frames, valid = reduce_frames.call_args.args
    assert len(frames) == 5
    assert all(frame is images[i] for i, frame in enumerate(frames, 1))
    assert valid is mask
    np.testing.assert_array_equal(result[mask], 3)
    np.testing.assert_array_equal(result[~mask], 65535)


def test_bundle_window_sigma_clip_rejects_outlier():
    camera = _WindowCamera()
    frames = tuple(_frame(index) for index in range(5))
    spec = build_bundle_window_schedule(
        _plan(camera, frames), 5, min_contributors=2).windows[2]
    images = {
        index: np.full((8, 12), value, dtype=np.uint16)
        for index, value in enumerate((10, 10, 10, 10, 250))
    }

    result = BundleWindowSigmaClipStackOp._reduce_window(
        camera, spec, images, (12, 8), 0.5,
        {"rej_high": 1.0, "rej_low": 1.0, "max_iter": 5})

    np.testing.assert_array_equal(result, 10)


def test_sky_sigma_clip_projects_mask_before_rejecting_outliers():
    # A half-turn about (8, 4) maps (x, y) to (16-x, 8-y). Column 0 has
    # no coverage in frame 0 and the mask hole moves from (2, 3) to (14, 5).
    camera = CameraModel(Intrinsics(16., 16., 9., 16, 9, cx_px=8., cy_px=4.))
    frames = (_frame(0, rotation=np.diag([-1., -1., 1.])), _frame(1), _frame(2))
    spec = build_bundle_window_schedule(_plan(camera, frames, reference=1), 3).windows[1]
    mask = np.ones((9, 16), bool)
    mask[3, 2] = False
    rgb = np.arange(9 * 16 * 3, dtype=np.uint16).reshape(9, 16, 3)
    rotated = np.zeros_like(rgb)
    rotated[:, 1:] = rgb[::-1, :0:-1] + 10
    images = {0: rotated, 1: rgb + 20, 2: rgb + 200}

    result = BundleWindowSigmaClipStackOp._reduce_window(
        camera, spec, images, (16, 9), 1., {"rej_high": 1., "rej_low": 3.}, mask)

    # [10, 20, 200] clips to [10, 20]. With only [20, 200] both survive.
    expected = rgb + 15
    expected[:, 0] = rgb[:, 0] + 110
    expected[5, 14] = rgb[5, 14] + 110
    expected[~mask] = 0
    np.testing.assert_array_equal(result, expected, strict=True)


def test_ground_sigma_clip_shares_mask_and_keeps_black(monkeypatch):
    spec = bundle_ops.build_identity_window_spec(5, 2, 5)
    images = {i: np.full((2, 129, 3), x, np.uint16)
              for i, x in enumerate((0, 0, 90, 100, 110))}
    mask = np.ones((2, 129), bool)
    mask[:, ::2] = False
    reduce_frames = Mock(wraps=bundle_ops.sigma_clip_window)
    monkeypatch.setattr(bundle_ops, "sigma_clip_window", reduce_frames)
    result = BundleWindowSigmaClipStackOp._reduce_window(
        None, spec, images, (129, 2), 0.5, {}, mask)
    frames, valid = reduce_frames.call_args.args[:2]
    assert all(f is images[i] for i, f in enumerate(frames))
    assert valid is mask
    np.testing.assert_array_equal(result[mask], 60)
    np.testing.assert_array_equal(result[~mask], 0)


def test_bundle_window_reducer_resource_estimates_include_window_stack():
    mean = BundleWindowMeanStackOp.estimate_resources(
        {"window_size": 5}, 1024, 100, dtype_bytes=2)[0]
    maximum = BundleWindowMaxStackOp.estimate_resources(
        {"window_size": 5}, 1024, 100, dtype_bytes=2)[0]
    median = BundleWindowMedianStackOp.estimate_resources(
        {"window_size": 5}, 1024, 100, dtype_bytes=2)[0]
    sigma = BundleWindowSigmaClipStackOp.estimate_resources(
        {"window_size": 5}, 1024, 100, dtype_bytes=2)[0]
    assert maximum < median
    assert mean < sigma
    assert median < sigma


@pytest.mark.parametrize(("op_class", "interior"), [
    (BundleWindowMaxStackOp, 200),
    (BundleWindowMedianStackOp, 105),
])
def test_bundle_window_reducers_respect_partial_coverage_mask(
        op_class, interior):
    camera = _PartialCoverageCamera()
    plan = _plan(camera, (_frame(0), _frame(1)))
    spec = build_bundle_window_schedule(
        plan, 3, min_contributors=2).windows[0]
    images = {
        0: np.full((8, 12), 10, dtype=np.uint16),
        1: np.full((8, 12), 200, dtype=np.uint16),
    }

    result = op_class._reduce_window(
        camera, spec, images, (12, 8), 0.5, {})

    np.testing.assert_array_equal(result[:, 0], 10)
    np.testing.assert_array_equal(result[:, 1:], interior)
