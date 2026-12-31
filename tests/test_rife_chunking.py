"""Unit tests for chunked RIFE output writing and chunked interpolation.

The end-to-end tests run ``interpolate_frame_stream`` against a minimal fake
``comfy`` model stack (model_management, utils/ProgressBar and an IFNet
stand-in), so the chunking, OOM-fallback and progress logic is exercised
without ComfyUI, a GPU or a real checkpoint.
"""

from __future__ import annotations

import gc
import sys
import tempfile
import types
import unittest

import torch

from nodes.video.rife_engine import (
    _ChunkedOutputWriter,
    interpolate_frame_stream,
)
from nodes.video.rife_engine import interpolate_image_batch


class ChunkedOutputWriterTests(unittest.TestCase):
    """The writer must preserve output order with and without staging."""

    @staticmethod
    def _frames(values):
        return torch.tensor(values, dtype=torch.float32).reshape(-1, 1, 1, 1)

    def test_direct_writes_without_staging(self):
        result = torch.zeros(3, 1, 1, 1)
        writer = _ChunkedOutputWriter(result, None)
        writer.emit(self._frames([1.0]))
        writer.emit(self._frames([2.0, 3.0]))
        writer.flush()
        self.assertEqual(result.flatten().tolist(), [1.0, 2.0, 3.0])

    def test_staging_defers_and_groups_writes(self):
        result = torch.zeros(4, 1, 1, 1)
        stage = torch.zeros(2, 1, 1, 1)
        writer = _ChunkedOutputWriter(result, stage)

        writer.emit(self._frames([10.0]))
        self.assertEqual(result.flatten().tolist(), [0.0, 0.0, 0.0, 0.0])

        writer.emit(self._frames([20.0]))
        self.assertEqual(result.flatten().tolist(), [0.0, 0.0, 0.0, 0.0])

        # Exceeding the stage capacity flushes the staged frames first.
        writer.emit(self._frames([30.0]))
        self.assertEqual(result.flatten().tolist(), [10.0, 20.0, 0.0, 0.0])

        writer.emit(self._frames([40.0]))
        writer.flush()
        self.assertEqual(result.flatten().tolist(), [10.0, 20.0, 30.0, 40.0])


class ChunkSizeValidationTests(unittest.TestCase):
    """Invalid chunk sizes must be rejected before any ComfyUI import."""

    def _stream_kwargs(self, chunk_size):
        return dict(
            interp_model=None,
            frames=(),
            frame_count=4,
            height=1,
            width=1,
            multiplier=2,
            chunk_size=chunk_size,
            diskbacked_offload=False,
            offload_path=None,
            cleanup_after=True,
        )

    def test_rejects_invalid_chunk_sizes(self):
        for bad in (-1, 17, 2.5, "4"):
            with self.assertRaises(ValueError, msg=f"chunk_size={bad!r}"):
                interpolate_frame_stream(**self._stream_kwargs(bad))


class FakeOOM(Exception):
    """Matches the fake model_management.OOM_EXCEPTION."""


class _FakeProgressBar:
    def __init__(self, total):
        self.total = total
        self.updates = []
        _PROGRESS_BARS.append(self)

    def update(self, value):
        self.updates.append(value)


_PROGRESS_BARS: list = []


def _make_fake_comfy_modules():
    """Build minimal comfy.model_management / comfy.utils stand-ins."""
    model_management = types.ModuleType("comfy.model_management")
    model_management.OOM_EXCEPTION = FakeOOM
    model_management.intermediate_dtype = lambda: torch.float32
    model_management.intermediate_device = lambda: torch.device("cpu")
    model_management.load_models_gpu = lambda models, memory_required=0: None
    model_management.soft_empty_cache = lambda: None

    utils = types.ModuleType("comfy.utils")
    utils.ProgressBar = _FakeProgressBar

    comfy = types.ModuleType("comfy")
    comfy.model_management = model_management
    comfy.utils = utils
    return {
        "comfy": comfy,
        "comfy.model_management": model_management,
        "comfy.utils": utils,
    }


class _FakeIfnet:
    """IFNet stand-in: every output frame encodes its timestep value."""

    pad_align = 1

    def __init__(self, oom_above=None, multi_oom_after=None, with_multi=True):
        self.oom_above = oom_above
        self.multi_oom_after = multi_oom_after
        self.calls = []       # batch sizes passed to __call__
        self.multi_calls = []  # timestep lists passed to forward_multi_timestep
        if not with_multi:
            # Hide the multi-timestep fast path so the engine uses __call__.
            self.forward_multi_timestep = None

    def memory_used_forward(self, shape, dtype):
        return 0

    def extract_features(self, frame, cache=None, key=None):
        return frame

    def __call__(self, batch0, batch1, timestep=None, cache=None):
        count = timestep.shape[0]
        if self.oom_above is not None and count > self.oom_above:
            raise FakeOOM(f"fake OOM at batch size {count}")
        self.calls.append(count)
        values = timestep[:, 0, 0, 0].clone()
        return values.view(count, 1, 1, 1).repeat(1, 3, 1, 1)

    def forward_multi_timestep(self, frame0, frame1, timesteps, cache=None):
        if self.multi_oom_after is not None and len(self.multi_calls) >= self.multi_oom_after:
            raise FakeOOM("fake OOM in multi-timestep pass")
        self.multi_calls.append(list(timesteps))
        values = torch.tensor(timesteps, dtype=torch.float32)
        return values.view(-1, 1, 1, 1).repeat(1, 3, 1, 1)


class _FakeInterpModel:
    def __init__(self, inference_model):
        self.model = inference_model
        self.load_device = torch.device("cpu")

    def model_dtype(self):
        return torch.float32


class ChunkedInterpolationTests(unittest.TestCase):
    """End-to-end engine runs against the fake ComfyUI model stack."""

    def setUp(self):
        self._saved_modules = {
            name: sys.modules.get(name) for name in (
                "comfy", "comfy.model_management", "comfy.utils",
            )
        }
        for name, module in _make_fake_comfy_modules().items():
            sys.modules[name] = module
        _PROGRESS_BARS.clear()

    def tearDown(self):
        for name, module in self._saved_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    @staticmethod
    def _expected_output(sources, multiplier):
        rows = [sources[0].unsqueeze(0)]
        for pair_index in range(len(sources) - 1):
            for step in range(1, multiplier):
                rows.append(torch.full((1, 1, 1, 3), step / multiplier))
            rows.append(sources[pair_index + 1].unsqueeze(0))
        return torch.cat(rows)

    def _run(self, inference_model, *, frame_count, multiplier, chunk_size,
             diskbacked=False, offload_path=None):
        sources = [torch.full((1, 1, 3), float(10 * (index + 1))) for index in range(frame_count)]
        result = interpolate_frame_stream(
            interp_model=_FakeInterpModel(inference_model),
            frames=sources,
            frame_count=frame_count,
            height=1,
            width=1,
            multiplier=multiplier,
            chunk_size=chunk_size,
            diskbacked_offload=diskbacked,
            offload_path=offload_path,
            cleanup_after=True,
        )
        return result, sources

    def _assert_result(self, result, sources, multiplier):
        expected = self._expected_output(sources, multiplier)
        self.assertEqual(tuple(result.shape), tuple(expected.shape))
        self.assertTrue(torch.allclose(result, expected))

    def _assert_progress_total(self, frame_count, multiplier):
        total = (frame_count - 1) * (multiplier - 1)
        counted = sum(sum(bar.updates) for bar in _PROGRESS_BARS)
        self.assertEqual(counted, total)

    def test_chunk_zero_keeps_one_pass_per_pair(self):
        ifnet = _FakeIfnet(with_multi=False)
        result, sources = self._run(ifnet, frame_count=5, multiplier=3, chunk_size=0)
        self._assert_result(result, sources, 3)
        self._assert_progress_total(5, 3)
        # One unbatched call per pair, exactly like the pre-chunking behavior.
        self.assertEqual(ifnet.calls, [2, 2, 2, 2])

    def test_chunked_ram_passes_respect_the_cap(self):
        ifnet = _FakeIfnet(with_multi=False)
        result, sources = self._run(ifnet, frame_count=3, multiplier=5, chunk_size=2)
        self._assert_result(result, sources, 5)
        self._assert_progress_total(3, 5)
        self.assertEqual(ifnet.calls, [2, 2, 2, 2])

    def test_chunked_diskbacked_output_flushes_completely(self):
        ifnet = _FakeIfnet()
        with tempfile.TemporaryDirectory() as temp_dir:
            result, sources = self._run(
                ifnet, frame_count=4, multiplier=3, chunk_size=2,
                diskbacked=True, offload_path=temp_dir,
            )
            self._assert_result(result, sources, 3)
            self._assert_progress_total(4, 3)
            # Release the mapped tensor before the directory is cleaned up.
            del result
            gc.collect()

    def test_chunk_caps_multi_timestep_passes(self):
        ifnet = _FakeIfnet()
        result, sources = self._run(ifnet, frame_count=3, multiplier=7, chunk_size=3)
        self._assert_result(result, sources, 7)
        self._assert_progress_total(3, 7)
        self.assertEqual(ifnet.multi_calls, [[1 / 7, 2 / 7, 3 / 7], [4 / 7, 5 / 7, 6 / 7]] * 2)
        self.assertEqual(ifnet.calls, [])

    def test_multi_timestep_oom_resumes_from_emitted_frames(self):
        # The first multi-timestep chunk of the first pair succeeds, the
        # second raises OOM: the timestep loop must finish the remaining
        # frame of that pair instead of rewriting the emitted ones.
        ifnet = _FakeIfnet(multi_oom_after=1)
        result, sources = self._run(ifnet, frame_count=3, multiplier=5, chunk_size=3)
        self._assert_result(result, sources, 5)
        self._assert_progress_total(3, 5)
        # Pair 0: one multi chunk of 3, then the loop resumes at step 3 with a
        # single frame (the three already-emitted frames are not recomputed).
        self.assertEqual(len(ifnet.multi_calls), 1)
        self.assertEqual(ifnet.calls[0], 1)
        # The second and final pair uses the timestep loop only, chunked by 3.
        self.assertEqual(ifnet.calls[1:], [3, 1])

    def test_loop_oom_halving_stays_below_the_chunk_cap(self):
        # Every pass larger than 2 timesteps raises OOM, so the capped batch
        # of 4 must halve before the pair can complete. Failed passes are not
        # recorded; the batch of 4 raises once and every retry runs at 2.
        ifnet = _FakeIfnet(oom_above=2, with_multi=False)
        result, sources = self._run(ifnet, frame_count=4, multiplier=5, chunk_size=4)
        self._assert_result(result, sources, 5)
        self._assert_progress_total(4, 5)
        # The halved batch of 2 persists across all three pairs.
        self.assertEqual(ifnet.calls, [2, 2, 2, 2, 2, 2])

    def test_image_batch_routes_chunk_size(self):
        ifnet = _FakeIfnet(with_multi=False)
        images = torch.stack([torch.full((1, 1, 3), float(10 * (index + 1))) for index in range(4)])
        result = interpolate_image_batch(
            interp_model=_FakeInterpModel(ifnet),
            images=images,
            bypass=False,
            multiplier=2,
            chunk_size=1,
            diskbacked_offload=False,
            offload_path=None,
            cleanup_after=True,
        )
        expected = self._expected_output(list(images), 2)
        self.assertTrue(torch.allclose(result, expected))
        self.assertEqual(ifnet.calls, [1, 1, 1])

    def test_image_batch_bypass_ignores_chunk_size(self):
        images = torch.rand(3, 1, 1, 3)
        result = interpolate_image_batch(
            interp_model=None,
            images=images,
            bypass=True,
            multiplier=2,
            chunk_size=8,
            diskbacked_offload=False,
            offload_path=None,
            cleanup_after=True,
        )
        self.assertIs(result, images)


if __name__ == "__main__":
    unittest.main()
