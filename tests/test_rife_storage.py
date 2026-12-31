"""Unit tests for RIFE disk-backed tensor storage."""

from __future__ import annotations

import gc
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import torch

from nodes.video import rife_engine
from nodes.video.rife_engine import allocate_output_tensor


class DiskBackedStorageTests(unittest.TestCase):
    def test_file_lives_until_last_view_is_released(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            tensor = allocate_output_tensor(
                (4, 8, 8, 3),
                torch.float32,
                diskbacked_offload=True,
                offload_path=temp_dir,
                cleanup_after=True,
                device="cpu",
                label="test",
            )
            backing_file = next(Path(temp_dir).glob("comfy-rife-*.tensor"))
            self.assertEqual(backing_file.stat().st_size, 4 * 8 * 8 * 3 * 4)

            tensor.fill_(0.25)
            view = tensor[1:]
            del tensor
            gc.collect()

            self.assertTrue(backing_file.exists())
            self.assertTrue(torch.allclose(view, torch.full_like(view, 0.25)))

            del view
            gc.collect()
            self.assertFalse(backing_file.exists())

    def test_cleanup_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            tensor = allocate_output_tensor(
                (2, 4),
                torch.float16,
                diskbacked_offload=True,
                offload_path=temp_dir,
                cleanup_after=False,
                device="cpu",
                label="keep",
            )
            backing_file = next(Path(temp_dir).glob("comfy-rife-*.tensor"))
            del tensor
            gc.collect()
            self.assertTrue(backing_file.exists())

    def test_regular_memory_allocation_does_not_create_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            tensor = allocate_output_tensor(
                (2, 4),
                torch.float32,
                diskbacked_offload=False,
                offload_path=temp_dir,
                cleanup_after=True,
                device="cpu",
                label="ram",
            )
            self.assertEqual(tuple(tensor.shape), (2, 4))
            self.assertEqual(list(Path(temp_dir).iterdir()), [])


class UnlinkRetryTests(unittest.TestCase):
    """Released-file removal must retry transient OS denials (Windows)."""

    def test_removal_succeeds_immediately_when_possible(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "comfy-rife-test.tensor"
            path.write_bytes(b"x")
            rife_engine._unlink_with_retries(path)
            self.assertFalse(path.exists())

    def test_transient_denial_is_retried_in_background(self):
        # Simulate the Windows sharing violation: the first removal attempt
        # is denied, the mapping "closes" shortly afterwards and the retry
        # timer then deletes the file for real.
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "comfy-rife-test.tensor"
            path.write_bytes(b"x")
            real_unlink = Path.unlink
            attempts = []

            def denied_once(self, missing_ok=False):
                attempts.append(self)
                if len(attempts) == 1:
                    raise PermissionError(5, "Access is denied")
                real_unlink(self, missing_ok=missing_ok)

            with mock.patch.object(rife_engine, "_UNLINK_RETRY_DELAYS", (0.05,)), \
                    mock.patch.object(Path, "unlink", denied_once):
                rife_engine._unlink_with_retries(path)
                self.assertEqual(len(attempts), 1)
                self.assertTrue(path.exists())

            deadline = time.monotonic() + 5.0
            while path.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertFalse(path.exists())

    def test_permanent_denial_warns_once_and_keeps_the_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "comfy-rife-test.tensor"
            path.write_bytes(b"x")

            def always_denied(self, missing_ok=False):
                raise PermissionError(5, "Access is denied")

            with mock.patch.object(rife_engine, "_UNLINK_RETRY_DELAYS", ()), \
                    mock.patch.object(Path, "unlink", always_denied), \
                    self.assertLogs("j0hnth3revel4t0r-nodes.video.rife", level="WARNING") as logs:
                rife_engine._unlink_with_retries(path)
            self.assertTrue(path.exists())
            self.assertTrue(
                any("Cleanup RIFE Temp Tensors" in message for message in logs.output)
            )


if __name__ == "__main__":
    unittest.main()
