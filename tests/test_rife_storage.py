"""Unit tests for RIFE disk-backed tensor storage."""

from __future__ import annotations

import gc
import tempfile
import unittest
from pathlib import Path

import torch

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


if __name__ == "__main__":
    unittest.main()
