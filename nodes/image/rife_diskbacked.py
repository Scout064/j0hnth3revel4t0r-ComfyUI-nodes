"""Legacy IMAGE node for disk-backed ComfyUI RIFE interpolation."""

from __future__ import annotations

from typing import Any

from ..video.rife_engine import interpolate_image_batch


class RifeDiskBackedInterpolation:
    """Interpolate an IMAGE batch with ComfyUI's native INTERP_MODEL."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "interp_model": ("INTERP_MODEL",),
                "images": ("IMAGE",),
                "bypass": ("BOOLEAN", {"default": False}),
                "multiplier": ("INT", {"default": 2, "min": 2, "max": 16, "step": 1}),
                "diskbacked_offload": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Write the complete output tensor to a memory-mapped file instead of allocating it in RAM."},
                ),
                "offload_path": (
                    "STRING",
                    {"default": "", "multiline": False, "tooltip": "Optional directory for temporary tensor files. Leave empty to use the system temporary directory."},
                ),
                "cleanup_after": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Delete the backing file when the output tensor is no longer referenced."},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "interpolate"
    CATEGORY = "video/Frame Interpolation"

    def interpolate(
        self,
        interp_model: Any,
        images: Any,
        bypass: bool,
        multiplier: int,
        diskbacked_offload: bool,
        offload_path: str,
        cleanup_after: bool,
    ):
        output = interpolate_image_batch(
            interp_model=interp_model,
            images=images,
            bypass=bypass,
            multiplier=multiplier,
            diskbacked_offload=diskbacked_offload,
            offload_path=offload_path,
            cleanup_after=cleanup_after,
        )
        return (output,)
