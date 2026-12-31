"""Shared, bounded-memory RIFE interpolation and disk-backed tensor storage.

The inference loop follows ComfyUI's built-in FrameInterpolate implementation
and consumes the same INTERP_MODEL/CoreModelPatcher object. Output tensors can
be allocated as memory-mapped files instead of large in-memory allocations.
"""

from __future__ import annotations

import logging
import math
import shutil
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Iterable

import torch

_LOGGER = logging.getLogger("j0hnth3revel4t0r-nodes.video.rife")
_FILE_PREFIX = "comfy-rife-"
_FILE_SUFFIX = ".tensor"
# Windows keeps the mapping of a released tensor briefly open after the last
# Python reference dies, so removal can fail at __del__ time and must be
# retried. Antivirus scanners holding temp files are covered by the same
# backoff.
_UNLINK_RETRY_DELAYS = (1.0, 5.0, 30.0)


def _unlink_with_retries(path: Path, attempt: int = 0) -> None:
    """Remove a released tensor file, retrying while the OS blocks deletion.

    Runs from ``__del__`` and timer threads: it never raises and never
    blocks. When every attempt fails, the file is left behind for the
    Cleanup RIFE Temp Tensors node instead of being force-removed while a
    mapping may still be in use.
    """
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        if attempt < len(_UNLINK_RETRY_DELAYS):
            delay = _UNLINK_RETRY_DELAYS[attempt]
            try:
                timer = threading.Timer(delay, _unlink_with_retries, args=(path, attempt + 1))
                timer.daemon = True
                timer.start()
            except (OSError, RuntimeError):
                # Thread creation can fail during interpreter shutdown.
                _LOGGER.warning(
                    "Could not schedule cleanup of RIFE tensor file %s (%s); "
                    "use Cleanup RIFE Temp Tensors to remove it.",
                    path,
                    error,
                )
            else:
                _LOGGER.debug(
                    "RIFE tensor file %s is not removable yet (%s); retrying in %.0fs",
                    path,
                    error,
                    delay,
                )
        else:
            _LOGGER.warning(
                "Could not remove released RIFE tensor file %s after retries (%s); "
                "use Cleanup RIFE Temp Tensors to remove it.",
                path,
                error,
            )
        return
    _LOGGER.debug("Removed disk-backed RIFE tensor file: %s", path)


class _DiskFileOwner:
    """Owns a mapped tensor's backing file until its storage is released."""

    __slots__ = ("path", "delete_on_release")

    def __init__(self, path: Path, delete_on_release: bool):
        self.path = path
        self.delete_on_release = delete_on_release

    def __del__(self):
        if not self.delete_on_release:
            return
        # Windows closes the backing mapping only after this teardown, so a
        # synchronous unlink can fail with a sharing violation; the retry
        # helper then removes the file moments later.
        _unlink_with_retries(self.path)


def _get_offload_directory(user_path: str | None) -> Path:
    """Resolve and create the selected offload directory."""
    raw_path = (user_path or "").strip()
    directory = Path(raw_path).expanduser() if raw_path else Path(tempfile.gettempdir())
    directory.mkdir(parents=True, exist_ok=True)
    if not directory.is_dir():
        raise NotADirectoryError(f"RIFE offload path is not a directory: {directory}")
    return directory.resolve()


def allocate_output_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    diskbacked_offload: bool,
    offload_path: str | None,
    cleanup_after: bool,
    device: torch.device | str,
    label: str = "frames",
) -> torch.Tensor:
    """Allocate a tensor in RAM or as a shared memory-mapped file.

    The owner is attached to the untyped storage rather than only to the
    returned Tensor. Views that share the storage therefore keep the owner
    (and backing file) alive as long as the mapped storage is referenced.
    """
    if not shape or any(int(dimension) <= 0 for dimension in shape):
        raise ValueError(f"Invalid output tensor shape: {shape!r}")

    if not diskbacked_offload:
        return torch.empty(shape, dtype=dtype, device=device)

    directory = _get_offload_directory(offload_path)
    element_count = math.prod(shape)
    element_size = torch.empty((), dtype=dtype).element_size()
    required_bytes = element_count * element_size
    free_bytes = shutil.disk_usage(directory).free
    if free_bytes < required_bytes:
        raise OSError(
            "Insufficient free disk space for RIFE output: "
            f"need {required_bytes / (1024 ** 3):.2f} GiB, "
            f"have {free_bytes / (1024 ** 3):.2f} GiB in {directory}"
        )

    filename = f"{_FILE_PREFIX}{uuid.uuid4().hex}-{label}{_FILE_SUFFIX}"
    file_path = directory / filename
    try:
        mapped = torch.from_file(
            str(file_path),
            shared=True,
            size=element_count,
            dtype=dtype,
        ).view(shape)
        owner = _DiskFileOwner(file_path, cleanup_after)
        storage = mapped.untyped_storage()
        try:
            storage._j0hn_rife_disk_owner = owner
        except Exception:
            # Tensor objects permit Python attributes too. This fallback is
            # less robust for downstream views, but keeps normal pass-through
            # and cache lifetimes safe on PyTorch builds with restricted storage.
            mapped._j0hn_rife_disk_owner = owner
        _LOGGER.info(
            "Allocated disk-backed RIFE %s tensor: shape=%s dtype=%s size=%.2f GiB path=%s cleanup=%s",
            label,
            shape,
            dtype,
            required_bytes / (1024 ** 3),
            file_path,
            cleanup_after,
        )
        return mapped
    except BaseException:
        # The mapping may still be open while the exception unwinds; the
        # retry helper removes the file once the OS releases it.
        _unlink_with_retries(file_path)
        raise


class _ChunkedOutputWriter:
    """Sequential writer for the interpolated output tensor.

    Without a staging buffer, each produced batch is copied into the output
    tensor directly. With one, finished frames accumulate in a small RAM
    buffer and are flushed to the (potentially memory-mapped) output in one
    copy per chunk, grouping page-faulting writes. Frames must be emitted in
    final output order and ``flush()`` must be called before the result is
    read; every emitted batch must fit the staging buffer in one piece.
    """

    __slots__ = ("result", "stage", "index", "fill")

    def __init__(self, result: torch.Tensor, stage: torch.Tensor | None):
        self.result = result
        self.stage = stage
        self.index = 0
        self.fill = 0

    def emit(self, batch: torch.Tensor) -> None:
        """Append one batch of (n, H, W, 3) frames in final output order."""
        count = batch.shape[0]
        if self.stage is None:
            self.result[self.index : self.index + count].copy_(batch)
        else:
            if self.fill + count > self.stage.shape[0]:
                self.flush()
            self.stage[self.fill : self.fill + count].copy_(batch)
            self.fill += count
        self.index += count

    def flush(self) -> None:
        """Write any staged frames into the output tensor."""
        if self.fill:
            self.result[self.index - self.fill : self.index].copy_(self.stage[: self.fill])
            self.fill = 0


def _prepare_rife_model(interp_model: Any):
    """Return ComfyUI model-management objects for an IFNet RIFE model."""
    from comfy import model_management

    if not hasattr(interp_model, "model") or not hasattr(interp_model, "load_device"):
        raise TypeError(
            "Expected ComfyUI's INTERP_MODEL from Load Frame Interpolation Model."
        )

    inference_model = interp_model.model
    required_methods = ("memory_used_forward", "extract_features")
    if any(not callable(getattr(inference_model, name, None)) for name in required_methods):
        raise TypeError(
            "This node requires a RIFE IFNet checkpoint. The built-in loader also "
            "supports FILM, which is not supported by this node."
        )

    return model_management, inference_model


def interpolate_frame_stream(
    *,
    interp_model: Any,
    frames: Iterable[torch.Tensor],
    frame_count: int,
    height: int,
    width: int,
    multiplier: int,
    chunk_size: int = 0,
    diskbacked_offload: bool,
    offload_path: str | None,
    cleanup_after: bool,
) -> torch.Tensor:
    """Interpolate an iterable of HWC RGB tensors without batching source frames.

    ``chunk_size`` bounds the intermediate frames computed per inference pass.
    With disk-backed output it additionally activates a RAM staging buffer of
    the same size so finished frames are flushed to the mapped file per chunk
    instead of each pass and source frame being written separately. ``0``
    keeps the original one-pass-per-frame-pair behavior.
    """
    if frame_count < 2:
        raise ValueError("RIFE frame streaming requires at least two input frames")
    if not isinstance(multiplier, int) or not 2 <= multiplier <= 16:
        raise ValueError(f"multiplier must be an integer from 2 to 16; got {multiplier!r}")
    if not isinstance(chunk_size, int) or not 0 <= chunk_size <= 16:
        raise ValueError(f"chunk_size must be an integer from 0 (auto) to 16; got {chunk_size!r}")

    model_management, inference_model = _prepare_rife_model(interp_model)
    device = interp_model.load_device
    model_dtype = interp_model.model_dtype()
    output_device = (
        torch.device("cpu")
        if diskbacked_offload
        else model_management.intermediate_device()
    )

    total_pairs = frame_count - 1
    intermediates_per_pair = multiplier - 1
    total_steps = total_pairs * intermediates_per_pair
    from comfy import utils as comfy_utils

    progress = comfy_utils.ProgressBar(total_steps)
    # Match the native ComfyUI interpolator's model-patcher lifecycle. The
    # checkpoint may be loaded/offloaded by ComfyUI, so explicitly request it
    # before the first IFNet call.
    activation_mem = inference_model.memory_used_forward(
        (1, height, width, 3), model_dtype
    )
    model_management.load_models_gpu([interp_model], memory_required=activation_mem)

    output_dtype = model_management.intermediate_dtype()
    total_output_frames = total_pairs * multiplier + 1
    result = allocate_output_tensor(
        (total_output_frames, height, width, 3),
        output_dtype,
        diskbacked_offload=diskbacked_offload,
        offload_path=offload_path,
        cleanup_after=cleanup_after,
        device=output_device,
        label="images",
    )

    # A positive chunk size caps the timesteps per inference pass. With
    # disk-backed output it also activates a RAM staging buffer of the same
    # size, so finished frames are flushed to the mapped file per chunk
    # instead of one pass or source frame at a time.
    timestep_batch = (
        min(chunk_size, intermediates_per_pair) if chunk_size > 0 else intermediates_per_pair
    )
    stage = (
        torch.empty((chunk_size, height, width, 3), dtype=output_dtype, device=output_device)
        if chunk_size > 0 and diskbacked_offload
        else None
    )

    frame_iterator = iter(frames)
    try:
        first_frame = next(frame_iterator)
    except StopIteration as exc:
        del result
        raise ValueError("The video contains no decodable frames") from exc

    if not isinstance(first_frame, torch.Tensor):
        del result
        raise TypeError("Video frame stream must yield torch.Tensor frames")
    if tuple(first_frame.shape) != (height, width, 3):
        actual_shape = tuple(first_frame.shape)
        del result
        raise ValueError(
            f"Decoded frame has shape {actual_shape}, expected {(height, width, 3)}"
        )

    writer = _ChunkedOutputWriter(result, stage)
    writer.emit(first_frame.to(device=output_device, dtype=output_dtype).unsqueeze(0))

    align = getattr(inference_model, "pad_align", 1)

    def prepare_frame(frame_hwc: torch.Tensor) -> torch.Tensor:
        frame = frame_hwc.unsqueeze(0).movedim(-1, 1).to(
            dtype=model_dtype,
            device=device,
        )
        if align > 1:
            from comfy.ldm.common_dit import pad_to_patch_size

            frame = pad_to_patch_size(frame, (align, align), padding_mode="reflect")
        return frame

    first_device_frame = prepare_frame(first_frame)
    padded_height, padded_width = first_device_frame.shape[2], first_device_frame.shape[3]
    timestep_values = [step / multiplier for step in range(1, multiplier)]
    full_timesteps = torch.tensor(
        timestep_values,
        device=device,
        dtype=model_dtype,
    ).reshape(intermediates_per_pair, 1, 1, 1)
    full_timesteps = full_timesteps.expand(
        -1,
        1,
        padded_height,
        padded_width,
    )

    multi_timestep = getattr(inference_model, "forward_multi_timestep", None)
    feature_cache: dict[str, Any] = {}
    previous_device_frame = first_device_frame

    try:
        with torch.inference_mode():
            for pair_index in range(total_pairs):
                try:
                    next_hwc = next(frame_iterator)
                except StopIteration as exc:
                    raise RuntimeError(
                        f"Video ended after {pair_index + 1} frames; metadata reported {frame_count}."
                    ) from exc
                if not isinstance(next_hwc, torch.Tensor) or tuple(next_hwc.shape) != (height, width, 3):
                    raise ValueError("All decoded video frames must have a consistent HWC RGB shape")

                current_device_frame = prepare_frame(next_hwc)
                frame0 = previous_device_frame
                frame1 = current_device_frame
                previous_device_frame = current_device_frame

                feature_cache["img0"] = (
                    feature_cache.pop("next")
                    if "next" in feature_cache
                    else inference_model.extract_features(frame0)
                )
                feature_cache["img1"] = inference_model.extract_features(frame1)
                feature_cache["next"] = feature_cache["img1"]

                used_multi_timestep = False
                pair_emitted = 0
                if multi_timestep is not None:
                    try:
                        for chunk_start in range(0, intermediates_per_pair, timestep_batch):
                            mids = multi_timestep(
                                frame0,
                                frame1,
                                timestep_values[chunk_start : chunk_start + timestep_batch],
                                cache=feature_cache,
                            )
                            mids = mids[:, :, :height, :width].movedim(1, -1)
                            mids = mids.clamp(0.0, 1.0).to(
                                device=output_device,
                                dtype=output_dtype,
                            )
                            writer.emit(mids)
                            pair_emitted += mids.shape[0]
                            progress.update(mids.shape[0])
                        used_multi_timestep = True
                    except model_management.OOM_EXCEPTION:
                        # Chunks of a partially completed multi-timestep pass
                        # have already written some frames of this pair; the
                        # timestep loop below resumes from pair_emitted.
                        model_management.soft_empty_cache()
                        multi_timestep = None

                if not used_multi_timestep:
                    step_index = pair_emitted
                    while step_index < intermediates_per_pair:
                        current_batch = min(timestep_batch, intermediates_per_pair - step_index)
                        try:
                            batch0 = frame0.expand(current_batch, -1, -1, -1)
                            batch1 = frame1.expand(current_batch, -1, -1, -1)
                            mids = inference_model(
                                batch0,
                                batch1,
                                timestep=full_timesteps[step_index : step_index + current_batch],
                                cache=feature_cache,
                            )
                            mids = mids[:, :, :height, :width].movedim(1, -1)
                            mids = mids.clamp(0.0, 1.0).to(
                                device=output_device,
                                dtype=output_dtype,
                            )
                            writer.emit(mids)
                            step_index += current_batch
                            progress.update(current_batch)
                        except model_management.OOM_EXCEPTION:
                            if timestep_batch <= 1:
                                raise
                            timestep_batch = max(1, timestep_batch // 2)
                            model_management.soft_empty_cache()

                writer.emit(next_hwc.to(device=output_device, dtype=output_dtype).unsqueeze(0))

        try:
            next(frame_iterator)
        except StopIteration:
            pass
        else:
            raise RuntimeError(
                f"Video contains more frames than the reported frame count ({frame_count})."
            )

    except BaseException:
        close = getattr(frame_iterator, "close", None)
        if callable(close):
            close()
        # Drop the writer's reference too, so a failed run releases the mapped
        # output file promptly instead of waiting for frame teardown.
        writer.result = None
        del result
        raise

    writer.flush()

    _LOGGER.info(
        "RIFE interpolation complete: input=%d output=%d size=%dx%d multiplier=%dx chunk_size=%d diskbacked=%s",
        frame_count,
        total_output_frames,
        width,
        height,
        multiplier,
        chunk_size,
        diskbacked_offload,
    )
    return result


def interpolate_image_batch(
    *,
    interp_model: Any,
    images: torch.Tensor,
    bypass: bool,
    multiplier: int,
    chunk_size: int = 0,
    diskbacked_offload: bool,
    offload_path: str | None,
    cleanup_after: bool,
) -> torch.Tensor:
    """Interpolate an NHWC ComfyUI IMAGE batch using native RIFE IFNet.

    ``chunk_size`` follows the semantics of :func:`interpolate_frame_stream`.
    """
    if bypass:
        _LOGGER.info("RIFE interpolation bypassed; returning original IMAGE tensor")
        return images
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise TypeError("images must be a 4D ComfyUI IMAGE tensor (N, H, W, C)")
    if images.shape[-1] != 3:
        raise ValueError(f"RIFE expects RGB images with 3 channels; got {images.shape[-1]}")
    if not isinstance(multiplier, int) or not 2 <= multiplier <= 16:
        raise ValueError(f"multiplier must be an integer from 2 to 16; got {multiplier!r}")

    num_frames, height, width, _ = images.shape
    if num_frames < 2:
        _LOGGER.info("RIFE received fewer than two frames; returning input unchanged")
        return images

    return interpolate_frame_stream(
        interp_model=interp_model,
        frames=(images[index] for index in range(num_frames)),
        frame_count=num_frames,
        height=height,
        width=width,
        multiplier=multiplier,
        chunk_size=chunk_size,
        diskbacked_offload=diskbacked_offload,
        offload_path=offload_path,
        cleanup_after=cleanup_after,
    )
