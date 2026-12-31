"""ComfyUI V3 VIDEO node wrapping the shared disk-backed RIFE engine.

VideoFromFile inputs are decoded one frame at a time so the original frame
sequence is not first materialized as one enormous IMAGE tensor. Component-
based videos (and videos with alpha) use ComfyUI's component API fallback.
"""

from __future__ import annotations

from fractions import Fraction
import itertools
import logging
import os
from typing import Any

import torch

from comfy_api.latest import ComfyExtension, Input, InputImpl, Types, io

from .rife_engine import interpolate_frame_stream, interpolate_image_batch

_LOGGER = logging.getLogger("j0hnth3revel4t0r-nodes.video.rife")
FrameInterpolationModel = io.Custom("INTERP_MODEL")


class _AlphaVideoFallback(Exception):
    """Signal that a transparent video should use the component fallback."""


class _VideoFileFrameStream:
    """Decode file-backed VIDEO inputs incrementally and collect their audio."""

    def __init__(self, video: Input.Video, source: str | os.PathLike):
        self.video = video
        self.source = source
        self.frame_count = int(video.get_frame_count())
        if self.frame_count < 1:
            raise ValueError("ComfyUI could not determine the input video's frame count")
        self.frame_rate = Fraction(video.get_frame_rate())
        self.bit_depth = video.get_bit_depth()
        self.color_space = video.get_color_space()
        self.chroma_subsampling = video.get_chroma_subsampling()
        self.metadata: dict[str, Any] | None = None
        self.audio = None
        self._iterator = self._decode()

    def __iter__(self):
        return self

    def __next__(self) -> torch.Tensor:
        return next(self._iterator)

    def close(self):
        close = getattr(self._iterator, "close", None)
        if callable(close):
            close()

    def _decode(self):
        # Import PyAV and NumPy only when the VIDEO node is executed.
        import av
        import numpy as np
        from comfy_api.latest._input import AudioInput
        from comfy_api.latest._input_impl.video_types import _FrameOrientationReader

        start_time, duration = self.video.get_active_trim_window()
        crop_rect = self.video.get_active_crop_rect()
        audio_chunks: list[np.ndarray] = []
        audio_sample_rate = 0
        audio_done = True
        has_first_audio_frame = False
        resampler = None
        align_graph = None
        orientation_reader = _FrameOrientationReader()

        with av.open(os.fspath(self.source), mode="r") as container:
            self.metadata = dict(container.metadata) if container.metadata else None
            video_stream = next((s for s in container.streams if s.type == "video"), None)
            if video_stream is None:
                raise ValueError(f"No decodable video stream found in {self.source}")
            video_stream.thread_type = "AUTO"

            audio_stream = next(
                (s for s in reversed(container.streams.audio) if s.codec_context is not None),
                None,
            )
            streams = [video_stream]
            if audio_stream is not None:
                streams.append(audio_stream)
                resampler = av.AudioResampler(format="fltp")
                audio_done = False
                audio_sample_rate = int(audio_stream.sample_rate or 0)

            time_base = video_stream.time_base
            start_pts = int(start_time / time_base) if time_base else 0
            end_pts = (
                int((start_time + duration) / time_base)
                if duration and time_base
                else None
            )
            if start_pts:
                container.seek(start_pts, stream=video_stream)

            byte_pixel_formats = {
                "yuvj420p", "yuvj422p", "yuvj444p", "rgb24", "rgba", "pal8"
            }
            float_pixel_formats = {
                "gbrpf16le", "gbrpf16be", "gbrapf16le", "gbrapf16be",
                "grayf16le", "grayf16be", "gbrpf32le", "gbrpf32be",
                "gbrapf32le", "gbrapf32be", "grayf32le", "grayf32be",
            }
            video_done = False

            for packet in container.demux(*streams):
                if video_done and audio_done:
                    break

                if packet.stream.type == "video":
                    if video_done:
                        continue
                    try:
                        decoded_frames = packet.decode()
                    except av.error.InvalidDataError:
                        _LOGGER.info("Skipping an invalid video packet while streaming %s", self.source)
                        continue

                    for frame in decoded_frames:
                        if frame.pts is not None and frame.pts < start_pts:
                            continue
                        if end_pts is not None and frame.pts is not None and frame.pts >= end_pts:
                            video_done = True
                            break

                        # RIFE operates on RGB. Preserve transparency by falling back
                        # to ComfyUI's full component decoder for alpha videos.
                        if any(component.is_alpha for component in frame.format.components) or frame.format.name == "pal8":
                            raise _AlphaVideoFallback()

                        pixel_format = frame.format.name
                        if pixel_format in byte_pixel_formats:
                            image_format = "rgb24"
                            divide_by_255 = True
                        else:
                            image_format = "gbrpf32le"
                            divide_by_255 = False

                        if pixel_format in float_pixel_formats:
                            byte_order = ">" if frame.format.is_big_endian else "<"
                            plane_dtype = np.dtype(
                                f"{byte_order}f{frame.format.components[0].bits // 8}"
                            )
                            planes = []
                            for component in frame.format.components:
                                plane = frame.planes[component.plane]
                                planes.append(
                                    np.ndarray(
                                        (frame.height, frame.width),
                                        dtype=plane_dtype,
                                        buffer=plane,
                                        strides=(plane.line_size, plane_dtype.itemsize),
                                    )
                                )
                            image = np.stack(
                                planes * 3 if len(planes) == 1 else planes,
                                axis=-1,
                                dtype=np.float32,
                            )
                        elif image_format == "gbrpf32le" and frame.width % 32 != 0:
                            if align_graph is None:
                                padded_width = ((frame.width + 31) // 32) * 32
                                padded_height = ((frame.height + 31) // 32) * 32
                                graph = av.filter.Graph()
                                graph_source = graph.add_buffer(
                                    width=frame.width,
                                    height=frame.height,
                                    format=frame.format.name,
                                    time_base=video_stream.time_base,
                                )
                                graph_pad = graph.add(
                                    "pad", f"{padded_width}:{padded_height}:0:0"
                                )
                                graph_fill = graph.add(
                                    "fillborders",
                                    f"left=0:right={padded_width - frame.width}:"
                                    f"top=0:bottom={padded_height - frame.height}:mode=smear",
                                )
                                graph_sink = graph.add("buffersink")
                                graph_source.link_to(graph_pad)
                                graph_pad.link_to(graph_fill)
                                graph_fill.link_to(graph_sink)
                                graph.configure()
                                align_graph = (graph_source, graph_sink)
                            align_graph[0].push(frame)
                            image = np.ascontiguousarray(
                                align_graph[1].pull().to_ndarray(format=image_format)[
                                    : frame.height, : frame.width
                                ]
                            )
                        else:
                            image = frame.to_ndarray(format=image_format)

                        rotation_quadrant, mirrored = orientation_reader.read(frame)
                        if mirrored:
                            image = image[::-1]
                        if rotation_quadrant or mirrored:
                            image = np.rot90(image, k=rotation_quadrant).copy()

                        if crop_rect is not None:
                            crop_x, crop_y, crop_width, crop_height = crop_rect
                            image = np.ascontiguousarray(
                                image[
                                    crop_y : crop_y + crop_height,
                                    crop_x : crop_x + crop_width,
                                ]
                            )

                        if divide_by_255:
                            image = np.divide(image, 255.0, dtype=np.float32)
                        else:
                            image = np.asarray(image, dtype=np.float32)
                        image = np.ascontiguousarray(image)
                        yield torch.from_numpy(image)

                elif packet.stream.type == "audio" and not audio_done and resampler is not None:
                    try:
                        decoded_audio = packet.decode()
                    except av.error.FFmpegError:
                        decoded_audio = ()
                    for audio_frame in itertools.chain.from_iterable(
                        map(resampler.resample, decoded_audio)
                    ):
                        if duration and audio_frame.time is not None and audio_frame.time > start_time + duration:
                            audio_done = True
                            break
                        if not has_first_audio_frame:
                            frame_start = (
                                float(audio_frame.pts * audio_frame.time_base)
                                if audio_frame.pts is not None and audio_frame.time_base
                                else 0.0
                            )
                            to_skip = max(
                                0,
                                int((start_time - frame_start) * audio_frame.sample_rate),
                            )
                            if to_skip >= audio_frame.samples:
                                continue
                            has_first_audio_frame = True
                            audio_chunks.append(audio_frame.to_ndarray()[..., to_skip:])
                        else:
                            audio_chunks.append(audio_frame.to_ndarray())
                        if audio_frame.sample_rate:
                            audio_sample_rate = int(audio_frame.sample_rate)

        # Flush delayed samples held by PyAV's resampler at end-of-stream.
        if resampler is not None:
            for audio_frame in resampler.resample(None):
                audio_chunks.append(audio_frame.to_ndarray())
                if audio_frame.sample_rate:
                    audio_sample_rate = int(audio_frame.sample_rate)

        if audio_chunks:
            audio_data = np.concatenate(audio_chunks, axis=1)
            if duration:
                audio_data = audio_data[..., : int(duration * audio_sample_rate)]
            audio_tensor = torch.from_numpy(np.ascontiguousarray(audio_data)).unsqueeze(0)
            self.audio = AudioInput(
                {
                    "waveform": audio_tensor,
                    "sample_rate": audio_sample_rate or 1,
                }
            )
        else:
            self.audio = None


class RifeDiskBackedVideoInterpolation(io.ComfyNode):
    """Interpolate a VIDEO object while preserving audio and video metadata."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RifeDiskBackedVideoInterpolation",
            display_name="RIFE DiskBacked Video Interpolation",
            category="video/Frame Interpolation",
            search_aliases=[
                "rife",
                "video frame interpolation",
                "disk offload",
                "memory mapped",
                "slow motion",
            ],
            description=(
                "RIFE frame interpolation for VIDEO inputs. File-backed videos are "
                "decoded one frame at a time. Output frames are disk-backed when enabled."
            ),
            inputs=[
                FrameInterpolationModel.Input("interp_model"),
                io.Video.Input("video"),
                io.Boolean.Input("bypass", default=False),
                io.Int.Input("multiplier", default=2, min=2, max=16),
                io.Int.Input(
                    "chunk_size",
                    default=0,
                    min=0,
                    max=16,
                    tooltip="Maximum intermediate frames computed per RIFE inference pass. With disk-backed output, finished frames are flushed to the backing file in blocks of this size. 0 = automatic (one pass per frame pair).",
                ),
                io.Boolean.Input(
                    "diskbacked_offload",
                    default=True,
                    tooltip="Write the complete output tensor to a memory-mapped file instead of allocating it in RAM.",
                ),
                io.String.Input(
                    "offload_path",
                    default="",
                    tooltip="Optional directory for temporary tensor files. Leave empty to use the system temporary directory.",
                ),
                io.Boolean.Input(
                    "cleanup_after",
                    default=True,
                    tooltip="Delete the backing file when the output tensor is no longer referenced.",
                ),
            ],
            outputs=[io.Video.Output("video")],
        )

    @classmethod
    def execute(
        cls,
        interp_model: Any,
        video: Input.Video,
        bypass: bool,
        multiplier: int,
        chunk_size: int,
        diskbacked_offload: bool,
        offload_path: str,
        cleanup_after: bool,
    ) -> io.NodeOutput:
        if bypass:
            return io.NodeOutput(video)

        # A file-backed VideoFromFile can provide a direct stream source. Decode
        # it sequentially to avoid materializing all original frames in RAM.
        # Do not call VideoInput's default get_stream_source(): for a
        # component-backed input that method serializes the whole video to a
        # BytesIO buffer. Only use the optimized override exposed by file-backed
        # implementations.
        from comfy_api.latest._input.video_types import VideoInput as ComfyVideoInput

        stream_getter = getattr(type(video), "get_stream_source", None)
        if stream_getter is not None and stream_getter is not ComfyVideoInput.get_stream_source:
            source = video.get_stream_source()
            if isinstance(source, (str, os.PathLike)):
                stream = _VideoFileFrameStream(video, source)
                try:
                    first_frame = next(stream)
                    frame_count = stream.frame_count
                    if frame_count < 2:
                        stream.close()
                        return io.NodeOutput(video)

                    height, width, channels = first_frame.shape
                    if channels != 3:
                        stream.close()
                        raise ValueError("Decoded video frames must be RGB")
                    images = interpolate_frame_stream(
                        interp_model=interp_model,
                        frames=itertools.chain((first_frame,), stream),
                        frame_count=frame_count,
                        height=height,
                        width=width,
                        multiplier=multiplier,
                        chunk_size=chunk_size,
                        diskbacked_offload=diskbacked_offload,
                        offload_path=offload_path,
                        cleanup_after=cleanup_after,
                    )
                    output_components = Types.VideoComponents(
                        images=images,
                        audio=stream.audio,
                        frame_rate=stream.frame_rate * multiplier,
                        metadata=stream.metadata,
                    )
                    output_video = InputImpl.VideoFromComponents(
                        output_components,
                        bit_depth=stream.bit_depth,
                        color_space=stream.color_space,
                        chroma_subsampling=stream.chroma_subsampling,
                    )
                    return io.NodeOutput(output_video)
                except _AlphaVideoFallback:
                    stream.close()
                    _LOGGER.info("Alpha video detected; using ComfyUI component decoding")

        # Fallback covers component-generated videos and alpha-bearing sources.
        # It preserves all ComfyUI video component semantics, including alpha.
        components = video.get_components()
        if components.images.shape[0] < 2:
            return io.NodeOutput(video)

        source_images = components.images
        alpha = components.alpha
        # Some user-created VideoFromComponents instances carry RGBA directly
        # in IMAGE instead of supplying the separate alpha component.
        if source_images.ndim == 4 and source_images.shape[-1] == 4:
            if alpha is None:
                alpha = source_images[..., 3:4]
            source_images = source_images[..., :3]

        images = interpolate_image_batch(
            interp_model=interp_model,
            images=source_images,
            bypass=False,
            multiplier=multiplier,
            chunk_size=chunk_size,
            diskbacked_offload=diskbacked_offload,
            offload_path=offload_path,
            cleanup_after=cleanup_after,
        )
        if alpha is not None and source_images.shape[0] >= 2:
            alpha = cls._interpolate_alpha(
                alpha=alpha,
                multiplier=multiplier,
                diskbacked_offload=diskbacked_offload,
                offload_path=offload_path,
                cleanup_after=cleanup_after,
            )

        output_components = Types.VideoComponents(
            images=images,
            audio=components.audio,
            frame_rate=Fraction(components.frame_rate) * multiplier,
            metadata=components.metadata,
            alpha=alpha,
        )
        output_video = InputImpl.VideoFromComponents(
            output_components,
            bit_depth=video.get_bit_depth(),
            color_space=video.get_color_space(),
            chroma_subsampling=video.get_chroma_subsampling(),
        )
        return io.NodeOutput(output_video)

    @staticmethod
    def _interpolate_alpha(
        *,
        alpha,
        multiplier: int,
        diskbacked_offload: bool,
        offload_path: str,
        cleanup_after: bool,
    ):
        """Linearly interpolate alpha planes; RIFE itself operates on RGB."""
        if alpha.ndim == 4 and alpha.shape[-1] == 1:
            alpha_has_channel = True
            alpha_planes = alpha[..., 0]
        elif alpha.ndim == 3:
            alpha_has_channel = False
            alpha_planes = alpha
        else:
            raise ValueError(
                f"Expected alpha with shape (N,H,W) or (N,H,W,1); got {tuple(alpha.shape)}"
            )

        frame_count, height, width = alpha_planes.shape
        output_count = (frame_count - 1) * multiplier + 1
        device = torch.device("cpu") if diskbacked_offload else alpha.device
        from .rife_engine import allocate_output_tensor

        output = allocate_output_tensor(
            (output_count, height, width),
            alpha.dtype,
            diskbacked_offload=diskbacked_offload,
            offload_path=offload_path,
            cleanup_after=cleanup_after,
            device=device,
            label="alpha",
        )
        output[0].copy_(alpha_planes[0].to(device=device))
        index = 1
        for pair_index in range(frame_count - 1):
            a0 = alpha_planes[pair_index].to(device=device, dtype=torch.float32)
            a1 = alpha_planes[pair_index + 1].to(device=device, dtype=torch.float32)
            for step in range(1, multiplier):
                t = step / multiplier
                blended = a0.mul(1.0 - t).add(a1, alpha=t)
                if not alpha.dtype.is_floating_point:
                    blended = blended.round()
                output[index].copy_(blended.to(dtype=alpha.dtype))
                index += 1
            output[index].copy_(alpha_planes[pair_index + 1].to(device=device))
            index += 1
        return output.unsqueeze(-1) if alpha_has_channel else output


class RifeDiskBackedVideoExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [RifeDiskBackedVideoInterpolation]


async def comfy_entrypoint() -> RifeDiskBackedVideoExtension:
    return RifeDiskBackedVideoExtension()
