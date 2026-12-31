# RIFE DiskBacked Interpolation

## Why this node exists

ComfyUI's standard frame interpolator allocates its complete output tensor as one in-memory tensor. At high resolutions and frame counts, the output can exceed available system RAM. This node provides an alternative output allocation: a shared memory-mapped file created with `torch.from_file()`.

The file mapping is exposed as an ordinary PyTorch tensor, so the node's output type remains compatible with ComfyUI's `IMAGE` and `VIDEO` interfaces.

## Settings

| Setting | Description |
|---|---|
| Bypass | Returns the input unchanged without loading or running RIFE. |
| Multiplier | Number of output frames per input interval; supports 2× through 16×. |
| Chunk Size | Maximum intermediate frames computed per RIFE inference pass. With disk-backed output, finished frames (originals included) are staged in a small RAM buffer of this size and flushed to the backing file per chunk. `0` = automatic: one pass per frame pair. |
| Diskbacked Offload | Uses a disk-backed mapped tensor for the full interpolated output. Disabled uses normal tensor allocation. |
| Offload Path | Optional directory for mapped files. Empty uses `tempfile.gettempdir()`. |
| Cleanup After | Deletes the mapped file when the last tensor/storage reference is released. Disabled keeps the file. |

## Disk space calculation

For RGB float output, approximate mapped size is:

`((input_frames - 1) × multiplier + 1) × width × height × 3 × bytes_per_element`

The actual output dtype is selected by ComfyUI's `model_management.intermediate_dtype()`. The node checks available disk space before creating the mapping and raises an error with the requested and available capacity if the target volume is too small.

For example, 362 input frames at 3072 × 3840 with a 2× multiplier produce 723 output frames. At 2 bytes per element, RGB storage is roughly 47.7 GiB; at 4 bytes per element, it is roughly 95.3 GiB. Keep additional free space available for source video, audio, temporary files and downstream processing.

## Execution behavior

1. ComfyUI's `INTERP_MODEL` patcher is loaded through the native model-management API.
2. The node reads one source frame pair at a time.
3. RIFE computes intermediate timesteps. If the timestep batch runs out of GPU memory, the batch is reduced and retried, following the strategy used by ComfyUI's native interpolator. A multi-timestep pass that runs out of memory mid-pair resumes from the frames it already produced.
4. A positive Chunk Size caps the intermediate frames per inference pass, bounding model-device memory for large multipliers. With disk-backed output it also activates a RAM staging buffer of the same size: finished frames (originals included) are flushed to the mapped file per chunk, grouping page-faulting writes instead of writing each pass and source frame separately.
5. Original and interpolated frames are written sequentially into the output tensor.
6. The regular IMAGE tensor or VIDEO component is returned.

The node does not attempt to hold the full generated output on the GPU. The RIFE model and current frame-pair activations still require GPU memory.

## VIDEO behavior

When the input is a file-backed ComfyUI video, the node reads the source path and decodes frames incrementally. This avoids creating a complete source `IMAGE` tensor before interpolation. Audio is decoded and carried into the returned `VIDEO` object. The output frame rate is `input_frame_rate × multiplier`; audio duration and sample rate are not changed.

The path-based decoder mirrors ComfyUI's crop and display orientation behavior and preserves the source's declared bit depth, color space and chroma-subsampling metadata when constructing the output video.

When the input is a component-backed video, or when the source has an alpha channel, the node uses `video.get_components()` so it can preserve all components. Alpha is interpolated linearly; RGB uses RIFE. This fallback requires the original component IMAGE tensor in RAM.

## File lifecycle

Each execution gets a unique filename such as `comfy-rife-<uuid>-images.tensor`. The file is never reused across executions.

With cleanup enabled, an owner object is attached to the PyTorch storage. The backing file is removed only after the mapped storage is no longer referenced, so downstream nodes can continue reading the output. This is intentionally later than the end of the node's `execute()` method.

With cleanup disabled, the file remains on disk after the tensor is released. Use this for debugging only; the user is responsible for deleting retained files. A hard process termination can prevent automatic cleanup.

On Windows the operating system briefly keeps the backing mapping open after the last tensor reference dies, so a deletion attempt at release time can fail with a sharing violation. Removal is therefore retried in the background (after 1, 5 and 30 seconds). If every attempt fails — for example while another process still holds the file — the file is left behind and `Cleanup RIFE Temp Tensors` removes it on the next run.

## Safety and compatibility notes

- Use a fast SSD/NVMe path; random access and page faults on a slow disk can make downstream processing very slow.
- Do not delete, move or truncate a mapped file while the workflow is using it.
- Disk-backed output reduces the need to reserve the entire output as ordinary RAM, but it does not prevent downstream nodes from copying it into RAM.
- The VIDEO path uses ComfyUI's private `_FrameOrientationReader` to stay aligned with ComfyUI's current rotation handling. It may need adjustment after ComfyUI internal API changes.
- Use a RIFE IFNet checkpoint. FILM is not supported.
