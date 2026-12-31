# j0hnth3revel4t0r ComfyUI Nodes

**Author:** `j0hnth3revel4t0r`  
**Pack / Registry ID:** `j0hnth3revel4t0r-nodes`  
**Version:** `1.2.2`

An expandable ComfyUI custom-node pack with utilities for large RIFE frame-interpolation workflows.

## Included nodes

### RIFE DiskBacked Interpolation (IMAGE)

Interpolates a ComfyUI `IMAGE` batch using the built-in **Load Frame Interpolation Model** node and a RIFE `INTERP_MODEL` checkpoint.

Settings:

- **Bypass:** return the original image batch unchanged.
- **Multiplier:** output frame multiplier from 2× to 16×.
- **Chunk Size:** maximum intermediate frames computed per RIFE inference pass. With disk-backed output, finished frames are flushed to the backing file in blocks of this size. `0` = automatic (one pass per frame pair); lower values reduce RIFE GPU memory for large multipliers.
- **Diskbacked Offload:** write the output tensor to a memory-mapped file instead of allocating the complete output in RAM.
- **Offload Path:** optional directory. Empty uses the operating-system temporary directory.
- **Cleanup After:** when enabled, the backing file is removed after the final tensor/storage reference is released. When disabled, the file is retained.

The node keeps only the adjacent source frames and the current RIFE inference data on the model device. The output is a regular ComfyUI `IMAGE` tensor backed by a file when offloading is enabled.

### RIFE DiskBacked Video Interpolation (VIDEO)

A native ComfyUI V3 `VIDEO` node with the same settings. Connect a `VIDEO` input and the built-in RIFE `INTERP_MODEL`.

For file-backed videos, the node decodes frames incrementally with PyAV instead of first calling `get_components()` and materializing the full original image sequence. It preserves the input audio, metadata, color-space/bit-depth settings and frame-rate information; the output frame rate is multiplied by the selected factor. The RIFE output frames are disk-backed when enabled.

ComfyUI component-created videos and alpha-bearing videos use ComfyUI's component API fallback. That fallback preserves alpha (interpolated linearly) but materializes the source `IMAGE` components in memory before interpolation. RIFE itself operates on RGB frames.

**Important:** this is output offloading, not a guarantee that every part of a video workflow is disk-backed. The decoder and RIFE inference process one frame pair at a time for file-backed video, but downstream nodes may copy or materialize the output tensor in RAM. Audio is held as an audio waveform tensor in memory.

### RIFE checkpoint compatibility

Use ComfyUI's built-in **Load Frame Interpolation Model** node and select a RIFE/IFNet checkpoint from `models/frame_interpolation`.

The node requires the RIFE IFNet model implementation. The built-in loader also supports FILM models, but FILM is not supported by this node. Use an actual RIFE model such as a compatible RIFE v4.x checkpoint.

### Cleanup RIFE Temp Tensors

Deletes regular files matching `comfy-rife-*.tensor` in the OS temporary directory:

- **Windows:** the user's system temporary directory.
- **macOS / Linux:** the system temporary directory (or `$TMPDIR`).

The node does not recurse into subdirectories or follow symbolic links. It passes the input `IMAGE` batch through unchanged and forces itself to execute on each workflow run. This utility is intended for stale files left behind by interrupted runs; normal `Cleanup After` removes the mapped file when its output storage is released.

## Installation

### Manual installation

1. Open a terminal in `ComfyUI/custom_nodes/`.
2. Run `git clone https://github.com/Scout064/j0hnth3revel4t0r-ComfyUI-nodes.git`.
3. Confirm the resulting path is `ComfyUI/custom_nodes/j0hnth3revel4t0r-ComfyUI-nodes/`.
4. Restart ComfyUI.
5. Find **RIFE DiskBacked Interpolation** and **RIFE DiskBacked Video Interpolation** under `video/Frame Interpolation`, and **Cleanup RIFE Temp Tensors** under `utils/cleanup`.

### Install from a release ZIP

1. Stop ComfyUI.
2. Extract the `j0hnth3revel4t0r-ComfyUI-nodes` folder from the ZIP into `ComfyUI/custom_nodes/`.
3. If the pack is already installed, merge/overwrite the package files in the existing folder. Keep its `.git` and ComfyUI-Manager tracking metadata; do not delete the existing installation folder first.
4. Restart ComfyUI.

### ComfyUI-Manager

For Manager-managed updates, install this pack through a supported Manager source (the Comfy Registry, or a Git repository installation where supported by your Manager version). A ZIP extracted manually does not contain Git history or Manager's `.tracking` install metadata, so current Manager versions may report it as an invalid/unmanaged installation. Do not add a fabricated `.tracking` file to work around that warning.

## Adding more nodes later

Keep the pack identity and installation folder stable. Add node implementations to a category folder under `nodes/`, then register each class in `nodes/__init__.py`.

Suggested layout:

```text
j0hnth3revel4t0r-ComfyUI-nodes/
├── __init__.py                 # ComfyUI entry point
├── pyproject.toml              # one stable pack / Registry identity
├── nodes/
│   ├── __init__.py             # central node mappings
│   ├── cleanup/
│   │   ├── __init__.py
│   │   └── rife_temp_tensors.py
│   ├── image/
│   │   ├── __init__.py
│   │   └── rife_diskbacked.py
│   ├── video/
│   │   ├── __init__.py
│   │   ├── rife_engine.py      # shared disk-backed RIFE engine
│   │   └── rife_video.py       # V3 VIDEO node (via comfy_entrypoint)
│   └── utilities/              # future general utility nodes
├── docs/
└── templates/
```

Existing node mapping keys are preserved so saved workflows using earlier nodes continue to resolve.

For each new node:

1. Create a Python module under the appropriate category in `nodes/`.
2. Import the class in `nodes/__init__.py`.
3. Add a unique, permanent class key to `NODE_CLASS_MAPPINGS`.
4. Add the user-facing label to `NODE_DISPLAY_NAME_MAPPINGS`.
5. Update this README and `CHANGELOG.md`.

Do not change existing node mapping keys after users have saved workflows using them. Add new nodes with new keys instead.

## Workflow examples

**IMAGE:**

`Load Frame Interpolation Model (RIFE) → RIFE DiskBacked Interpolation → downstream IMAGE node`

**VIDEO:**

`Load Video → RIFE DiskBacked Video Interpolation → Save Video`

**Typical settings for large jobs:**

- Bypass: `false`
- Multiplier: `2` initially; increase only when needed
- Chunk Size: `0` (automatic); lower it if RIFE runs out of GPU memory at high resolutions or multipliers
- Diskbacked Offload: `true`
- Offload Path: a fast SSD/NVMe with sufficient free space
- Cleanup After: `true`

The output file is temporary while its tensor is in use. Do not manually move or delete it during execution. For persistent inspection, set `Cleanup After` to `false` and remove retained files yourself after the workflow is finished.

## Known limitations

- Requires a current ComfyUI installation with the V3 `VIDEO` API and its PyAV-backed video implementation for the VIDEO node.
- Requires a RIFE IFNet model; FILM checkpoints are rejected with an actionable error.
- The file-backed video path relies on ComfyUI's current private frame-orientation helper to match its video decode behavior. ComfyUI internal changes may require an update to this node.
- Videos whose frame-count metadata is inaccurate (particularly some variable-frame-rate or damaged files) may fail the exact frame-count validation rather than silently returning a truncated output.
- The output is disk-backed, but downstream nodes can still allocate RAM copies. The component/alpha fallback also materializes the input image tensor.
- If a process is terminated abruptly, cleanup cannot run. `Cleanup RIFE Temp Tensors` removes stale default-temp files; retained/custom-path files can be removed manually.
- On Windows the OS briefly keeps a released mapping open, so file removal is retried in the background (after 1, 5 and 30 seconds); if every attempt fails, `Cleanup RIFE Temp Tensors` removes the stale file on the next run.

See `docs/rife-diskbacked-interpolation.md` for output sizing, storage lifetime and safety notes.

## Dependencies

No additional pip packages are declared. ComfyUI supplies PyTorch, PyAV, NumPy and the native video API.

## Comfy Registry publishing

The package metadata is configured for the supplied publisher and this GitHub repository:

- **Publisher ID:** `j0hnth3revel4t0r`
- **Registry package ID:** `j0hnth3revel4t0r-nodes`
- **Repository:** https://github.com/Scout064/j0hnth3revel4t0r-ComfyUI-nodes

The package is published on the Comfy Registry. Registry version 1.0.1 was flagged by the Registry's automated security scan — a false positive: the node read the `LOCALAPPDATA` environment variable only to locate the Windows Temp directory, never to modify it. Flagged versions cannot be replaced in place; version 1.0.2 supersedes it and resolves the temp directory with Python's built-in `tempfile` module instead. Publish new versions through GitHub Actions:

1. Create a Registry API key for the `j0hnth3revel4t0r` publisher in the Comfy Registry.
2. Add it to this GitHub repository as an Actions secret named `REGISTRY_ACCESS_TOKEN`.
3. Open **Actions → Publish to Comfy registry → Run workflow**.

After publication, users can install the pack with `comfy node install j0hnth3revel4t0r-nodes`. Increment `version` in `pyproject.toml` for each subsequent release. The workflow runs manually and also automatically whenever a commit pushed to `main` changes `pyproject.toml`, so a version bump publishes on its own.
