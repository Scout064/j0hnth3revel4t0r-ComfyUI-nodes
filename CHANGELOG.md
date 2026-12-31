# Changelog

## 1.2.2 - 2026-12-31

- Registry packaging fix, no functional changes: `tests/` are excluded from the published package via `.comfyignore`, so the automated security prescan no longer sees test-suite patterns (`sys.modules` module fakes, monkeypatching) that never execute in ComfyUI. The unit tests remain in the repository.
- The runtime node code contains no scan-rule matches; this version is functionally identical to 1.2.1, which was verified on a live Windows ComfyUI installation.
- Node tooltips and the VIDEO node description were reworded into separate sentences (no semicolons in schema strings).
- Supersedes Registry releases 1.1.0–1.2.1, which remain published and may keep showing the automated scan's pending/flagged status (registry versions are immutable).

## 1.2.1 - 2026-12-31

- Fixed `Cleanup After` on Windows: the backing file is now removed with background retries (after 1, 5 and 30 seconds) instead of failing once with `PermissionError` while the OS still holds the released mapping open, which previously left the file behind.
- Removal warnings no longer dump a traceback; they name the file, the OS error and the `Cleanup RIFE Temp Tensors` remedy, and only appear after all retries fail.
- Allocation-failure cleanup uses the same retry path.
- Added unit tests for the retry behavior (immediate removal, transient-denial retry, permanent-denial warning).

## 1.2.0 - 2026-12-31

- Added a Chunk Size setting to RIFE DiskBacked Interpolation (IMAGE) and RIFE DiskBacked Video Interpolation (VIDEO).
- A positive chunk size caps the intermediate frames computed per RIFE inference pass, bounding model-device memory for large multipliers.
- With disk-backed output, finished frames (originals included) are staged in a small RAM buffer of the chunk size and flushed to the mapped file per chunk, grouping page-faulting writes instead of writing each pass and source frame separately.
- Chunk size 0 (default) keeps the previous behavior: one inference pass per frame pair, reduced reactively on GPU OOM.
- A multi-timestep pass that runs out of GPU memory mid-pair now resumes from the frames it already produced instead of restarting the pair.
- Added unit tests for chunked writing and end-to-end chunked interpolation against a mocked ComfyUI model stack.

## 1.1.0 - 2026-12-31

- Added RIFE DiskBacked Interpolation for native ComfyUI IMAGE batches.
- Added RIFE DiskBacked Video Interpolation as a native ComfyUI V3 VIDEO node.
- Added memory-mapped PyTorch output allocation with unique per-execution files, optional target directory, free-space validation and storage-lifetime cleanup.
- Reused ComfyUI's native RIFE IFNet model-patcher interface and OOM-aware timestep batching.
- Added incremental PyAV decoding for file-backed VIDEO inputs, carrying source audio and video metadata through the returned VIDEO object.
- Added component-video and alpha-video fallback; alpha planes are linearly interpolated.
- Kept the existing Cleanup RIFE Temp Tensors node and its mapping unchanged.
- Added documentation for workflows, output sizing, storage lifetime and known limitations.

## 1.0.2 - 2026-12-27

- Fixed the Comfy Registry security-scan finding in Cleanup RIFE Temp Tensors: the `LOCALAPPDATA` environment-variable read — classified as `python_environment_manipulation` (a false positive; the value was only used to locate the Windows Temp directory) — is replaced with `tempfile.gettempdir()`.
- Cleanup RIFE Temp Tensors is now cross-platform: it cleans the OS temporary directory on Windows, macOS and Linux instead of the Windows-only Temp folder.
- Added an MIT `LICENSE` and declared it in `pyproject.toml`; the Registry previously reported an empty license.
- Added macOS and Linux platform classifiers to `pyproject.toml`.
- Synchronized the package version across `pyproject.toml`, `__init__.py` and `README.md`.
- Supersedes Registry release 1.0.1, which remains published and flagged (registry versions are immutable).

## 1.0.1 - 2026-12-27

- Version bump for the initial Comfy Registry publication (no functional changes); later flagged by the Registry's automated security scan over the `LOCALAPPDATA` read.
- Publishing workflow now also triggers automatically when a commit pushed to `main` changes `pyproject.toml`.

## 1.0.0 - 2026-12-27

- Initial expandable ComfyUI node-pack structure, configured for the Comfy Registry.
- Added Cleanup RIFE Temp Tensors as the first node.
- Added central node mapping registry and guidance for adding future nodes.
- Added Comfy Registry project metadata (not yet published).
