# Bug-fix summary

## Critical fixes
- Replaced removed NumPy aliases (`np.int`, `np.float`) and `np.product` with supported equivalents.
- Corrected Deep SORT appearance-encoder graph tensor lookup: the graph is imported under `net/`, so tensor lookup now uses `net/images:0` and `net/features:0`.
- Isolated the legacy appearance-encoder graph in its own TensorFlow graph/session so it does not collide with TensorFlow 2 eager YOLO inference.
- Replaced inference-latency-based speed estimates with frame-index/source-FPS calculations. Results are explicitly labeled pixels per second.
- Prevented invalid/degenerate boxes from entering Deep SORT and clipped detector boxes to image bounds.
- Avoided NaN cosine distances for zero-norm appearance vectors.

## High-priority fixes
- Added input-video and output-writer validation, safe output-directory creation, codec validation, and resource cleanup.
- Added class-aware non-maximum suppression and validation for box, class, and score array shapes.
- Removed random appearance embeddings for invalid crops; invalid crops now use deterministic zero patches.
- Handled empty feature batches and empty MOT detection files.
- Fixed TensorRT calibration preprocessing typo and made calibration image loading robust.
- Replaced removed `tensorflow.contrib.slim` usage with `tf_slim` and TensorFlow v1 compatibility APIs.
- Added validation for model names, image dimensions, thresholds, and Darknet weight-file integrity.
- Removed checked-in Python bytecode and added `.gitignore`.

## Dependencies
- Replaced the obsolete TensorFlow GPU 2.3 release candidate / Python 3.7 environment with a compatible Python 3.10, TensorFlow 2.10.1, NumPy 1.23.5, SciPy 1.10.1, CUDA 11.2, and cuDNN 8.1 dependency set.
- Added missing runtime dependencies including SciPy, EasyDict, and TF-Slim.

## Verification
- `python -m compileall -q .` — passed.
- `python -m pytest -q` — 8 passed.
- `git diff --check` — passed.

The current execution environment does not have TensorFlow installed and does not include the external YOLO Darknet weights or a test video. Therefore, full YOLO model loading, GPU inference, and end-to-end video playback were not executable here. The CPU-level Deep SORT and speed-estimation regressions are covered by the included tests.

## Security upgrade
- Upgraded TensorFlow from 2.10.1 to 2.11.1, the first patched release for CVE-2023-25668. The existing TensorFlow 2.11-compatible code uses `tensorflow.compat.v1` and TF-Slim where legacy APIs are needed.
- This version change addresses the previously identified TensorFlow CVE; it is not a claim that every one of the repository’s transitive dependencies or all Dependabot alerts are clean. Re-run GitHub Dependabot after pushing the updated lock/dependency files.
