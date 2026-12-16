# Vehicle detection, tracking, and speed estimation

This project combines a pretrained YOLOv4/YOLOv3 detector, Deep SORT tracking,
and TensorFlow to detect vehicles, maintain track IDs, and estimate image-plane
speed from consecutive tracked positions.

> **Speed units:** the displayed speed is **pixels per second (px/s)**. It is
> calculated from the source video's frame rate and is not a real-world speed
> such as km/h or mph. Physical speed requires camera calibration and scene
> geometry.

## Requirements

The supported dependency set is pinned in `requirements-gpu.txt` to avoid the
legacy TensorFlow/NumPy incompatibilities in the original environment. The
provided Conda environment uses Python 3.10, TensorFlow 2.11.1, NumPy 1.23.5,
CUDA 11.2, and cuDNN 8.1.

```bash
conda env create -f conda-gpu.yml
conda activate yolov4-gpu
```

For a CPU-only setup, create a Python 3.10 environment and install
`requirements-gpu.txt`; TensorFlow 2.11.1 runs CPU-only on native Windows. On
Linux/WSL2, the standard TensorFlow 2.11.1 package can use a compatible NVIDIA
CUDA/cuDNN installation.

## Model files

Download the pretrained Darknet YOLOv4 weights and save them as
`data/yolov4.weights` (or pass a different path to `save_model.py`). The
appearance embedding graph used by Deep SORT is included at
`model_data/mars-small128.pb`.

Convert the Darknet weights to a TensorFlow SavedModel:

```bash
python save_model.py --model yolov4 --weights ./data/yolov4.weights \
  --output ./checkpoints/yolov4-416
```

## Run on a video

Place your video under `data/video/`, then run:

```bash
python object_tracker.py \
  --video ./data/video/test.mp4 \
  --output ./outputs/tracked.avi \
  --output_format XVID \
  --model yolov4
```

For MP4 output, use a compatible codec such as `mp4v` and an `.mp4` filename:

```bash
python object_tracker.py --video ./data/video/test.mp4 \
  --output ./outputs/tracked.mp4 --output_format mp4v --dont_show
```

Use `--video 0` for the default webcam. The default detector input size is 416
and must be a positive multiple of 32. `--score` and `--iou` must be between 0
and 1. The tracker currently filters detections to the COCO `car` class.

## Speed estimation

For each confirmed track, the center-point displacement between observations
is multiplied by the source frame rate and divided by the number of elapsed
video frames. This avoids using variable model-inference latency as the time
base. If the video does not report a valid frame rate, the application uses a
30 FPS fallback and logs a warning.

## Tests

Run the CPU-level regression tests (they do not require TensorFlow or model
weights):

```bash
python -m pytest -q
```

## References

- https://github.com/hunglc007/tensorflow-yolov4-tflite
- https://github.com/nwojke/deep_sort
- https://github.com/theAIGuysCode/yolov4-deepsort
