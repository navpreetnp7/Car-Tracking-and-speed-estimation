import numpy as np
import pytest

from core.speed import SpeedEstimator
from deep_sort.detection import Detection
from deep_sort.nn_matching import _cosine_distance
from deep_sort.preprocessing import non_max_suppression
from deep_sort.tracker import Tracker
from deep_sort.nn_matching import NearestNeighborDistanceMetric


def test_speed_uses_source_video_frame_time_not_processing_time():
    estimator = SpeedEstimator(60)
    assert estimator.update(7, [0, 0, 10, 10], 1) == 0.0
    # Center moves four pixels over two source frames: 4 * 60 / 2 = 120.
    assert estimator.update(7, [4, 0, 14, 10], 3) == pytest.approx(120.0)


def test_speed_handles_non_consecutive_observations_and_prunes_tracks():
    estimator = SpeedEstimator(30)
    estimator.update(1, [0, 0, 10, 10], 10)
    assert estimator.update(1, [0, 6, 10, 16], 13) == pytest.approx(60.0)
    estimator.retain([])
    assert estimator.update(1, [0, 6, 10, 16], 14) == 0.0


def test_speed_rejects_invalid_fps():
    with pytest.raises(ValueError):
        SpeedEstimator(0)


def test_detection_rejects_degenerate_boxes():
    with pytest.raises(ValueError):
        Detection([1, 2, 0, 4], 0.9, "car", np.ones(128))


def test_nms_suppresses_same_class_but_not_different_classes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [1, 1, 10, 10]],
                     dtype=np.float32)
    classes = np.array(["car", "car", "person"])
    scores = np.array([0.8, 0.9, 0.7])
    kept = non_max_suppression(boxes, classes, 0.5, scores)
    assert set(kept) == {1, 2}


def test_nms_empty_input_and_validation():
    assert non_max_suppression(np.empty((0, 4)), [], 0.5) == []
    with pytest.raises(ValueError):
        non_max_suppression([[0, 0, -1, 3]], ["car"], 0.5)


def test_cosine_distance_is_finite_for_zero_embeddings():
    distances = _cosine_distance(np.array([[0.0, 0.0]]),
                                 np.array([[1.0, 0.0]]))
    assert np.isfinite(distances).all()
    assert distances[0, 0] == pytest.approx(1.0)


def test_tracker_keeps_id_for_associated_detection():
    metric = NearestNeighborDistanceMetric("cosine", 0.4, None)
    tracker = Tracker(metric, n_init=1)
    feature = np.array([1.0, 0.0], dtype=np.float32)
    first = Detection([10, 10, 20, 20], 0.95, "car", feature)
    tracker.predict()
    tracker.update([first])
    track_id = tracker.tracks[0].track_id

    second = Detection([11, 10, 20, 20], 0.95, "car", feature)
    tracker.predict()
    tracker.update([second])
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].track_id == track_id
    assert tracker.tracks[0].is_confirmed()
