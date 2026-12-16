"""Frame-rate-aware image-space speed estimation for tracked objects."""

import math


class SpeedEstimator:
    """Estimate image-plane speed in pixels per second.

    The estimate uses video frame indices and the source video's frame rate,
    not wall-clock inference time. It is therefore stable when processing speed
    changes. It is not a physical road speed without camera calibration.
    """

    def __init__(self, fps):
        fps = float(fps)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be a finite positive number")
        self.fps = fps
        self._previous = {}

    def update(self, track_id, bbox_tlbr, frame_index):
        bbox = tuple(float(value) for value in bbox_tlbr)
        if len(bbox) != 4 or not all(math.isfinite(value) for value in bbox):
            raise ValueError("bbox_tlbr must contain four finite coordinates")
        x1, y1, x2, y2 = bbox
        center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        frame_index = int(frame_index)
        previous = self._previous.get(track_id)
        self._previous[track_id] = (center, frame_index)
        if previous is None:
            return 0.0

        previous_center, previous_frame = previous
        elapsed_frames = frame_index - previous_frame
        if elapsed_frames <= 0:
            return 0.0
        displacement = math.hypot(
            center[0] - previous_center[0], center[1] - previous_center[1]
        )
        return displacement * self.fps / elapsed_frames

    def retain(self, active_track_ids):
        """Discard stale track state so memory remains bounded on long videos."""
        active = set(active_track_ids)
        self._previous = {
            track_id: state for track_id, state in self._previous.items()
            if track_id in active
        }
