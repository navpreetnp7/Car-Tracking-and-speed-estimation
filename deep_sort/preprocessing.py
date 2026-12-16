# vim: expandtab:ts=4:sw=4
import numpy as np
import cv2


def non_max_suppression(boxes, classes, max_bbox_overlap, scores=None):
    """Return indices of detections surviving class-aware NMS.

    Boxes use ``(x, y, width, height)``. Overlap is measured relative to
    each candidate box, matching the original Deep SORT implementation.
    """
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        return []
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4)")
    if not 0.0 <= max_bbox_overlap <= 1.0:
        raise ValueError("max_bbox_overlap must be between 0 and 1")
    if not np.all(np.isfinite(boxes)) or np.any(boxes[:, 2:] <= 0):
        raise ValueError("boxes must be finite with positive width and height")

    classes = np.asarray(classes)
    if len(classes) != len(boxes):
        raise ValueError("classes and boxes must have the same length")
    if scores is not None:
        scores = np.asarray(scores, dtype=np.float32)
        if scores.shape != (len(boxes),):
            raise ValueError("scores must contain one value per box")
        if not np.all(np.isfinite(scores)):
            raise ValueError("scores must be finite")

    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = x1 + boxes[:, 2], y1 + boxes[:, 3]
    area = boxes[:, 2] * boxes[:, 3]
    order = np.argsort(scores if scores is not None else y2)
    picked = []

    while order.size:
        current = int(order[-1])
        picked.append(current)
        remaining = order[:-1]
        if not remaining.size:
            break

        xx1 = np.maximum(x1[current], x1[remaining])
        yy1 = np.maximum(y1[current], y1[remaining])
        xx2 = np.minimum(x2[current], x2[remaining])
        yy2 = np.minimum(y2[current], y2[remaining])
        intersection = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        overlap = intersection / np.maximum(area[remaining], np.finfo(np.float32).eps)
        suppress = (overlap > max_bbox_overlap) & (classes[remaining] == classes[current])
        order = remaining[~suppress]

    return picked
