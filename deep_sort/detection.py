# vim: expandtab:ts=4:sw=4
import numpy as np


class Detection(object):
    """
    This class represents a bounding box detection in a single image.

    Parameters
    ----------
    tlwh : array_like
        Bounding box in format `(x, y, w, h)`.
    confidence : float
        Detector confidence score.
    feature : array_like
        A feature vector that describes the object contained in this image.

    Attributes
    ----------
    tlwh : ndarray
        Bounding box in format `(top left x, top left y, width, height)`.
    confidence : ndarray
        Detector confidence score.
    class_name : ndarray
        Detector class.
    feature : ndarray | NoneType
        A feature vector that describes the object contained in this image.

    """

    def __init__(self, tlwh, confidence, class_name, feature):
        self.tlwh = np.asarray(tlwh, dtype=np.float32)
        if self.tlwh.shape != (4,) or not np.all(np.isfinite(self.tlwh)):
            raise ValueError("tlwh must contain four finite values")
        if self.tlwh[2] <= 0 or self.tlwh[3] <= 0:
            raise ValueError("bounding-box width and height must be positive")
        self.confidence = float(confidence)
        if not np.isfinite(self.confidence):
            raise ValueError("confidence must be finite")
        self.class_name = class_name
        self.feature = np.asarray(feature, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(self.feature)):
            raise ValueError("feature vector must contain finite values")

    def get_class(self):
        return self.class_name

    def to_tlbr(self):
        """Convert bounding box to format `(min x, min y, max x, max y)`, i.e.,
        `(top left, bottom right)`.
        """
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    def to_xyah(self):
        """Convert bounding box to format `(center x, center y, aspect ratio,
        height)`, where the aspect ratio is `width / height`.
        """
        ret = self.tlwh.copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= max(float(ret[3]), np.finfo(np.float32).eps)
        return ret
