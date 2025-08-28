# player_tracking.py
import numpy as np
from norfair import Detection, Tracker as NorfairTracker

class PlayerTracker:
    """
    Tracks players across frames using Norfair (centroid-based).
    Uses vectorized Euclidean distance on 2-D centroids.
    """
    def __init__(self, dist_threshold=40, detection_threshold=0.3):
        # 'euclidean' is the vectorized, NumPy-based Euclidean distance
        self.tracker = NorfairTracker(
            distance_function="euclidean",
            distance_threshold=dist_threshold
        )
        self.detection_threshold = detection_threshold

    def update(self, detections):
        norfair_dets = []
        for det in detections:
            if det['type'] != 'person':
                continue
            x1, y1, x2, y2 = det['bbox']
            cen = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=float)
            score = det['score']
            if score >= self.detection_threshold:
                norfair_dets.append(Detection(
                    points=cen.reshape(1, 2),    # shape (1,2)
                    scores=np.array([score], dtype=float)
                ))

        tracked = self.tracker.update(norfair_dets)
        outputs = []
        for obj in tracked:
            cen = obj.estimate.flatten()  # back to (2,)
            # find nearest original bbox by centroid distance
            best = min(
                detections,
                key=lambda d: np.linalg.norm(
                    np.array([(d['bbox'][0] + d['bbox'][2]) / 2,
                              (d['bbox'][1] + d['bbox'][3]) / 2]) - cen
                )
            )
            outputs.append({
                'track_id': obj.id,
                'bbox': best['bbox'],
                'centroid': cen
            })
        return outputs
