# trackers/bytetrack/tracker.py
import time
from collections import deque
import numpy as np
from .matching import greedy_match
from .kalman_filter import SimpleKalman
from .utils import tlbr_to_xywh

_next_id = 1
def _get_id():
    global _next_id
    tid = _next_id
    _next_id += 1
    return tid

class Track:
    def __init__(self, bbox, score, classname=None, max_age=30):
        # bbox: (x1,y1,x2,y2)
        self.bbox = bbox
        self.score = score
        self.classname = classname
        self.id = _get_id()
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.max_age = max_age
        self.history = deque(maxlen=50)  # store centroids
        cx,cy,w,h = tlbr_to_xywh(bbox)
        self.kf = SimpleKalman(dt=1.0)
        self.kf.initiate(cx,cy)
        self.last_update_time = time.time()

    def predict(self):
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1

    def update(self, bbox, score):
        self.bbox = bbox
        self.score = score
        cx,cy,w,h = tlbr_to_xywh(bbox)
        self.kf.update(cx,cy)
        self.hits += 1
        self.time_since_update = 0
        self.last_update_time = time.time()
        self.history.append((cx,cy))

    def get_state(self):
        # return tlbr
        return self.bbox

    def centroid(self):
        cx,cy,w,h = tlbr_to_xywh(self.bbox)
        return (cx,cy)

class SimpleBYTETracker:
    def __init__(self, track_thresh=0.3, iou_threshold=0.3, max_age=30, frame_rate=15):
        self.track_thresh = track_thresh
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.tracks = []
        self.frame_rate = frame_rate

    def update(self, detections):
        """
        detections: list of [x1,y1,x2,y2,score,classname(optional)] 
        returns: list of active Track objects
        """
        now = time.time()
        det_bboxes = []
        det_scores = []
        det_classes = []
        for d in detections:
            det_bboxes.append(tuple(map(float, d[:4])))
            det_scores.append(float(d[4]))
            det_classes.append(d[5] if len(d)>5 else None)

        # Predict for existing tracks
        for t in self.tracks:
            t.predict()

        track_boxes = [t.bbox for t in self.tracks]
        matched, udet, utrk = greedy_match(det_bboxes, track_boxes, iou_thr=self.iou_threshold)

        # Update matched
        for (di, ti) in matched:
            self.tracks[ti].update(det_bboxes[di], det_scores[di])

        # Create new tracks for unmatched detections with score >= thresh
        for di in udet:
            if det_scores[di] >= self.track_thresh:
                newt = Track(det_bboxes[di], det_scores[di], classname=det_classes[di], max_age=self.max_age)
                self.tracks.append(newt)

        # Ageing & remove dead tracks
        new_tracks = []
        for t in self.tracks:
            if t.time_since_update <= self.max_age:
                new_tracks.append(t)
        self.tracks = new_tracks

        return self.tracks
