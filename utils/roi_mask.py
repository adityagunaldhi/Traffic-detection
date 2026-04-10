# utils/roi_mask.py

import cv2
import numpy as np

class ROIMask:
    def __init__(self, polygon, frame_shape):
        """
        polygon     : list of (x, y)
        frame_shape : frame.shape
        """
        self.polygon = np.array(polygon, dtype=np.int32)
        self.mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        cv2.fillPoly(self.mask, [self.polygon], 255)

    def contains_point(self, x, y):
        """
        Cek apakah titik (x,y) berada di dalam ROI mask
        """
        if x < 0 or y < 0:
            return False
        if y >= self.mask.shape[0] or x >= self.mask.shape[1]:
            return False
        return self.mask[y, x] == 255

    def apply(self, frame):
        """
        Kembalikan frame yang sudah dimasking
        """
        return cv2.bitwise_and(frame, frame, mask=self.mask)

    def draw(self, frame, color=(0, 255, 255), thickness=2):
        """
        Gambar ROI polygon di frame (visualisasi)
        """
        cv2.polylines(
            frame,
            [self.polygon],
            isClosed=True,
            color=color,
            thickness=thickness
        )
