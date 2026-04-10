# utils/roi.py
import numpy as np
import cv2

def point_side(p, a, b):
    # Return sign of cross product to determine side
    return np.sign((b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]))

def is_crossing_line(prev_pt, curr_pt, a, b):
    # prev_pt and curr_pt: (x,y), a,b: line endpoints
    side1 = point_side(prev_pt, a, b)
    side2 = point_side(curr_pt, a, b)
    if side1 == 0 or side2 == 0:
        return False
    return side1 != side2

def draw_roi(img, a, b, color=(0,255,255), thickness=2):
    cv2.line(img, (int(a[0]),int(a[1])), (int(b[0]),int(b[1])), color, thickness)

