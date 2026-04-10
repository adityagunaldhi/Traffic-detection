# trackers/bytetrack/utils.py
import numpy as np

def xyxy_to_tlbr(xyxy):
    x1, y1, x2, y2 = xyxy
    return int(x1), int(y1), int(x2), int(y2)

def tlbr_to_xywh(tlbr):
    x1, y1, x2, y2 = tlbr
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w/2
    cy = y1 + h/2
    return (cx, cy, w, h)

def bbox_area(bbox):
    x1,y1,x2,y2 = bbox
    return max(0, x2-x1) * max(0, y2-y1)
