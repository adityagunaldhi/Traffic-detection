# utils/speed.py
import math

def estimate_speed_from_pixel_dist(pixel_dist, ppm, frame_interval):
    """
    pixel_dist: pixel distance between two measured points
    ppm: pixels per meter (px/m)
    frame_interval: seconds between samples (1/fps * frame_skip factor)
    returns speed in km/h
    """
    if ppm <= 0 or frame_interval <= 0:
        return 0.0
    meters = pixel_dist / ppm
    mps = meters / frame_interval
    kmh = mps * 3.6
    return kmh

def pixel_distance(p1, p2):
    return math.hypot(p2[0]-p1[0], p2[1]-p1[1])

def ppm_by_y(y, y_min=36, y_max=194.5, ppm_near=15.8169, ppm_far=2.2662):
    """
    Linear perspective approximation:
    - y kecil (jauh kamera) → ppm kecil
    - y besar (dekat kamera) → ppm besar
    """
    y = max(min(y, y_max), y_min)
    alpha = (y - y_min) / (y_max - y_min)
    return ppm_far + alpha * (ppm_near - ppm_far)
