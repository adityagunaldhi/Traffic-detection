# utils/glare_reduce.py
import cv2
import numpy as np

def gamma_correction(img, gamma=1.0):
    inv = 1.0 / gamma
    table = np.array([(i/255.0)**inv * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img, table)

def apply_clahe(img, clip=2.0, tile=(8,8)):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
    cl = clahe.apply(l)
    limg = cv2.merge((cl,a,b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

def deglare_pipeline(img, use_gamma=True, gamma=1.2, use_clahe=True):
    out = img.copy()
    if use_gamma:
        out = gamma_correction(out, gamma=gamma)
    if use_clahe:
        out = apply_clahe(out)
    return out
