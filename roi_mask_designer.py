import cv2
import numpy as np

FRAME_PATH = "calibration_frame.jpg"
roi_pts = []

def click_event(event, x, y, flags, param):
    global roi_pts, img

    if event == cv2.EVENT_LBUTTONDOWN:
        roi_pts.append((x, y))
        cv2.circle(img, (x, y), 5, (0,255,255), -1)

        if len(roi_pts) > 1:
            cv2.line(img, roi_pts[-2], roi_pts[-1], (0,255,255), 2)

        cv2.imshow("ROI Mask Designer", img)

img = cv2.imread(FRAME_PATH)
cv2.imshow("ROI Mask Designer", img)
cv2.setMouseCallback("ROI Mask Designer", click_event)

print("Klik 4 titik ROI (searah jarum jam). Tekan ENTER jika selesai.")
while True:
    key = cv2.waitKey(1)
    if key == 13 and len(roi_pts) >= 4:
        break

print("\nROI_POLYGON =")
print(roi_pts)

cv2.destroyAllWindows()
