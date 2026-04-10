import cv2

FRAME_PATH = "calibration_frame.jpg"   # frame asli dari main.py

roi_pts = []

def click_event(event, x, y, flags, param):
    global roi_pts, img

    if event == cv2.EVENT_LBUTTONDOWN:
        roi_pts.append((x, y))
        print(f"Titik ROI: {roi_pts[-1]}")
        cv2.circle(img, (x, y), 5, (0, 255, 255), -1)
        cv2.imshow("ROI Designer", img)

        if len(roi_pts) == 2:
            (p1, p2) = roi_pts

            print("\n=========== ROI COORDINATE RESULT ===========")
            print(f"ROI_P1 = {p1}")
            print(f"ROI_P2 = {p2}")
            print("Masukkan ke main.py")
            print("=============================================\n")

            roi_pts.clear()

img = cv2.imread(FRAME_PATH)
if img is None:
    print("ERROR: calibration_frame.jpg tidak ditemukan. Jalankan main.py dulu.")
    exit()

cv2.imshow("ROI Designer", img)
cv2.setMouseCallback("ROI Designer", click_event)

print("Klik dua titik untuk membentuk garis ROI.")
cv2.waitKey(0)
cv2.destroyAllWindows()
