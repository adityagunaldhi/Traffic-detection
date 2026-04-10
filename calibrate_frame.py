import cv2
import math

FRAME_PATH = "calibration_frame2.jpg"  

pts = []

def click_event(event, x, y, flags, param):
    global pts, img

    if event == cv2.EVENT_LBUTTONDOWN:
        pts.append((x, y))
        print(f"Point clicked: {pts[-1]}")
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("PPM Calibration", img)

        if len(pts) == 2:
            (x1, y1), (x2, y2) = pts
            pixel_dist = math.hypot(x2 - x1, y2 - y1)
            print("\n----------------------------------------")
            print(f"Pixel distance = {pixel_dist:.2f} px")

            real_m = float(input("Masukkan jarak sebenarnya (meter): "))
            ppm = pixel_dist / real_m

            print(f"\n>>> HASIL PPM = {ppm:.4f} px/meter")
            print("Masukkan nilai ini ke main.py → PPM =", ppm)
            print("----------------------------------------\n")

            pts.clear()

img = cv2.imread(FRAME_PATH)
if img is None:
    print("ERROR: calibration_frame.jpg tidak ditemukan. Jalankan main.py dulu.")
    exit()

cv2.imshow("PPM Calibration", img)
cv2.setMouseCallback("PPM Calibration", click_event)

print("Klik dua titik yang jaraknya diketahui untuk menghitung PPM.")
cv2.waitKey(0)
