import cv2
import time
import threading
import subprocess
import numpy as np
import pandas as pd
import imageio_ffmpeg as ffmpeg
from ultralytics import YOLO
from openvino import Core

# === 1️⃣ Inisialisasi OpenVINO dan Model ===
MODEL_PATH = "bestfinal_openvino_modeldynamic"

ie = Core()
available_devices = ie.available_devices
print("💡 Device tersedia:", available_devices)

# pilih otomatis GPU Intel jika ada
device_name = "GPU" if "GPU" in available_devices else "CPU"
print(f"🚀 Memuat model OpenVINO di {device_name}...")

# Load model YOLO (format baru — folder)
model = YOLO(MODEL_PATH)
print("✅ Model YOLO OpenVINO siap digunakan")

# === 2️⃣ URL stream CCTV Jogja ===
STREAM_URL = "https://cctvjss.jogjakota.go.id/atcs/ATCS_gondomanan.stream/chunklist_w300666115.m3u8"

# === 3️⃣ Deteksi resolusi stream ===
print("🔍 Mendeteksi resolusi stream...")
cap_test = cv2.VideoCapture(STREAM_URL)
if not cap_test.isOpened():
    print("❌ Gagal membuka stream. Periksa koneksi atau URL.")
    exit()

width = int(cap_test.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap_test.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap_test.get(cv2.CAP_PROP_FPS)
cap_test.release()

if width == 0 or height == 0:
    width, height = 640, 360
if fps == 0:
    fps = 15.0

print(f"📹 Resolusi terdeteksi: {width}x{height} @ {fps:.1f} FPS")

# === 4️⃣ Set parameter efisiensi ===
target_width = min(width, 416)
target_height = int(target_width * height / width)
frame_skip = 3
save_log = True
save_video = False

# === 5️⃣ Kategori kepadatan kendaraan ===
def get_density_label(count):
    if count < 5:
        return "LOW", (0, 255, 0)
    elif count < 10:
        return "MEDIUM", (0, 255, 255)
    else:
        return "HIGH", (0, 0, 255)

# === 6️⃣ Thread pembaca stream dengan ffmpeg ===
class FrameGrabber(threading.Thread):
    def __init__(self, url):
        super().__init__()
        self.url = url
        self.frame = None
        self.running = True
        self.process = None

    def run(self):
        cmd = [
            ffmpeg.get_ffmpeg_exe(),

            # === MODE STABIL UNTUK HLS M3U8 ===
            '-re',                       # baca dengan kecepatan realtime (wajib)
            '-fflags', '+genpts',        # perbaiki timestamp
            '-probesize', '2M',          # buffer besar → stabil
            '-analyzeduration', '2M',    # analisa stream lebih stabil
            '-rw_timeout', '20000000',   # timeout baca 20 detik

            '-i', self.url,
            '-loglevel', 'error',
            '-an',

            # ⚠️ Tidak pakai fps=5 lagi
            f'-vf', f'scale={target_width}:{target_height}',

            '-f', 'rawvideo',
            '-pix_fmt', 'bgr24',
            'pipe:1'
        ]

        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10**6)
        expected_bytes = target_width * target_height * 3

        while self.running:
            raw = self.process.stdout.read(expected_bytes)

            if not raw or len(raw) != expected_bytes:
                time.sleep(0.05)  # berikan waktu ffmpeg untuk isi buffer
                continue

            self.frame = np.frombuffer(raw, np.uint8).reshape(
                (target_height, target_width, 3)
            )

    def stop(self):
        self.running = False
        if self.process:
            self.process.terminate()

# === 7️⃣ Jalankan inferensi real-time ===
grabber = FrameGrabber(STREAM_URL)
grabber.start()

print("🚦 Streaming dimulai (Tekan Q untuk berhenti)...")
log_data = []
start_time = time.time()
prev_time = time.time()
counter = 0

try:
    while True:
        frame = grabber.frame
        if frame is None:
            time.sleep(0.05)
            continue

        counter += 1
        if counter % frame_skip != 0:
            continue

        # FPS aktual
        now = time.time()
        fps_actual = 1 / (now - prev_time)
        prev_time = now

        # === 8️⃣ Deteksi objek ===
        results = model.predict(frame, imgsz=416, conf=0.25, stream_buffer=False, device="cpu", vid_stride=5, verbose=False)
        boxes = results[0].boxes
        annotated = results[0].plot()

        vehicle_count = len(boxes)
        confs = results[0].boxes.conf.tolist()
        avg_conf = sum(confs) / len(confs) if confs else 0
        density_label, color = get_density_label(vehicle_count)

        # === 9️⃣ Overlay informasi di layar ===
        cv2.putText(annotated, f'Count: {vehicle_count}', (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(annotated, f'Density: {density_label}', (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(annotated, f'Avg Conf: {avg_conf:.2f}', (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(annotated, f'FPS: {fps_actual:.2f}', (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.imshow("Traffic Detection (OpenVINO Dynamic)", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("🛑 Dihentikan oleh user.")
            break

        # === 🔢 Simpan log ringan ===
        if save_log:
            elapsed = time.time() - start_time
            log_data.append({
                'time': elapsed,
                'vehicle_count': vehicle_count,
                'density': density_label,
                'avg_conf': avg_conf,
                'fps': fps_actual
            })

except KeyboardInterrupt:
    print("🛑 Dihentikan oleh user.")
finally:
    grabber.stop()
    cv2.destroyAllWindows()

    if save_log and log_data:
        pd.DataFrame(log_data).to_csv('traffic_density_log_openvino.csv', index=False)
        print("📊 Log disimpan ke traffic_density_log_openvino.csv")

    print("✅ Proses selesai (stabil & adaptif) 🚀")
