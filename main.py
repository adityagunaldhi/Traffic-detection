import os
import time
import json
import math
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime

from utils.roi import draw_roi
from utils.glare_reduce import deglare_pipeline
from utils.sliding_window import SlidingWindow
from utils.io import CsvWriterAsync
from utils.speed import pixel_distance, estimate_speed_from_pixel_dist, ppm_by_y
from stream.ffmpeg_reader import FrameGrabber
from trackers.bytetrack.tracker import SimpleBYTETracker
from stream.video_saver import VideoSaver
from collections import deque



# ========================================================
# CONFIG
# ========================================================
MODEL_PATH = "models/openvino/best_int8_openvino_modelfeb2"
STREAM_URL = "https://cctvjss.jogjakota.go.id/atcs/ATCS_Utara-Timur_Gardena_Jl_Urip%20Sumoharjo_V_Timur.stream/chunklist_w765217102.m3u8"

TARGET_WIDTH = 640
TARGET_HEIGHT = 360
FIXED_FPS = 10
FRAME_TIME = 1.0 / FIXED_FPS

FRAME_SKIP = 2
IMG_SIZE = 416
CONF_THR = 0.25
DEVICE = "cpu"

ROI_P1 = (0, 318)
ROI_P2 = (638, 230)

PCU_FACTOR = {
    "motorbike": 0.25,   # MKJI: 0.25–0.5
    "car": 1.0,         # baseline
    "bus": 1.8,         # MKJI
    "truck": 1.6        # MKJI
}

# PPM = 4.511973562344514  

SAVE_CSV = "output/logs/traffic_log.csv"
CSV_FIELDS = [
    'period_start','period_end',

    'volume_interval',

    # flow
    'Q_veh_per_hour',
    'Q_pcu_per_hour',

    # density
    'density_veh_per_km',
    'density_pcu_per_km',

    # class counts
    'bus','car','motorbike','truck',

    # speed
    'speed_avg_total',
    'speed_avg_bus','speed_avg_car','speed_avg_motorbike','speed_avg_truck',

    'speed_min_bus','speed_median_bus','speed_max_bus',
    'speed_min_car','speed_median_car','speed_max_car',
    'speed_min_motorbike','speed_median_motorbike','speed_max_motorbike',
    'speed_min_truck','speed_median_truck','speed_max_truck',

    'LOS'
]


# Event-level crossing log
os.makedirs("output/events", exist_ok=True)
EVENT_LOG_PATH = "output/events/crossing_log.csv"
EVENT_FIELDS = [
    "timestamp","frame","track_id","class","speed_kmh","cx","cy","crossing"
]

WINDOW_SEC = 60

CLASS_NAMES = {0:"bus",1:"car",2:"motorbike",3:"truck"}

os.makedirs(os.path.dirname(SAVE_CSV), exist_ok=True)

VIDEO_OUT_DIR = "output/video"
os.makedirs(VIDEO_OUT_DIR, exist_ok=True)

video_path = os.path.join(
    VIDEO_OUT_DIR,
    f"traffic_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
)

video_writer = VideoSaver(
    path=video_path,
    fourcc='mp4v',
    fps=10,  # fps playback (tidak harus realtime)
    frame_size=(TARGET_WIDTH, TARGET_HEIGHT)
)

# ========================================================
# HELPERS
# ========================================================

def point_line_distance(pt, A, B):
    x0,y0 = pt
    x1,y1 = A
    x2,y2 = B
    num = abs((y2-y1)*x0 - (x2-x1)*y0 + x2*y1 - y2*x1)
    den = math.hypot(y2-y1, x2-x1)
    return num/den if den != 0 else 9999

def tolerant_crossing(p1, p2, A, B, tol=10):
    def orient(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    o1 = orient(p1,p2,A)
    o2 = orient(p1,p2,B)
    o3 = orient(A,B,p1)
    o4 = orient(A,B,p2)
    if (o1*o2 < 0) and (o3*o4 < 0):
        return True
    if point_line_distance(p2,A,B) <= tol:
        return True
    return False

def get_bbox_from_track(t):
    for attr in ["tlbr","bbox","last_bbox"]:
        if hasattr(t, attr):
            try: return tuple(getattr(t,attr))
            except: pass
    if hasattr(t,"to_tlbr"):
        try: return tuple(t.to_tlbr())
        except: pass
    return None

def center_from_bbox(b):
    x1,y1,x2,y2 = b
    return ((x1+x2)/2.0, (y1+y2)/2.0)


# ========================================================
# INITIALIZE
# ========================================================
print("Loading YOLO OpenVINO model...")
model = YOLO(MODEL_PATH)

grabber = FrameGrabber(STREAM_URL, TARGET_WIDTH, TARGET_HEIGHT)
grabber.start()
time.sleep(1.0)

tracker = SimpleBYTETracker(track_thresh=0.25, iou_threshold=0.3, max_age=30, frame_rate=15)
sliding = SlidingWindow(duration_s=WINDOW_SEC)

csv_writer  = CsvWriterAsync(SAVE_CSV, CSV_FIELDS)
event_writer = CsvWriterAsync(EVENT_LOG_PATH, EVENT_FIELDS)

period_last_dump = time.time()

class_counts = {"bus":set(),"car":set(),"motorbike":set(),"truck":set()}
speed_samples_per_class = {"bus":[], "car":[], "motorbike":[], "truck":[]}
speed_samples_global = deque(maxlen=200)
speed_buffer_by_track = {}
pcu_interval = 0.0
pcu_counted_ids = set()
pcu_events = []


CALIBRATION_FRAME = "calibration_frame.jpg"

prev_time = time.time()
fps_smooth = 0
frame_idx = 0


print("Starting main loop... Press 'q' to stop.")


# ========================================================
# MAIN LOOP
# ========================================================
try:
    while True:
        loop_start = time.time()

        frame = grabber.frame
        if frame is None:
            time.sleep(0.02)
            continue

        if not os.path.exists(CALIBRATION_FRAME):
            cv2.imwrite(CALIBRATION_FRAME, frame)
            print("Saved calibration_frame.jpg")

        frame_idx += 1
        if frame_idx % FRAME_SKIP != 0:
            continue

        now = time.time()
        inst_fps = 1.0/(now-prev_time) if now>prev_time else 0
        fps_smooth = fps_smooth*0.8 + inst_fps*0.2
        prev_time = now

        proc = deglare_pipeline(frame, use_gamma=True, gamma=1.2, use_clahe=True)
        results = model.predict(proc, imgsz=IMG_SIZE, conf=CONF_THR, device=DEVICE, verbose=False)
        r = results[0]

        detections = []
        for box in r.boxes:
            x1,y1,x2,y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            cname = CLASS_NAMES.get(cls, str(cls))
            detections.append([x1,y1,x2,y2,conf,cname])

        active_tracks = tracker.update(detections)



        # ==========================
        # PROCESS TRACKS
        # ==========================
        for t in active_tracks:

            bbox = get_bbox_from_track(t)
            if bbox is None:
                continue

            cur_pt = center_from_bbox(bbox)

            if not hasattr(t, "last_speed"):
                t.last_speed = None

            if not hasattr(t, "_bc_history"):
                t._bc_history = []
            if not hasattr(t, "_time_history"):
                t._time_history = []

            t._bc_history.append(cur_pt)
            t._time_history.append(now)

            if len(t._bc_history) > 6:
                t._bc_history.pop(0)
                t._time_history.pop(0)

            if len(t._bc_history) < 2:
                continue

            p1 = t._bc_history[-2]
            p2 = t._bc_history[-1]

            # ---- SPEED (HARUS DI DALAM LOOP) ----
            s_valid = None
            cy = p2[1]

            if 140 <= cy <= 320:

                N = min(5, len(t._bc_history) - 1)

                p1s = t._bc_history[-(N+1)]
                p2s = t._bc_history[-1]

                t1 = t._time_history[-(N+1)]
                t2 = t._time_history[-1]

                dt = t2 - t1
                if dt > 0:
                    pd = pixel_distance(p1s, p2s)
                    ppm = ppm_by_y(cy)

                    s_kmh = (pd / ppm) / dt * 3.6

                    if 0 < s_kmh <= 80:
                        s_valid = float(s_kmh)
                        speed_samples_global.append(s_valid)

                        buf = speed_buffer_by_track.setdefault(t.id, [])
                        buf.append(s_valid)
                        buf[:] = buf[-5:]
                        t.last_speed = sum(buf) / len(buf)



            # ---- ROI CROSSING ----
            cname = getattr(t, "classname", None) or getattr(t, "label", None) or getattr(t, "cls", None)
            if isinstance(cname, int):
                cname = CLASS_NAMES.get(cname, str(cname))

            if tolerant_crossing(p1, p2, ROI_P1, ROI_P2, tol=10):

                # --- PCU: HITUNG SEKALI PER KENDARAAN ---
                if t.id not in pcu_counted_ids:
                    pcu_value = PCU_FACTOR.get(cname, 1.0)
                    pcu_events.append((now, pcu_value))
                    pcu_counted_ids.add(t.id)

                # --- VOLUME ---
                sliding.add(t.id, timestamp=now)

                # --- CLASS COUNT ---
                if cname in class_counts:
                    class_counts[cname].add(t.id)

                    # --- SPEED (OPSIONAL, JIKA VALID) ---
                    speeds = speed_buffer_by_track.get(t.id, [])
                    if len(speeds) >= 5:
                        vehicle_speed = sum(speeds) / len(speeds)
                        speed_samples_per_class[cname].append(vehicle_speed)

                    # bersihkan buffer speed track ini
                    speed_buffer_by_track.pop(t.id, None)

                # ---- EVENT LOG ----
                try:
                    speed_for_log = round(s_valid,2) if s_valid is not None else 0.0
                except:
                    speed_for_log = 0.0

                try:
                    cx, cy = float(p2[0]), float(p2[1])
                except:
                    cx,cy = 0.0,0.0

                try:
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
                    event_writer.write({
                        "timestamp": timestamp,
                        "frame": frame_idx,
                        "track_id": t.id,
                        "class": cname,
                        "speed_kmh": speed_for_log,
                        "cx": round(cx,2),
                        "cy": round(cy,2),
                        "crossing": True
                    })
                except Exception as e:
                    print("Event write failed:", e)


        # ==========================
        # HUD & DISPLAY
        # ==========================
        unique60 = sliding.unique_count(now)
        q_per_min = unique60
        avg_speed_hud = float(np.mean(speed_samples_global)) if speed_samples_global else 0

        # LOS
        if avg_speed_hud>40: LOS='A'
        elif avg_speed_hud>30: LOS='B'
        elif avg_speed_hud>25: LOS='C'
        elif avg_speed_hud>15: LOS='D'
        elif avg_speed_hud>10: LOS='E'
        else: LOS='F'

        vis = frame.copy()
        draw_roi(vis,ROI_P1,ROI_P2, (0,215,255),3)

        # ==========================
        # DRAW SPEED ON BBOX (ONLY ACTIVE & UPDATED)
        # ==========================
        for t in active_tracks:

            # >>> FILTER PALING PENTING <<<
            # Jangan gambar track yang TIDAK terdeteksi di frame ini
            if t.time_since_update > 0:
                continue

            bbox = get_bbox_from_track(t)
            if bbox is None:
                continue

            x1, y1, x2, y2 = map(int, bbox)

            cname = getattr(t, "classname", None)
            if isinstance(cname, int):
                cname = CLASS_NAMES.get(cname, str(cname))

            label = cname

            #===================================           
            #Speed di BBOX
            #===================================
            if hasattr(t, "_bc_history") and len(t._bc_history) >= 2:
                cy = t._bc_history[-1][1]
                if 140 <= cy <= 320:
                    buf = speed_buffer_by_track.get(t.id, [])
                    if hasattr(t, "last_speed") and t.last_speed is not None and len(buf) >= 5:
                        label = f"{cname} {t.last_speed:.1f} km/h"

            #===================================           
            #TrackID di BBOX
            #===================================
            # label = f"{cname}"
            # if hasattr(t, "id"):
            #     label = f"{cname}-{t.id}"


            cv2.rectangle(vis, (x1, y1), (x2, y2), (0,255,255), 2)
            cv2.putText(
                vis,
                label,
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,255,255),
                2
            )




        y0=30; dy=28
        hud = [
            f"Unique(60s): {unique60}",
            f"Bus:{len(class_counts['bus'])} Car:{len(class_counts['car'])}",
            f"Motor:{len(class_counts['motorbike'])} Truck:{len(class_counts['truck'])}",
            # f"Speed:{avg_speed_hud:.1f} LOS:{LOS}",
            f"q/min:{q_per_min} FPS:{fps_smooth:.1f}"
        ]
        for i,t0 in enumerate(hud):
            cv2.putText(vis, t0, (10,y0+i*dy), cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

        video_writer.write(vis)

        cv2.imshow("Traffic Detection",vis)
        if cv2.waitKey(1)&0xFF==ord('q'):
            break

        # ==========================
        # PERIODIC SUMMARY CSV (every 60s)
        # ==========================
        if now - period_last_dump >= WINDOW_SEC:

            period_end = now
            volume_interval = sliding.unique_count(now)
            Q_veh_per_hour = volume_interval * (3600.0/WINDOW_SEC)
            # PCU
            pcu_events = [(ts, v) for (ts, v) in pcu_events if now - ts <= WINDOW_SEC]

            pcu_interval = sum(v for (_, v) in pcu_events)

            Q_pcu_per_hour = pcu_interval * (3600.0 / WINDOW_SEC)

            bus_count  = len(class_counts["bus"])
            car_count  = len(class_counts["car"])
            mot_count  = len(class_counts["motorbike"])
            trk_count  = len(class_counts["truck"])

            def stats(arr):
                if not arr: return 0,0,0,0
                arr=np.array(arr)
                return float(arr.mean()), float(arr.min()), float(np.median(arr)), float(arr.max())

            avg_bus,min_bus,med_bus,max_bus = stats(speed_samples_per_class["bus"])
            avg_car,min_car,med_car,max_car = stats(speed_samples_per_class["car"])
            avg_mot,min_mot,med_mot,max_mot = stats(speed_samples_per_class["motorbike"])
            avg_trk,min_trk,med_trk,max_trk = stats(speed_samples_per_class["truck"])

            # all_samples = speed_samples_per_class["bus"]+speed_samples_per_class["car"]+speed_samples_per_class["motorbike"]+speed_samples_per_class["truck"]
            # avg_speed_period = float(np.mean(all_samples)) if all_samples else 0

            # ==========================
            # AVG SPEED (PER VEHICLE)
            # ==========================
            vehicle_speeds = []

            for cls in ["bus","car","motorbike","truck"]:
                vehicle_speeds.extend(speed_samples_per_class[cls])

            avg_speed_period = (
                sum(vehicle_speeds) / len(vehicle_speeds)
                if vehicle_speeds else 0
            )

            if avg_speed_period>0:
                density_veh_per_km = Q_veh_per_hour / avg_speed_period
            else:  
                density_veh_per_km = 0

            density_pcu_per_km = (
                Q_pcu_per_hour / avg_speed_period
                if avg_speed_period > 0 else 0
            )
            # ==========================
            # LOS BASED ON DENSITY
            # ==========================
            num_lanes = 2
            k_lane = density_pcu_per_km / num_lanes

            if k_lane <= 10:
                LOS_p = 'A'
            elif k_lane <= 20:
                LOS_p = 'B'
            elif k_lane <= 30:
                LOS_p = 'C'
            elif k_lane <= 40:
                LOS_p = 'D'
            elif k_lane <= 50:
                LOS_p = 'E'
            else:
                LOS_p = 'F'


            row = {
                'period_start': time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(period_last_dump)),
                'period_end':   time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(period_end)),
                'volume_interval': volume_interval,
                'Q_veh_per_hour': round(Q_veh_per_hour,2),
                'Q_pcu_per_hour': round(Q_pcu_per_hour,2),
                'density_pcu_per_km': round(density_pcu_per_km,2),
                'density_veh_per_km': round(density_veh_per_km,2),
                'bus':bus_count,'car':car_count,'motorbike':mot_count,'truck':trk_count,
                'speed_avg_total': round(avg_speed_period,2),

                'speed_avg_bus':round(avg_bus,2),'speed_avg_car':round(avg_car,2),
                'speed_avg_motorbike':round(avg_mot,2),'speed_avg_truck':round(avg_trk,2),

                'speed_min_bus':round(min_bus,2),'speed_median_bus':round(med_bus,2),'speed_max_bus':round(max_bus,2),
                'speed_min_car':round(min_car,2),'speed_median_car':round(med_car,2),'speed_max_car':round(max_car,2),
                'speed_min_motorbike':round(min_mot,2),'speed_median_motorbike':round(med_mot,2),'speed_max_motorbike':round(max_mot,2),
                'speed_min_truck':round(min_trk,2),'speed_median_truck':round(med_trk,2),'speed_max_truck':round(max_trk,2),

                'LOS':LOS_p
            }

            csv_writer.write(row)

            # try flush
            try:
                if hasattr(csv_writer,"flush"):
                    csv_writer.flush()
            except: pass

            class_counts = { "bus":set(),"car":set(),"motorbike":set(),"truck":set() }
            speed_samples_per_class = {"bus":[], "car":[], "motorbike":[], "truck":[]}
            period_last_dump = period_end


except KeyboardInterrupt:
    print("Stopped by user.")

finally:
    grabber.stop()
    csv_writer.close()
    event_writer.close()
    try:
        video_writer.close()
    except:
        pass
    cv2.destroyAllWindows()
    print("Shutdown complete.")
