# stream/video_saver.py
import cv2
import threading

class VideoSaver:
    def __init__(self, path, fourcc='mp4v', fps=10, frame_size=(640,360)):
        self.path = path
        self.fps = fps
        self.frame_size = frame_size
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), fps, frame_size)
        self.lock = threading.Lock()

    def write(self, frame):
        with self.lock:
            self.writer.write(frame)

    def close(self):
        with self.lock:
            self.writer.release()
