# stream/ffmpeg_reader.py
import subprocess, time
import numpy as np
import threading
import imageio_ffmpeg as ffmpeg

class FrameGrabber(threading.Thread):
    def __init__(self, url, width, height, rw_timeout=20000000):
        super().__init__()
        self.url = url
        self.target_width = int(width)
        self.target_height = int(height)
        self.running = True
        self.frame = None
        self.process = None
        self.rw_timeout = rw_timeout

    def run(self):
        cmd = [
            ffmpeg.get_ffmpeg_exe(),
            '-re',
            '-fflags', '+genpts',
            '-probesize', '2M',
            '-analyzeduration', '2M',
            '-rw_timeout', str(self.rw_timeout),
            '-i', self.url,
            '-loglevel', 'error',
            '-an',
            '-vf', f'scale={self.target_width}:{self.target_height}',
            '-f', 'rawvideo',
            '-pix_fmt', 'bgr24',
            'pipe:1'
        ]
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10**6)
        expected_bytes = self.target_width * self.target_height * 3
        while self.running:
            raw = self.process.stdout.read(expected_bytes)
            if not raw or len(raw) != expected_bytes:
                time.sleep(0.05)
                continue
            self.frame = np.frombuffer(raw, np.uint8).reshape((self.target_height, self.target_width, 3))

    def stop(self):
        self.running = False
        if self.process:
            try:
                self.process.terminate()
            except:
                pass
