# trackers/bytetrack/kalman_filter.py
# Simple Kalman filter for (cx, cy, vx, vy)
import numpy as np

class SimpleKalman:
    def __init__(self, dt=1.0, process_var=1.0, meas_var=1.0):
        # state: [x, y, vx, vy]
        self.dt = dt
        self.F = np.array([[1,0,dt,0],
                           [0,1,0,dt],
                           [0,0,1,0],
                           [0,0,0,1]], dtype=np.float32)
        q = process_var
        self.Q = np.eye(4, dtype=np.float32) * q
        r = meas_var
        self.R = np.eye(2, dtype=np.float32) * r
        self.P = np.eye(4, dtype=np.float32)
        self.x = np.zeros((4,1), dtype=np.float32)
        self.initialized = False

    def initiate(self, cx, cy):
        self.x = np.array([[cx],[cy],[0.],[0.]], dtype=np.float32)
        self.initialized = True

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, cx, cy):
        z = np.array([[cx],[cy]], dtype=np.float32)
        H = np.array([[1,0,0,0],[0,1,0,0]], dtype=np.float32)
        y = z - H @ self.x
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(4, dtype=np.float32)
        self.P = (I - K @ H) @ self.P
        return self.x
