# utils/io.py
import threading
import queue
import csv
import time
import os

class CsvWriterAsync:
    def __init__(self, path, fieldnames):
        self.path = path
        self.fieldnames = fieldnames
        self.q = queue.Queue()
        self._stop = threading.Event()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def write(self, data_dict):
        self.q.put(data_dict)

    def _worker(self):
        first = True
        while not self._stop.is_set() or not self.q.empty():
            try:
                item = self.q.get(timeout=0.5)
            except Exception:
                continue
            write_header = False
            if first and not os.path.exists(self.path):
                write_header = True
                first = False
            with open(self.path, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                if write_header:
                    writer.writeheader()
                writer.writerow(item)
            self.q.task_done()

    def close(self):
        self._stop.set()
        self.thread.join(timeout=2)
