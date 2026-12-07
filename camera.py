"""Fast webcam capture.

- Reads the camera on its own thread, so a new frame is always waiting when the
  tracker finishes the previous one (no time lost waiting on the camera).
- Asks for MJPG at 60 fps: many webcams only reach 60 fps (or even 30 at 720p)
  in MJPG, which OpenCV doesn't request by default on Windows.
- Measures the real frame rate the camera delivers.
"""

from __future__ import annotations

import sys
import threading
import time

import cv2


def raise_process_priority() -> str:
    """Ask the OS to give this app's process more CPU time than normal apps."""
    try:
        if sys.platform == "win32":
            import ctypes

            HIGH_PRIORITY_CLASS = 0x00000080
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.kernel32.SetPriorityClass(handle, HIGH_PRIORITY_CLASS):
                return "process priority: high"
            return "process priority: unchanged (not allowed)"
        import os

        os.nice(-5)  # needs extra permissions on Linux/macOS; fine if it fails
        return "process priority: raised"
    except Exception:
        return "process priority: unchanged (not allowed)"


class CameraStream:
    def __init__(self, index=0, width=1280, height=720, fps=60, mjpg=True):
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():  # fall back to the default backend
            self.cap = cv2.VideoCapture(index)
        if mjpg:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always hand out the newest frame
        except Exception:
            pass

        self.fps = 0.0  # measured camera frame rate
        self._frame = None
        self._seq = 0
        self._ok = True
        self._lock = threading.Condition()
        self._running = False
        self._thread: threading.Thread | None = None

    def isOpened(self) -> bool:
        return self.cap.isOpened()

    @property
    def size(self) -> tuple[int, int]:
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def start(self) -> "CameraStream":
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        last = time.monotonic()
        while self._running:
            ok, frame = self.cap.read()
            now = time.monotonic()
            with self._lock:
                self._ok = ok
                if ok:
                    self._frame = frame
                    self._seq += 1
                    dt = now - last
                    if dt > 0:
                        self.fps = self.fps * 0.9 + (1 / dt) * 0.1 if self.fps else 1 / dt
                last = now
                self._lock.notify_all()
            if not ok:
                break

    def read(self, last_seq: int = 0, timeout: float = 2.0):
        """Wait for a frame newer than `last_seq`. Returns (ok, frame, seq)."""
        with self._lock:
            end = time.monotonic() + timeout
            while self._ok and self._seq <= last_seq:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    return False, None, last_seq
                self._lock.wait(remaining)
            if self._frame is None or self._seq <= last_seq:  # camera stopped
                return False, None, last_seq
            return True, self._frame, self._seq

    def release(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.cap.release()


def detection_image(frame, max_width: int = 640):
    """Scaled-down copy for the hand model (it works at ~224 px internally anyway)."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
