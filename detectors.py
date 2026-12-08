"""Identification boxes: objects (phone, earrings) and faces (admin vs others).

Runs in a background thread so hand tracking stays at full speed; boxes update a few
times per second.

- Objects: an open-vocabulary YOLOE model exported to ONNX with the class names baked
  in (detectors/objects_yoloe.onnx). Runs with OpenCV only. To change what it looks
  for, rebuild it with tools/build_object_model.py.
- Faces: OpenCV's YuNet face detector + SFace face recognition (downloaded on first
  use). Register your face once ("enroll") and it gets labelled ADMIN; everyone else
  is "person". Your face data stays on this PC in models/admin_face.npy.
  This is for labelling only, not a security check.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
OBJECT_MODEL = HERE / "detectors" / "objects_yoloe.onnx"
OBJECT_INFO = HERE / "detectors" / "objects_yoloe.json"
ADMIN_FILE = MODELS / "admin_face.npy"

_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
FACE_DET = (MODELS / "face_detection_yunet_2023mar.onnx",
            f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx")
FACE_REC = (MODELS / "face_recognition_sface_2021dec.onnx",
            f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx")

# BGR colours per label
COLOURS = {
    "hand": (255, 150, 40),
    "cell phone": (200, 80, 200),
    "earring": (0, 215, 255),
    "ADMIN": (40, 40, 255),
    "person": (180, 180, 180),
}


def _download(path: Path, url: str) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {path.name} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path


class ObjectDetector:
    # Small things score lower, so they get a lower bar. Keys are model class names.
    DEFAULT_CONF = {"cell phone": 0.35, "earring": 0.25, "stud earring": 0.25}
    # Classes the model file still knows but that are switched off.
    DEFAULT_IGNORE = {"necklace"}

    def __init__(self, path: Path = OBJECT_MODEL, conf: float = 0.3, per_class_conf: dict | None = None,
                 ignore: set[str] | None = None):
        info = json.loads(OBJECT_INFO.read_text(encoding="utf-8"))
        self.names: list[str] = info["names"]
        self.display: dict[str, str] = info.get("display", {})  # e.g. "stud earring" -> "earring"
        self.size: int = info.get("imgsz", 640)
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.conf = conf
        self.per_class_conf = {**self.DEFAULT_CONF, **(per_class_conf or {})}
        self._out = self.net.getUnconnectedOutLayersNames()
        ignore = self.DEFAULT_IGNORE if ignore is None else ignore
        self._use = np.array([n not in ignore for n in self.names])

    def detect(self, frame, only: set[str] | None = None, offset=(0, 0)):
        """Returns [(label, score, (x1, y1, x2, y2))]. `only` limits to these display labels;
        `offset` shifts boxes (when `frame` is a crop of a bigger image)."""
        h, w = frame.shape[:2]
        s = self.size
        scale = min(s / w, s / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        px, py = (s - nw) // 2, (s - nh) // 2
        canvas = np.full((s, s, 3), 114, np.uint8)  # letterbox like the model was trained
        canvas[py:py + nh, px:px + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        self.net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255.0, (s, s), swapRB=True))
        out = self.net.forward(self._out)[0][0]  # (4 + classes [+ mask coefs], anchors)

        nc = len(self.names)
        boxes, scores = out[:4].T, out[4:4 + nc].T * self._use  # switched-off classes score 0
        cls = scores.argmax(1)
        best = scores[np.arange(len(cls)), cls]
        thr = np.array([self.per_class_conf.get(n, self.conf) for n in self.names])
        keep = best >= thr[cls]
        labels = np.array([self.display.get(n, n) for n in self.names])[cls]

        results = []
        for lab in set(labels[keep]):
            if only is not None and lab not in only:
                continue
            idx = np.where(keep & (labels == lab))[0]  # NMS per shown label merges synonyms
            b = boxes[idx]
            xywh = np.stack([(b[:, 0] - b[:, 2] / 2 - px) / scale, (b[:, 1] - b[:, 3] / 2 - py) / scale,
                             b[:, 2] / scale, b[:, 3] / scale], 1)
            for k in np.array(cv2.dnn.NMSBoxes(xywh.tolist(), best[idx].tolist(), 0.0, 0.45)).flatten():
                x, y, bw, bh = xywh[k]
                x1, y1 = max(int(x), 0) + offset[0], max(int(y), 0) + offset[1]
                x2, y2 = min(int(x + bw), w - 1) + offset[0], min(int(y + bh), h - 1) + offset[1]
                results.append((str(lab), float(best[idx][k]), (x1, y1, x2, y2)))
        return results


def jewelry_region(face_box, frame_shape):
    """Area around a face where earrings would be (ears, a little below the jaw)."""
    x1, y1, x2, y2 = face_box
    w, h = x2 - x1, y2 - y1
    H, W = frame_shape[:2]
    return (max(x1 - int(w * 0.7), 0), max(y1 - int(h * 0.3), 0),
            min(x2 + int(w * 0.7), W), min(y2 + int(h * 0.6), H))


class FaceIdentifier:
    MATCH = 0.40  # cosine similarity needed to count as admin (OpenCV suggests 0.363)

    def __init__(self):
        self.det = cv2.FaceDetectorYN.create(str(_download(*FACE_DET)), "", (320, 320), 0.8, 0.3, 50)
        self.rec = cv2.FaceRecognizerSF.create(str(_download(*FACE_REC)), "")
        self.admin = np.load(ADMIN_FILE) if ADMIN_FILE.exists() else np.zeros((0, 128), np.float32)
        self._lock = threading.Lock()

    @property
    def has_admin(self) -> bool:
        return len(self.admin) > 0

    def _faces(self, frame):
        h, w = frame.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(frame)
        return [] if faces is None else list(faces)

    def _feature(self, frame, face) -> np.ndarray:
        feat = self.rec.feature(self.rec.alignCrop(frame, face)).flatten()
        return feat / (np.linalg.norm(feat) + 1e-9)

    def detect(self, frame) -> list[tuple[str, float, tuple[int, int, int, int]]]:
        results = []
        with self._lock:
            admin = self.admin
        for f in self._faces(frame):
            x, y, bw, bh = f[:4].astype(int)
            label, score = "person", float(f[14])
            if len(admin):
                sim = float((admin @ self._feature(frame, f)).max())
                if sim >= self.MATCH:
                    label, score = "ADMIN", sim
            results.append((label, score, (x, y, x + bw, y + bh)))
        return results

    def enroll(self, frame, session: list | None = None) -> str:
        """Add the face in the frame as an admin sample.

        Only accepts a frame with exactly one face, and the face must match the samples
        already taken in this session (and the saved admin, if any), so nobody else can
        be registered by walking into view. Returns "ok", "no face", "several faces" or
        "different person".
        """
        faces = self._faces(frame)
        if not faces:
            return "no face"
        if len(faces) > 1:
            return "several faces"
        feat = self._feature(frame, faces[0]).astype(np.float32)
        with self._lock:
            reference = list(session or []) or list(self.admin)
            if reference and float((np.stack(reference) @ feat).max()) < self.MATCH:
                return "different person"
            if session is not None:
                session.append(feat)
            self.admin = np.concatenate([self.admin, feat[None, :]])[-20:]
            ADMIN_FILE.parent.mkdir(parents=True, exist_ok=True)
            np.save(ADMIN_FILE, self.admin)
        return "ok"

    def forget(self) -> None:
        with self._lock:
            self.admin = np.zeros((0, 128), np.float32)
        ADMIN_FILE.unlink(missing_ok=True)


class DetectionWorker:
    """Runs face + object detection on the newest frame in a background thread."""

    def __init__(self, objects: bool = True, faces: bool = True):
        self.objects = ObjectDetector() if objects else None
        self.faces = FaceIdentifier() if faces else None
        self._results: dict[str, tuple[float, list]] = {}
        self.objects_on = True  # phone / earring search; faces always run (admin check)
        self.min_interval = 0.1  # don't spin faster than this: leave CPU for hand tracking
        self.rate = 0.0  # detections per second
        self._frame = None
        self._enroll = 0
        self._session: list = []
        self.last_enroll_msg = ""
        self._cv = threading.Condition()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, frame) -> None:
        with self._cv:
            self._frame = frame
            self._cv.notify()

    def enroll(self, samples: int = 5) -> None:
        """Collect admin face samples from the next few frames."""
        self._session = []
        self._enroll = samples
        self.last_enroll_msg = "look at the camera..."

    def _loop(self) -> None:
        last = time.monotonic()
        cycle = 0
        while self._running:
            with self._cv:
                while self._frame is None and self._running:
                    self._cv.wait(0.5)
                frame, self._frame = self._frame, None
            if frame is None:
                continue
            started = time.monotonic()
            try:
                faces = []
                if self.faces:
                    if self._enroll > 0:
                        status = self.faces.enroll(frame, self._session)
                        if status == "ok":
                            self._enroll -= 1
                            self.last_enroll_msg = (
                                "admin face saved" if self._enroll == 0 else f"capturing... {self._enroll} left"
                            )
                        elif status == "several faces":
                            self.last_enroll_msg = "only ADMIN should be in view"
                        elif status == "different person":
                            self.last_enroll_msg = "different face - press x first to replace admin"
                            self._enroll = 0
                    faces = self.faces.detect(frame)
                    self._store("faces", faces)
                if self.objects and self.objects_on:
                    if cycle % 2 == 0 or not faces:
                        # Whole picture: phones.
                        self._store("objects", self.objects.detect(frame, only={"cell phone"}))
                    else:
                        # Zoom in around each face: earrings are tiny in the full frame.
                        found = []
                        for _, _, box in faces[:2]:
                            x1, y1, x2, y2 = jewelry_region(box, frame.shape)
                            crop = frame[y1:y2, x1:x2]
                            if crop.size:
                                found += self.objects.detect(crop, only={"earring"}, offset=(x1, y1))
                        self._store("jewelry", found)
                cycle += 1
            except Exception as e:  # never kill the viewer because of a detector hiccup
                print("detector error:", e)
            spare = self.min_interval - (time.monotonic() - started)
            if spare > 0:
                time.sleep(spare)
            now = time.monotonic()
            if now > last:
                self.rate = self.rate * 0.8 + (1 / (now - last)) * 0.2 if self.rate else 1 / (now - last)
            last = now

    def _store(self, kind: str, res) -> None:
        self._results[kind] = (time.monotonic(), res)

    def latest(self, kind: str) -> tuple[float, list] | None:
        """(time, results) of the newest pass of one kind ("faces", "objects", "jewelry")."""
        return self._results.get(kind)

    def fresh_results(self, max_age: float | None = None):
        """Recent results only: stale boxes would point at where things *were*.
        The age limit stretches on slow PCs (it covers two detector passes)."""
        if max_age is None:
            max_age = max(1.2, 2.5 / self.rate) if self.rate else 3.0
        now = time.monotonic()
        out = []
        for t, res in list(self._results.values()):
            if now - t <= max_age:
                out += res
        return out

    def stop(self) -> None:
        self._running = False
        with self._cv:
            self._cv.notify()
        self._thread.join(timeout=2)


class AdminGate:
    """Only the registered admin may give commands.

    The admin's face has to have been recognised in the last `memory_s` seconds (a hand
    over your mouth can hide your face for a moment). When other people are in view,
    only hands closest to the admin's face count, so someone else's hand can't
    take over.
    """

    def __init__(self, memory_s: float = 3.0, max_age_s: float = 1.5):
        self.memory_s = memory_s
        self.max_age_s = max_age_s
        self._admin_seen = -1e9
        self._faces: list = []  # faces from the last pass that recognised the admin

    def update(self, worker, hands, w: int, h: int, now: float | None = None):
        """Returns (hands allowed to give commands, reason when locked or None)."""
        now = time.monotonic() if now is None else now
        if worker is None or worker.faces is None:
            return [], "face check unavailable"
        if not worker.faces.has_admin:
            return [], "no admin registered - press e"
        res = worker.latest("faces")
        if res is not None:
            t, faces = res
            if now - t <= self.max_age_s and any(f[0] == "ADMIN" for f in faces):
                self._admin_seen, self._faces = t, faces
        if now - self._admin_seen > self.memory_s:
            return [], "admin not in view"
        if len(self._faces) <= 1:
            return list(hands), None
        return [lms for lms in hands if self._owner(lms, w, h) == "ADMIN"], None

    def _owner(self, lms, w: int, h: int) -> str:
        """Label of the face this hand most likely belongs to (closest, in face widths)."""
        wx, wy = lms[0].x * w, lms[0].y * h
        best, best_d = "person", float("inf")
        for name, _, (x1, y1, x2, y2) in self._faces:
            fw = max(x2 - x1, 1)
            d = ((wx - (x1 + x2) / 2) ** 2 + (wy - (y1 + y2) / 2) ** 2) ** 0.5 / fw
            if d < best_d:
                best, best_d = name, d
        return best


def hand_box(lms, w: int, h: int, pad: float = 0.12) -> tuple[int, int, int, int]:
    xs = [p.x * w for p in lms]
    ys = [p.y * h for p in lms]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    return int(max(x1 - px, 0)), int(max(y1 - py, 0)), int(min(x2 + px, w - 1)), int(min(y2 + py, h - 1))


def draw_box(frame, label: str, box, score: float | None = None, colour_key: str | None = None) -> None:
    colour = COLOURS.get(colour_key or label, (255, 255, 255))
    x1, y1, x2, y2 = box
    thick = 4 if label == "ADMIN" else 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thick, cv2.LINE_AA)
    text = label if score is None else f"{label} {score:.0%}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    ty = y1 - 8 if y1 - th - 12 > 0 else y1 + th + 8
    cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 10, ty + 6), colour, -1)
    cv2.putText(frame, text, (x1 + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)


def set_window_on_top(name: str, on_top: bool) -> None:
    """Keep the OpenCV window above other windows (the "pin")."""
    try:
        cv2.setWindowProperty(name, cv2.WND_PROP_TOPMOST, 1 if on_top else 0)
    except Exception:
        pass
    import sys

    if sys.platform == "win32":  # belt and braces: also ask Windows directly
        try:
            import ctypes

            user32 = ctypes.windll.user32
            hwnd = user32.FindWindowW(None, name)
            if hwnd:
                HWND_TOPMOST, HWND_NOTOPMOST = -1, -2
                SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW = 0x2, 0x1, 0x40
                user32.SetWindowPos(hwnd, HWND_TOPMOST if on_top else HWND_NOTOPMOST, 0, 0, 0, 0,
                                    SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
        except Exception:
            pass
