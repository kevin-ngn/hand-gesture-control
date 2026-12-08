"""Signs made against your face:

    🤫 finger on lips      index finger held up across your lips  -> mute / unmute sound
    ✋ hand over mouth     flat hand covering your mouth          -> mute / unmute microphone

To know where your mouth is, a small face detector (OpenCV YuNet, the same model the
identification boxes use) runs every couple of frames. While your hand covers your
mouth the face often can't be seen, so the last mouth position is remembered briefly.

Each sign has to be held for a moment (hold_s) and fires once; take your hand away
before it can fire again.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from gestures import INDEX_MCP, INDEX_PIP, INDEX_TIP, WRIST, fingers_extended

FINGER_ON_LIPS = "finger_on_lips"
HAND_OVER_MOUTH = "hand_over_mouth"


@dataclass
class Mouth:
    x: float  # centre of the mouth, as a fraction of frame width
    y: float  # ... and of frame height
    face_w: float  # face width, as a fraction of frame width
    seen_at: float


class MouthFinder:
    """Finds the mouth of the biggest face with YuNet. Cheap: runs on the small tracking image."""

    def __init__(self, every_n_frames: int = 2, memory_s: float = 1.5):
        import cv2

        from detectors import FACE_DET, _download

        self._cv2 = cv2
        self._net = cv2.FaceDetectorYN.create(str(_download(*FACE_DET)), "", (320, 320), 0.6, 0.3, 5)
        self._size = None
        self.every = every_n_frames
        self.memory_s = memory_s
        self._n = 0
        self.mouth: Mouth | None = None

    def update(self, small_bgr, now: float | None = None) -> Mouth | None:
        now = time.monotonic() if now is None else now
        self._n += 1
        if self._n % self.every == 0:
            h, w = small_bgr.shape[:2]
            if self._size != (w, h):
                self._net.setInputSize((w, h))
                self._size = (w, h)
            _, faces = self._net.detect(small_bgr)
            if faces is not None and len(faces):
                f = max(faces, key=lambda r: r[2] * r[3])
                # Row: x, y, w, h, right eye, left eye, nose, right mouth corner, left mouth corner, score
                mx, my = (f[10] + f[12]) / 2, (f[11] + f[13]) / 2
                self.mouth = Mouth(mx / w, my / h, f[2] / w, now)
        if self.mouth and now - self.mouth.seen_at > self.memory_s:
            self.mouth = None
        return self.mouth


def _point_segment_dist(p, a, b) -> float:
    ax, ay = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / max(ax * ax + ay * ay, 1e-12)
    t = min(max(t, 0.0), 1.0)
    return math.hypot(p[0] - (a[0] + t * ax), p[1] - (a[1] + t * ay))


def _inside(p, poly) -> bool:
    """Point-in-polygon (ray casting)."""
    x, y = p
    inside = False
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[i - 1]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _hull(points):
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def face_sign(lms, mouth: Mouth | None, aspect: float = 16 / 9) -> str | None:
    """Which face sign (if any) this hand is making right now.

    Positions are compared in units of frame height (x is stretched by `aspect`),
    and distances are measured in face widths so it works near or far from the camera.
    """
    if lms is None or mouth is None:
        return None

    def P(i):
        return lms[i].x * aspect, lms[i].y

    m = (mouth.x * aspect, mouth.y)
    face = max(mouth.face_w * aspect, 1e-6)
    # The hand must be about as close to the camera as the face (not far in front of it).
    hand_len = math.dist(P(WRIST), P(9)) / face  # wrist -> middle knuckle, in face widths
    if not 0.35 < hand_len < 1.6:
        return None
    ext = fingers_extended(lms)

    # 🤫 index up, other fingers curled, the finger crossing the lips.
    if ext["index"] and not (ext["middle"] or ext["ring"] or ext["pinky"]):
        tip, pip_, mcp = P(INDEX_TIP), P(INDEX_PIP), P(INDEX_MCP)
        upright = tip[1] < mcp[1] and abs(tip[1] - mcp[1]) > abs(tip[0] - mcp[0])
        if upright and _point_segment_dist(m, mcp, tip) < 0.3 * face and tip[1] < m[1] + 0.1 * face:
            return FINGER_ON_LIPS
        return None

    # ✋ at least three fingers out, and the hand's outline covers the mouth.
    if sum(ext[f] for f in ("index", "middle", "ring", "pinky")) >= 3:
        if _inside(m, _hull([P(i) for i in range(21)])):
            return HAND_OVER_MOUTH
    return None


def near_face(lms, mouth: Mouth | None, aspect: float = 16 / 9, radius_faces: float = 2.0) -> bool:
    """Hand is up by the face: used to pause palm swipes while you reach for a face sign."""
    if lms is None or mouth is None:
        return False
    cx = float(np.mean([lms[i].x for i in (0, 5, 9, 13, 17)])) * aspect
    cy = float(np.mean([lms[i].y for i in (0, 5, 9, 13, 17)]))
    return math.dist((cx, cy), (mouth.x * aspect, mouth.y)) < radius_faces * mouth.face_w * aspect


class FaceSignDetector:
    """Hold a face sign for `hold_s` to fire it once; let go to re-arm."""

    def __init__(self, hold_s: float = 0.4, release_s: float = 0.3):
        self.hold_s = hold_s
        self.release_s = release_s
        self.current: str | None = None  # sign being made right now
        self._since = 0.0
        self._last_seen = -1.0
        self._fired = False

    @property
    def progress(self) -> float:
        """0..1 while holding a sign, for the on-screen hint."""
        if self.current is None or self._fired:
            return 0.0
        return min((time.monotonic() - self._since) / self.hold_s, 1.0)

    def update(self, sign: str | None, now: float | None = None) -> str | None:
        now = time.monotonic() if now is None else now
        if sign is None:
            if self.current is not None and now - self._last_seen > self.release_s:
                self.current, self._fired = None, False
            return None
        if sign != self.current:
            self.current, self._since, self._fired = sign, now, False
        self._last_seen = now
        if not self._fired and now - self._since >= self.hold_s:
            self._fired = True
            return sign
        return None
