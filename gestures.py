"""Gesture classification from MediaPipe's 21 hand landmarks.

Landmark indices (MediaPipe convention):
    0 wrist
    1-4  thumb  (CMC, MCP, IP, TIP)
    5-8  index  (MCP, PIP, DIP, TIP)
    9-12 middle
    13-16 ring
    17-20 pinky

All coordinates are normalized (0..1) image coordinates, y grows downward.
Everything here is pure math so it can be unit-tested without a camera.
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Sequence

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

GESTURES = [
    "open_palm",
    "fist",
    "point",
    "gun",
    "peace",
    "three",
    "four",
    "thumbs_up",
    "thumbs_down",
    "rock",
    "call_me",
    "pinch",
]


def _xy(lm) -> tuple[float, float]:
    # Accept MediaPipe landmark objects or plain (x, y[, z]) tuples.
    if hasattr(lm, "x"):
        return lm.x, lm.y
    return lm[0], lm[1]


def _dist(a, b) -> float:
    ax, ay = _xy(a)
    bx, by = _xy(b)
    return math.hypot(ax - bx, ay - by)


def _angle(a, b, c) -> float:
    """Angle at joint b in degrees (180 = perfectly straight)."""
    ax, ay = _xy(a)
    bx, by = _xy(b)
    cx, cy = _xy(c)
    v1, v2 = (ax - bx, ay - by), (cx - bx, cy - by)
    n = math.hypot(*v1) * math.hypot(*v2)
    if n == 0:
        return 180.0
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / n
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def hand_size(lms: Sequence) -> float:
    """Wrist -> middle-finger MCP distance; used to make thresholds scale-free."""
    return max(_dist(lms[WRIST], lms[MIDDLE_MCP]), 1e-6)


def fingers_extended(lms: Sequence) -> dict[str, bool]:
    """Which fingers are straightened out. Works for either hand and any rotation."""
    wrist = lms[WRIST]

    def finger_up(pip: int, tip: int) -> bool:
        # A straight finger's tip is farther from the wrist than its PIP joint.
        return _dist(lms[tip], wrist) > _dist(lms[pip], wrist) * 1.15

    # Thumb: extended when it is fairly straight (MCP and IP joints not bent much)
    # and its tip is clear of the index knuckle (a tucked thumb rests against it).
    straightness = _angle(lms[THUMB_CMC], lms[THUMB_MCP], lms[THUMB_IP]) + _angle(
        lms[THUMB_MCP], lms[THUMB_IP], lms[THUMB_TIP]
    )
    thumb_up = (
        straightness > 290
        and _dist(lms[THUMB_TIP], lms[INDEX_MCP]) > hand_size(lms) * 0.25
    )

    return {
        "thumb": thumb_up,
        "index": finger_up(INDEX_PIP, INDEX_TIP),
        "middle": finger_up(MIDDLE_PIP, MIDDLE_TIP),
        "ring": finger_up(RING_PIP, RING_TIP),
        "pinky": finger_up(PINKY_PIP, PINKY_TIP),
    }


def pinch_ratio(lms: Sequence) -> float:
    """Thumb-tip to index-tip distance relative to hand size (small = pinching)."""
    return _dist(lms[THUMB_TIP], lms[INDEX_TIP]) / hand_size(lms)


def _xyz(lm) -> tuple[float, float, float]:
    if hasattr(lm, "x"):
        return lm.x, lm.y, getattr(lm, "z", 0.0) or 0.0
    return lm[0], lm[1], (lm[2] if len(lm) > 2 else 0.0)


FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
_FINGERS = ((INDEX_MCP, INDEX_TIP), (MIDDLE_MCP, MIDDLE_TIP), (13, RING_TIP), (PINKY_MCP, PINKY_TIP))


def full_pinch_ratio(lms: Sequence) -> float:
    """All five fingertips bunched together (a "beak"): distance from the thumb tip to
    the farthest fingertip, relative to hand size. Small = pinching. Uses depth too, so it works pointing at the camera.

    A fist also brings the tips together, but curled into the palm; that returns
    infinity (fingertips must reach well out from their knuckles).
    """
    pts = [_xyz(lm) for lm in lms]
    size = max(math.dist(pts[WRIST], pts[MIDDLE_MCP]), 1e-6)
    reach = sum(math.dist(pts[tip], pts[mcp]) for mcp, tip in _FINGERS) / len(_FINGERS) / size
    if reach < 0.5:
        return math.inf
    # The thumb meets every finger: the farthest fingertip from the thumb tip decides.
    thumb = pts[THUMB_TIP]
    return max(math.dist(pts[i], thumb) for i in FINGERTIPS[1:]) / size


def pinch_point(lms: Sequence) -> tuple[float, float]:
    """Centre of the five fingertips (where a full pinch is)."""
    return (sum(lms[i].x for i in FINGERTIPS) / 5, sum(lms[i].y for i in FINGERTIPS) / 5)


def classify(lms: Sequence, pinch_threshold: float = 0.3) -> str | None:
    """Return a gesture name from GESTURES, or None if nothing matches."""
    size = hand_size(lms)
    f = fingers_extended(lms)
    t, i, m, r, p = f["thumb"], f["index"], f["middle"], f["ring"], f["pinky"]

    # Pinch: thumb and index tips touching, index not curled into a fist.
    if (
        pinch_ratio(lms) < pinch_threshold
        and _dist(lms[INDEX_TIP], lms[WRIST]) > size * 1.0
    ):
        return "pinch"

    fingers = (i, m, r, p)
    if all(fingers):
        return "open_palm" if t else "four"
    if not any(fingers):
        if t:
            # Thumb clearly above or below the knuckles decides up/down.
            dy = _xy(lms[THUMB_TIP])[1] - _xy(lms[INDEX_MCP])[1]
            if dy < -size * 0.3:
                return "thumbs_up"
            if dy > size * 0.3:
                return "thumbs_down"
        return "fist"
    if fingers == (True, False, False, False):
        return "gun" if t else "point"  # gun = "L" shape: thumb + index
    if fingers == (True, True, False, False):
        return "peace"
    if fingers == (True, True, True, False):
        return "three"
    if fingers == (True, False, False, True):
        return "rock"
    if fingers == (False, False, False, True) and t:
        return "call_me"
    return None


class SwipeDetector:
    """Detects fast horizontal/vertical movement.

    Distance is measured from the far end of any wind-up: for a right swipe, from the
    left-most point in the recent window, so a small backswing doesn't eat the swipe.
    `progress` holds how far the current movement is toward a swipe (1.0 = fires).
    """

    def __init__(self, min_distance: float = 0.25, window_s: float = 0.4, min_points: int = 3,
                 dominance: float = 1.3):
        self.min_distance = min_distance
        self.window_s = window_s
        self.min_points = min_points
        self.dominance = dominance  # main axis must beat the other axis by this factor
        self.history: deque[tuple[float, float, float]] = deque()
        self.progress: dict[str, float] = {}

    def reset(self) -> None:
        self.history.clear()
        self.progress = {}

    def update(self, x: float, y: float, now: float | None = None) -> str | None:
        now = time.monotonic() if now is None else now
        self.history.append((now, x, y))
        while self.history and now - self.history[0][0] > self.window_s:
            self.history.popleft()
        if len(self.history) < self.min_points:
            self.progress = {}
            return None

        pts = list(self.history)
        # Start of each candidate swipe = the extreme point opposite to its direction.
        starts = {
            "swipe_right": min(pts, key=lambda p: p[1]),
            "swipe_left": max(pts, key=lambda p: p[1]),
            "swipe_down": min(pts, key=lambda p: p[2]),
            "swipe_up": max(pts, key=lambda p: p[2]),
        }
        best, best_amount = None, 0.0
        self.progress = {}
        for direction, (_, x0, y0) in starts.items():
            dx, dy = x - x0, y - y0
            horizontal = direction in ("swipe_right", "swipe_left")
            main, other = (abs(dx), abs(dy)) if horizontal else (abs(dy), abs(dx))
            amount = main / self.min_distance
            self.progress[direction] = amount if main > other * self.dominance else 0.0
            if amount >= 1.0 and main > other * self.dominance and amount > best_amount:
                best, best_amount = direction, amount
        if best:
            self.reset()
        return best


class GestureStabilizer:
    """Fires a gesture once it has been held for N frames, then waits out a cooldown.

    Prevents flicker between gestures from triggering actions repeatedly.
    """

    def __init__(self, hold_frames: int = 6, cooldown_s: float = 1.0):
        self.hold_frames = hold_frames
        self.cooldown_s = cooldown_s
        self._current: str | None = None
        self._count = 0
        self._fired_current = False
        self._last_fire = -math.inf

    def update(self, gesture: str | None, now: float | None = None) -> str | None:
        now = time.monotonic() if now is None else now
        if gesture != self._current:
            self._current = gesture
            self._count = 0
            self._fired_current = False
        self._count += 1
        if (
            gesture is not None
            and not self._fired_current
            and self._count >= self.hold_frames
            and now - self._last_fire >= self.cooldown_s
        ):
            self._fired_current = True  # one action per hold; release to repeat
            self._last_fire = now
            return gesture
        return None

    def block_until_change(self, gesture: str | None) -> None:
        """Treat `gesture` as already fired: it must be released before it can fire."""
        self._current = gesture
        self._count = 0
        self._fired_current = True

    def in_cooldown(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        return now - self._last_fire < self.cooldown_s

    def mark_fired(self, now: float | None = None) -> None:
        """Start the cooldown for an event fired outside update() (e.g. a swipe)."""
        self._last_fire = time.monotonic() if now is None else now
