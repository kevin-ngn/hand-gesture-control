"""Gesture controls that need more than "hold a pose": swipes, two-hand zoom,
the Alt-Tab toggle, smooth scrolling and the fist -> open hand sequence.

    two-finger swipe   ✌️ flick up/down -> scroll, left/right -> next/previous window
                       while Alt-Tab is open
    two-hand zoom      pinch thumb+index on BOTH hands, pull apart = zoom in,
                       push together = zoom out
    Alt-Tab toggle     3 fingers opens the switcher (Alt stays held), 3 fingers again
                       switches to the selected window
    fist -> open hand  e.g. toggle mute
"""

from __future__ import annotations

import math
import time

from gestures import (
    INDEX_MCP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_TIP,
    THUMB_TIP,
    SwipeDetector,
    pinch_ratio,
)

OPPOSITE = {
    "swipe_up": "swipe_down",
    "swipe_down": "swipe_up",
    "swipe_left": "swipe_right",
    "swipe_right": "swipe_left",
}


def _now(now):
    return time.monotonic() if now is None else now


class _Smooth:
    """Exponential moving average to take the jitter out of landmark positions."""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.value: float | None = None

    def __call__(self, x: float) -> float:
        self.value = x if self.value is None else self.value * self.alpha + x * (1 - self.alpha)
        return self.value


def knuckles(lms) -> tuple[float, float]:
    """Index/middle knuckle midpoint: tracks the hand without finger-flex wobble."""
    return (lms[INDEX_MCP].x + lms[MIDDLE_MCP].x) / 2, (lms[INDEX_MCP].y + lms[MIDDLE_MCP].y) / 2


def two_fingertips(lms) -> tuple[float, float]:
    """Index/middle fingertip midpoint: follows a flick, which is mostly a wrist turn
    that swings the fingertips a long way while the knuckles barely move."""
    return (lms[INDEX_TIP].x + lms[MIDDLE_TIP].x) / 2, (lms[INDEX_TIP].y + lms[MIDDLE_TIP].y) / 2


def wrist(lms) -> tuple[float, float]:
    return lms[0].x, lms[0].y


class SwipeTracker:
    """Detects swipes while the hand holds one of `gestures`.

    - Distances are in **hand lengths** (wrist to middle knuckle), with the image's
      aspect ratio corrected, so left/right needs the same movement as up/down and it
      doesn't matter how close you sit to the camera.
    - Built to survive fast flicks: once the pose is seen, keeps following the hand for
      `grace_s` seconds even if the pose is misread or the hand briefly vanishes.
    - Ignores the "return stroke": after a swipe, the opposite direction is blocked for
      a moment so bringing your hand back doesn't trigger the reverse command.
    """

    def __init__(
        self,
        gestures,
        point_fn=two_fingertips,
        min_hand_lengths=0.6,
        window_s=0.6,
        grace_s=0.35,
        repeat_gap_s=0.3,
        opposite_gap_s=0.8,
    ):
        self.gestures = set(gestures)
        self.point_fn = point_fn
        self.min_hand_lengths = min_hand_lengths
        self.detector = SwipeDetector(min_hand_lengths, window_s, min_points=2)
        self.grace_s = grace_s
        self.repeat_gap_s = repeat_gap_s
        self.opposite_gap_s = opposite_gap_s
        self._armed_until = -1.0
        self._suppressed_until = -1.0
        self._last: tuple[str, float] | None = None
        self._hand = _Smooth(0.7)

    @property
    def armed(self) -> bool:
        return bool(self.detector.history)

    @property
    def progress(self) -> dict[str, float]:
        return self.detector.progress

    def reset(self) -> None:
        self.detector.reset()
        self._armed_until = -1.0

    def suppress(self, seconds: float, now=None) -> None:
        """Ignore this tracker for a moment (e.g. another swipe type just fired)."""
        self._suppressed_until = _now(now) + seconds
        self.reset()

    def update(self, lms, gesture, now=None, aspect: float = 1.0) -> str | None:
        now = _now(now)
        if now < self._suppressed_until:
            return None
        if lms is not None and gesture in self.gestures:
            self._armed_until = now + self.grace_s
        elif now > self._armed_until:
            self.detector.reset()  # pose gone for too long
            return None
        if lms is None:
            return None  # hand blurred away: keep history, wait for it to come back

        # Positions in aspect-corrected units (frame heights), so left/right and
        # up/down are measured alike. The *threshold* scales with the hand's length;
        # positions are never divided by it (that would turn size jitter into motion).
        w, m = lms[0], lms[MIDDLE_MCP]
        size = self._hand(max(math.hypot((w.x - m.x) * aspect, w.y - m.y), 1e-3))
        self.detector.min_distance = self.min_hand_lengths * size
        x, y = self.point_fn(lms)
        s = self.detector.update(x * aspect, y, now)
        if s is None:
            return None
        if self._last is not None:
            last_dir, last_t = self._last
            if now - last_t < self.repeat_gap_s:
                return None
            if s == OPPOSITE[last_dir] and now - last_t < self.opposite_gap_s:
                return None
        self._last = (s, now)
        return s


class SmoothScroller:
    """Turns a "scroll N notches" request into a short glide over several frames."""

    def __init__(self, drain: float = 0.35):
        self.drain = drain
        self.pending = 0.0

    def add(self, notches: float) -> None:
        self.pending += notches

    def update(self, runner) -> None:
        if abs(self.pending) < 0.05:
            self.pending = 0.0
            return
        step = self.pending * self.drain
        if abs(step) < 0.3:  # finish the tail promptly
            step = math.copysign(min(0.3, abs(self.pending)), self.pending)
        runner.scroll_notches(step)
        self.pending -= step


class TwoHandZoom:
    """Both hands pinching: the distance between the pinches drives Ctrl+wheel zoom."""

    def __init__(self, step=0.08, enter_ratio=0.3, keep_ratio=0.5, hold_frames=3, release_frames=4):
        self.step = step  # change in hand distance (frame heights) per zoom step
        self.enter_ratio = enter_ratio
        self.keep_ratio = keep_ratio  # looser while zooming so it doesn't drop out
        self.hold_frames = hold_frames
        self.release_frames = release_frames
        self.active = False
        self.level = 0
        self._count = 0
        self._misses = 0

    @staticmethod
    def _pinch_point(lms, aspect):
        x = (lms[THUMB_TIP].x + lms[INDEX_TIP].x) / 2 * aspect
        y = (lms[THUMB_TIP].y + lms[INDEX_TIP].y) / 2
        return x, y

    def _distance(self, hands, aspect) -> float | None:
        thr = self.keep_ratio if self.active else self.enter_ratio
        pinching = [h for h in hands if pinch_ratio(h) < thr]
        if len(pinching) < 2:
            return None
        (ax, ay), (bx, by) = (self._pinch_point(h, aspect) for h in pinching[:2])
        return math.hypot(ax - bx, ay - by)

    def update(self, hands, runner, aspect=16 / 9) -> tuple[bool, str | None]:
        """Returns (active, event) where event is "start" / "stop" when that happens."""
        d = self._distance(hands, aspect)
        if not self.active:
            if d is None:
                self._count = 0
                return False, None
            self._count += 1
            if self._count < self.hold_frames:
                return False, None
            self.active, self._misses, self.level = True, 0, 0
            self._smooth = _Smooth(0.5)
            self._anchor = self._smooth(d)
            return True, "start"

        if d is None:
            self._misses += 1
            if self._misses >= self.release_frames:
                self.active, self._count = False, 0
                return True, "stop"
            return True, None

        self._misses = 0
        r = self._smooth(d)
        while r - self._anchor >= self.step:
            runner.ctrl_scroll(+1)
            self._anchor += self.step
            self.level += 1
        while self._anchor - r >= self.step:
            runner.ctrl_scroll(-1)
            self._anchor -= self.step
            self.level -= 1
        return True, None


class AltTabToggle:
    """Opens the Alt-Tab switcher and keeps Alt held until toggled again."""

    def __init__(self, auto_close_s: float = 3.0):
        self.auto_close_s = auto_close_s
        self.is_open = False
        self.position = 0
        self._last_hand = 0.0

    def toggle(self, runner, now=None) -> str:
        if self.is_open:
            self.close(runner)
            return "alt-tab: switched"
        runner.key_down("alt")
        runner.press("tab")
        self.is_open, self.position = True, 1
        self._last_hand = _now(now)
        return "alt-tab: opened"

    def move(self, direction: int, runner) -> None:
        if direction > 0:
            runner.press("tab")
        else:
            runner.hotkey("shift", "tab")
        self.position += direction

    def close(self, runner) -> None:
        if self.is_open:
            self.is_open = False
            runner.key_up("alt")

    def update(self, hand_present: bool, runner, now=None) -> str | None:
        """Safety: if your hand disappears for a while, let go of Alt (selects the window)."""
        now = _now(now)
        if hand_present:
            self._last_hand = now
        elif self.is_open and now - self._last_hand > self.auto_close_s:
            self.close(runner)
            return "alt-tab: closed (hand left)"
        return None


class FistThenOpen:
    """Fires when a fist is followed quickly by an open hand."""

    def __init__(self, min_fist_frames=3, min_open_frames=3, max_gap_s=1.0):
        self.min_fist_frames = min_fist_frames
        self.min_open_frames = min_open_frames
        self.max_gap_s = max_gap_s
        self._fist_run = 0
        self._open_run = 0
        self._fist_seen_at: float | None = None

    def update(self, gesture, now=None) -> bool:
        now = _now(now)
        if gesture == "fist":
            self._fist_run += 1
            if self._fist_run >= self.min_fist_frames:
                self._fist_seen_at = now
        else:
            self._fist_run = 0
        self._open_run = self._open_run + 1 if gesture == "open_palm" else 0
        if (
            self._open_run == self.min_open_frames
            and self._fist_seen_at is not None
            and now - self._fist_seen_at <= self.max_gap_s
        ):
            self._fist_seen_at = None
            return True
        return False


class PinchVolume:
    """One hand pinching (thumb + index) acts as a volume slider: move up = louder."""

    def __init__(self, step=0.035, enter_ratio=0.3, keep_ratio=0.5, hold_frames=5, release_frames=4,
                 presses_per_step=5):
        self.step = step  # vertical movement (frame heights) per volume step
        self.presses_per_step = presses_per_step  # each Windows volume key press is ~2%
        self.enter_ratio = enter_ratio
        self.keep_ratio = keep_ratio
        self.hold_frames = hold_frames
        self.release_frames = release_frames
        self.active = False
        self.level = 0
        self._count = 0
        self._misses = 0

    @staticmethod
    def _y(lms) -> float:
        return (lms[THUMB_TIP].y + lms[INDEX_TIP].y) / 2

    def stop(self) -> None:
        self.active, self._count, self._misses = False, 0, 0

    def update(self, hands, runner) -> tuple[bool, str | None]:
        """Returns (active, event) where event is "start" / "stop" when that happens."""
        thr = self.keep_ratio if self.active else self.enter_ratio
        pinching = [h for h in hands if pinch_ratio(h) < thr]
        # Exactly one pinching hand: two pinching hands means two-hand zoom.
        hand = pinching[0] if len(pinching) == 1 else None

        if not self.active:
            if hand is None:
                self._count = 0
                return False, None
            self._count += 1
            if self._count < self.hold_frames:
                return False, None
            self.active, self._misses, self.level = True, 0, 0
            self._smooth = _Smooth(0.5)
            self._anchor = self._smooth(self._y(hand))
            return True, "start"

        if hand is None:
            self._misses += 1
            if len(pinching) >= 2 or self._misses >= self.release_frames:
                self.stop()
                return False, "stop"
            return True, None

        self._misses = 0
        y = self._smooth(self._y(hand))
        while self._anchor - y >= self.step:  # hand moved up
            for _ in range(self.presses_per_step):
                runner.press("volumeup")
            self._anchor -= self.step
            self.level += 1
        while y - self._anchor >= self.step:  # hand moved down
            for _ in range(self.presses_per_step):
                runner.press("volumedown")
            self._anchor += self.step
            self.level -= 1
        return True, None
