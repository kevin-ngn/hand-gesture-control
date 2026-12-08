"""Gesture controls that need more than "hold a pose": swipes, two-hand zoom,
the Alt-Tab toggle, smooth scrolling and the pinch volume slider.

    two-finger swipe   ✌️ flick up/down -> scroll, left/right -> next/previous window
                       while Alt-Tab is open
    two-hand zoom      all five fingertips together on BOTH hands, pull apart = zoom in,
                       push together = zoom out
    Alt-Tab toggle     3 fingers opens the switcher (Alt stays held), 3 fingers again
                       switches to the selected window
    pinch volume       all five fingertips together on one hand, move up = louder
"""

from __future__ import annotations

import math
import time

from gestures import (
    INDEX_MCP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_TIP,
    SwipeDetector,
    full_pinch_ratio,
    pinch_point,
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


class MainHand:
    """Which hand one-hand gestures follow: the biggest, but once chosen it sticks to the
    same hand (nearest to where it was) so two similar hands don't swap every frame."""

    def __init__(self, max_jump: float = 0.15):
        self.max_jump = max_jump  # frame fraction the wrist may move between frames
        self._wrist: tuple[float, float] | None = None

    def pick(self, hands, size_fn):
        if not hands:
            self._wrist = None
            return None
        best = max(hands, key=size_fn)
        if self._wrist is not None:
            near = min(hands, key=lambda h: math.dist((h[0].x, h[0].y), self._wrist))
            # Stay with the same hand unless another is clearly (1.5x) bigger.
            if (math.dist((near[0].x, near[0].y), self._wrist) < self.max_jump
                    and size_fn(best) < 1.5 * size_fn(near)):
                best = near
        self._wrist = (best[0].x, best[0].y)
        return best


class DragTracker:
    """Grab-and-drag with a hand pose (✌️ for scrolling, open palm for swipes).

    1. Make the pose and hold it still for `hold_s`: that "grabs". Nothing happens before
       that, so passing through the pose by accident does nothing.
    2. Move: the first `dead_zone` of movement picks the axis (left/right or up/down)
       and the drag stays on that axis, so a wobbly or diagonal hand can't flip it.
    3. Drop the pose (for longer than `grace_s`) to let go.

    Movement is in **hand lengths** (wrist to middle knuckle, frozen when you grab, so
    the hand looking bigger or smaller isn't mistaken for movement), with the image's
    aspect ratio corrected. Frames where the hand is lost are skipped instead of
    being read as a jump.
    """

    def __init__(self, gestures, point_fn=knuckles, hold_s=0.2, still_hand_lengths=0.15,
                 dead_zone=0.15, axis_ratio=1.3, grace_s=0.25, max_jump=0.6):
        self.gestures = set(gestures)
        self.point_fn = point_fn
        self.hold_s = hold_s
        self.still = still_hand_lengths
        self.dead_zone = dead_zone
        self.axis_ratio = axis_ratio
        self.grace_s = grace_s
        self.max_jump = max_jump
        self._suppressed_until = -1.0
        self.release_velocity = 0.0  # along the axis, hand lengths / s, at the last let-go
        self.released_axis: str | None = None
        self.reset()

    def reset(self) -> None:
        self.engaged = False
        self.axis: str | None = None  # "x" or "y" once locked
        self.offset = 0.0  # total movement along the axis since grabbing (+ = right / down)
        self.fired = False  # free flag for one-shot users (palm swipes)
        self._since: float | None = None
        self._hist: list[tuple[float, float, float]] = []
        self._last: tuple[float, float] | None = None
        self._moved = [0.0, 0.0]
        self._seen = -1.0
        self._trail: list[tuple[float, float]] = []
        self._unit = 1.0

    def suppress(self, seconds: float, now=None) -> None:
        """Ignore this tracker for a moment (and drop any grab)."""
        self._suppressed_until = _now(now) + seconds
        self.reset()

    @property
    def armed(self) -> bool:
        return self.engaged or self._since is not None

    def hold_progress(self, now=None) -> float:
        """0..1 while holding still to grab."""
        if self.engaged or self._since is None:
            return 0.0
        return min((_now(now) - self._since) / self.hold_s, 1.0)

    def _point(self, lms, aspect):
        x, y = self.point_fn(lms)
        return x * aspect, y

    @staticmethod
    def _size(lms, aspect):
        w, m = lms[0], lms[MIDDLE_MCP]
        return max(math.hypot((w.x - m.x) * aspect, w.y - m.y), 1e-3)

    def _release(self, now) -> None:
        # Speed over the last ~0.15 s of movement, for a glide after letting go.
        self.release_velocity = 0.0
        if self.axis and len(self._trail) >= 2:
            end = self._trail[-1][0]
            recent = [p for p in self._trail if end - p[0] <= 0.15]
            if len(recent) >= 2:
                self.release_velocity = (recent[-1][1] - recent[0][1]) / max(recent[-1][0] - recent[0][0], 1e-3)
        self.released_axis = self.axis
        self.reset()

    def update(self, lms, gesture, now=None, aspect: float = 1.0) -> float:
        """Returns this frame's movement along the locked axis, in hand lengths."""
        now = _now(now)
        self.released_axis = None
        if now < self._suppressed_until:
            if self.armed:
                self.reset()
            return 0.0
        pose = lms is not None and gesture in self.gestures

        if not self.engaged:
            if not pose:
                self._since, self._hist = None, []
                return 0.0
            x, y = self._point(lms, aspect)
            size = self._size(lms, aspect)
            if self._since is None:
                self._since = now
            self._hist = [h for h in self._hist if now - h[0] <= self.hold_s] + [(now, x, y)]
            xs, ys = [h[1] for h in self._hist], [h[2] for h in self._hist]
            still = max(max(xs) - min(xs), max(ys) - min(ys)) / size < self.still
            if not still:
                self._since = now  # moving: start the hold over
                self._hist = [(now, x, y)]
            elif now - self._since >= self.hold_s:
                self.engaged, self._unit, self._last, self._seen = True, size, (x, y), now
                self._trail = [(now, 0.0)]
            return 0.0

        if pose:
            self._seen = now
        elif now - self._seen > self.grace_s:
            self._release(now)
            return 0.0
        if not pose:
            # Pose misread or hand lost for a moment: stay grabbed, but don't count this
            # movement (it may be your hand coming back after letting go). Pick the hand
            # up again from where it is next time the pose is seen.
            self._last = None
            return 0.0
        delta = self._move(lms, aspect)
        # Every frame with a hand counts for the let-go speed (a pause means no glide).
        self._trail = [p for p in self._trail if now - p[0] <= 0.3] + [(now, self.offset)]
        return delta

    def _move(self, lms, aspect) -> float:
        x, y = self._point(lms, aspect)
        if self._last is None:
            self._last = (x, y)
            return 0.0
        dx, dy = (x - self._last[0]) / self._unit, (y - self._last[1]) / self._unit
        self._last = (x, y)
        if math.hypot(dx, dy) > self.max_jump:  # tracking glitch, not a real movement
            return 0.0

        if self.axis is None:
            self._moved[0] += dx
            self._moved[1] += dy
            mx, my = self._moved
            if math.hypot(mx, my) < self.dead_zone:
                return 0.0
            if abs(mx) >= self.axis_ratio * abs(my):
                self.axis = "x"
            elif abs(my) >= self.axis_ratio * abs(mx):
                self.axis = "y"
            elif math.hypot(mx, my) >= 2 * self.dead_zone:
                self.axis = "x" if abs(mx) > abs(my) else "y"
            else:
                return 0.0
            delta = mx if self.axis == "x" else my
        else:
            delta = dx if self.axis == "x" else dy
        self.offset += delta
        return delta


class Ratchet:
    """Turns continuous movement into steps: one step per `step` hand lengths."""

    def __init__(self, step: float = 0.5):
        self.step = step
        self.acc = 0.0

    def reset(self) -> None:
        self.acc = 0.0

    def update(self, delta: float) -> int:
        self.acc += delta
        steps = 0
        while self.acc >= self.step:
            self.acc -= self.step
            steps += 1
        while self.acc <= -self.step:
            self.acc += self.step
            steps -= 1
        return steps


class Momentum:
    """After letting go of a fast scroll drag, keep gliding and slow down."""

    def __init__(self, tau_s: float = 0.3, min_speed: float = 1.2):
        self.tau_s = tau_s
        self.min_speed = min_speed  # hand lengths / s needed to start a glide
        self.v = 0.0
        self._t: float | None = None

    def start(self, velocity: float, now=None) -> None:
        self.v = velocity if abs(velocity) >= self.min_speed else 0.0
        self._t = _now(now)

    def stop(self) -> None:
        self.v = 0.0

    def update(self, now=None) -> float:
        """Hand lengths of glide for this frame."""
        now = _now(now)
        if not self.v or self._t is None:
            self._t = now
            return 0.0
        dt = min(now - self._t, 0.1)
        self._t = now
        d = self.v * dt
        self.v *= math.exp(-dt / self.tau_s)
        if abs(self.v) < 0.3:
            self.v = 0.0
        return d


class TwoHandZoom:
    """Both hands pinching (all five fingertips together): the distance between the
    pinches drives Ctrl+wheel zoom."""

    def __init__(self, step=0.08, enter_ratio=0.4, keep_ratio=0.55, hold_frames=3, release_frames=4):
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
        x, y = pinch_point(lms)
        return x * aspect, y

    def _distance(self, hands, aspect) -> float | None:
        thr = self.keep_ratio if self.active else self.enter_ratio
        pinching = [h for h in hands if full_pinch_ratio(h) < thr]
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


class PinchVolume:
    """One hand pinching (all five fingertips together) is a volume slider: move up = louder."""

    def __init__(self, step=0.035, enter_ratio=0.4, keep_ratio=0.55, hold_frames=5, release_frames=4,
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
        return pinch_point(lms)[1]

    def stop(self) -> None:
        self.active, self._count, self._misses = False, 0, 0

    def update(self, hands, runner) -> tuple[bool, str | None]:
        """Returns (active, event) where event is "start" / "stop" when that happens."""
        thr = self.keep_ratio if self.active else self.enter_ratio
        pinching = [h for h in hands if full_pinch_ratio(h) < thr]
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
