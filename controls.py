"""Continuous gesture controls: scroll, zoom and Alt-Tab.

A *mode* starts when you hold its gesture for a few frames, then follows your hand
until you change the gesture (or your hand leaves the frame):

    scroll   two fingers up (peace)      move hand up/down -> page scrolls with it
    zoom     thumb + index "L" (gun)     spread fingers -> zoom in, close -> zoom out
    alt_tab  three fingers               opens the switcher; move left/right to pick,
                                         open your hand (or drop it) to switch
"""

from __future__ import annotations

from typing import Sequence

from gestures import INDEX_MCP, MIDDLE_MCP, WRIST, fingers_extended, pinch_ratio


class _Smooth:
    """Exponential moving average to take the jitter out of landmark positions."""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.value: float | None = None

    def __call__(self, x: float) -> float:
        self.value = x if self.value is None else self.value * self.alpha + x * (1 - self.alpha)
        return self.value


class Mode:
    name = "mode"

    def __init__(self, gesture: str):
        self.gesture = gesture
        self.status = ""

    def keep(self, f: dict[str, bool]) -> bool:
        """Is the hand still in this mode's pose? (looser than the entry gesture)"""
        raise NotImplementedError

    def start(self, lms: Sequence, runner) -> None: ...
    def step(self, lms: Sequence, runner) -> None: ...
    def stop(self, runner) -> None: ...


class ScrollMode(Mode):
    """Trackpad-style scrolling: the page follows your hand's vertical movement."""

    name = "scroll"

    def __init__(self, gesture="peace", sensitivity=40.0, invert=False, deadzone=0.002):
        super().__init__(gesture)
        self.sensitivity = sensitivity  # wheel notches per full frame height of movement
        self.invert = invert
        self.deadzone = deadzone

    def keep(self, f):
        return f["index"] and f["middle"] and not f["ring"] and not f["pinky"]

    @staticmethod
    def _y(lms):
        # Knuckles, not fingertips: they don't move when the fingers flex.
        return (lms[INDEX_MCP].y + lms[MIDDLE_MCP].y) / 2

    def start(self, lms, runner):
        self._smooth = _Smooth(0.5)
        self._last = self._smooth(self._y(lms))
        self.total = 0
        self.status = "SCROLL  move hand up / down"

    def step(self, lms, runner):
        y = self._smooth(self._y(lms))
        dy = self._last - y  # positive when the hand moves up
        self._last = y
        if abs(dy) < self.deadzone:
            return
        notches = dy * self.sensitivity * (-1 if self.invert else 1)
        runner.scroll_notches(notches)
        self.total += notches
        arrow = "up" if notches > 0 else "down"
        self.status = f"SCROLL  {arrow}  ({self.total:+.0f})"


class ZoomMode(Mode):
    """Pinch to zoom: thumb-index distance controls Ctrl+wheel zoom steps."""

    name = "zoom"

    def __init__(self, gesture="gun", step=0.15):
        super().__init__(gesture)
        self.step_size = step  # change in (thumb-index distance / hand size) per zoom step

    def keep(self, f):
        # Only the other three fingers matter: index and thumb move while zooming.
        return not f["middle"] and not f["ring"] and not f["pinky"]

    def start(self, lms, runner):
        self._smooth = _Smooth(0.6)
        self._anchor = self._smooth(pinch_ratio(lms))
        self.level = 0
        self.status = "ZOOM  spread = in, pinch = out"

    def step(self, lms, runner):
        r = self._smooth(pinch_ratio(lms))
        while r - self._anchor >= self.step_size:
            runner.ctrl_scroll(+1)
            self._anchor += self.step_size
            self.level += 1
        while self._anchor - r >= self.step_size:
            runner.ctrl_scroll(-1)
            self._anchor -= self.step_size
            self.level -= 1
        self.status = f"ZOOM  {self.level:+d}"


class AltTabMode(Mode):
    """Holds Alt, tabs through windows as the hand moves sideways, releases on exit."""

    name = "alt_tab"

    def __init__(self, gesture="three", step=0.07):
        super().__init__(gesture)
        self.step_size = step  # fraction of frame width per window

    def keep(self, f):
        return f["index"] and f["middle"] and f["ring"] and not f["pinky"]

    def start(self, lms, runner):
        self._smooth = _Smooth(0.5)
        self._anchor = self._smooth(lms[WRIST].x)
        self.pos = 1
        runner.key_down("alt")
        runner.press("tab")
        self.status = "ALT-TAB  move left/right, open hand to switch"

    def step(self, lms, runner):
        x = self._smooth(lms[WRIST].x)
        while x - self._anchor >= self.step_size:
            runner.press("tab")
            self._anchor += self.step_size
            self.pos += 1
        while self._anchor - x >= self.step_size:
            runner.hotkey("shift", "tab")
            self._anchor -= self.step_size
            self.pos -= 1
        self.status = f"ALT-TAB  window {self.pos:+d}  (open hand to switch)"

    def stop(self, runner):
        runner.key_up("alt")


class ModeManager:
    """Starts a mode when its gesture is held, keeps it while the pose holds, stops it after."""

    def __init__(self, modes: list[Mode], hold_frames: int = 5, release_frames: int = 6):
        self.modes = {m.gesture: m for m in modes}
        self.hold_frames = hold_frames
        self.release_frames = release_frames
        self.active: Mode | None = None
        self._candidate: str | None = None
        self._count = 0
        self._misses = 0

    @property
    def entry_gestures(self) -> set[str]:
        return set(self.modes)

    def update(self, lms, gesture: str | None, runner) -> tuple[bool, str | None]:
        """Returns (consumed, event). consumed=True means a mode owns this frame;
        event is "start:<mode>" or "stop:<mode>" when that happens."""
        if self.active is not None:
            if lms is not None and self.active.keep(fingers_extended(lms)):
                self._misses = 0
                self.active.step(lms, runner)
                return True, None
            self._misses += 1
            if self._misses >= self.release_frames:
                name = self.active.name
                self.stop(runner)
                return True, f"stop:{name}"
            return True, None

        if gesture in self.modes:
            self._count = self._count + 1 if gesture == self._candidate else 1
            self._candidate = gesture
            if self._count >= self.hold_frames:
                self.active = self.modes[gesture]
                self._misses = 0
                self._count = 0
                self.active.start(lms, runner)
                return True, f"start:{self.active.name}"
        else:
            self._candidate, self._count = None, 0
        return False, None

    def stop(self, runner) -> None:
        if self.active is not None:
            try:
                self.active.stop(runner)
            finally:
                self.active = None
                self._candidate, self._count, self._misses = None, 0, 0


def build_modes(cfg: dict) -> list[Mode]:
    """Create the enabled modes from the "modes" section of config.json."""
    out: list[Mode] = []
    s = cfg.get("scroll", {})
    if s.get("enabled", True):
        out.append(ScrollMode(s.get("gesture", "peace"), s.get("sensitivity", 40.0), s.get("invert", False)))
    z = cfg.get("zoom", {})
    if z.get("enabled", True):
        out.append(ZoomMode(z.get("gesture", "gun"), z.get("step", 0.15)))
    a = cfg.get("alt_tab", {})
    if a.get("enabled", True):
        out.append(AltTabMode(a.get("gesture", "three"), a.get("step", 0.07)))
    return out
