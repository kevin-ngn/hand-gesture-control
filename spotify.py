"""Spotify pointing controls (Windows).

    👈 point left    previous track
    👉 point right   next track
    ☝️ point up      play / pause  ("centre")

They only work while a Spotify window is open and at least partly visible on screen
(not minimised, not completely covered by other windows). Commands are sent straight
to Spotify, so another player (YouTube in a browser, etc.) doesn't react instead.
"""

from __future__ import annotations

import math
import sys
import time

from gestures import INDEX_MCP, INDEX_TIP, fingers_extended

PREVIOUS, NEXT, PLAY_PAUSE = "spotify_previous", "spotify_next", "spotify_playpause"
APPCOMMAND = {PREVIOUS: 12, NEXT: 11, PLAY_PAUSE: 14}  # WM_APPCOMMAND codes
LABEL = {PREVIOUS: "<< PREVIOUS TRACK", NEXT: "NEXT TRACK >>", PLAY_PAUSE: "PLAY / PAUSE"}
WM_APPCOMMAND = 0x0319


def point_direction(lms, aspect: float = 16 / 9) -> str | None:
    """Which way the index finger points: PREVIOUS (left), NEXT (right), PLAY_PAUSE (up).

    Only the index finger may be straight (the thumb can do what it likes). The finger
    has to point clearly one way: within about 35 degrees of left, right or straight up.
    """
    if lms is None:
        return None
    ext = fingers_extended(lms)
    if not ext["index"] or ext["middle"] or ext["ring"] or ext["pinky"]:
        return None
    dx = (lms[INDEX_TIP].x - lms[INDEX_MCP].x) * aspect
    dy = lms[INDEX_TIP].y - lms[INDEX_MCP].y  # image y grows downward
    if math.hypot(dx, dy) < 1e-6:
        return None
    angle = math.degrees(math.atan2(-dy, dx))  # 0 = right, 90 = up, 180 = left
    if abs(angle) <= 35:
        return NEXT
    if abs(angle) >= 145:
        return PREVIOUS
    if 55 <= angle <= 125:
        return PLAY_PAUSE
    return None


class SpotifyWindow:
    """Finds a visible Spotify window (cached for a moment: the check isn't free)."""

    def __init__(self, every_s: float = 0.5):
        self.every_s = every_s
        self._next = 0.0
        self.hwnd: int | None = None
        self.available = sys.platform == "win32"

    def visible(self, now: float | None = None) -> bool:
        if not self.available:
            return False
        now = time.monotonic() if now is None else now
        if now >= self._next:
            self._next = now + self.every_s
            try:
                self.hwnd = _find_visible_spotify()
            except Exception:
                self.hwnd = None
        return self.hwnd is not None

    def send(self, command: str) -> bool:
        """Send a media command to Spotify's own window."""
        if not self.hwnd:
            return False
        import ctypes

        ctypes.windll.user32.PostMessageW(self.hwnd, WM_APPCOMMAND, 0, APPCOMMAND[command] << 16)
        return True


def _exe_of(hwnd) -> str:
    """Lower-case path of the program that owns a window ("" if unknown)."""
    import ctypes
    from ctypes import wintypes

    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    h = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(520)
        size = wintypes.DWORD(len(buf))
        ok = kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size))
        return buf.value.lower() if ok else ""
    finally:
        kernel32.CloseHandle(h)


def toggle_spotify() -> str:
    """Music sign: if Spotify is the active window, minimise it (hide / unfocus);
    otherwise open it or bring it to the front. Returns what it did."""
    if sys.platform != "win32":
        return "spotify: only on Windows"
    import ctypes
    import os

    user32 = ctypes.windll.user32
    fg = user32.GetForegroundWindow()
    if fg and _exe_of(fg).endswith("\\spotify.exe"):
        user32.ShowWindow(fg, 6)  # SW_MINIMIZE: hides it and gives focus to the next window
        return "spotify: hidden"
    os.startfile("spotify:")  # Spotify opens, or comes to the front if already running
    return "spotify: opened"


def _find_visible_spotify() -> int | None:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    found: list[int] = []
    exe_of = _exe_of

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        if (user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd)
                and user32.GetWindowTextLengthW(hwnd) > 0 and exe_of(hwnd).endswith("\\spotify.exe")):
            found.append(hwnd)
        return True

    user32.EnumWindows(each, 0)
    for hwnd in found:
        if _partly_uncovered(hwnd):
            return hwnd
    return None


def _partly_uncovered(hwnd) -> bool:
    """True if some of the window can actually be seen (checks a grid of points)."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w < 50 or h < 50:
        return False
    GA_ROOT = 2
    for i in range(1, 6):
        for j in range(1, 6):
            pt = wintypes.POINT(rect.left + w * i // 6, rect.top + h * j // 6)
            under = user32.WindowFromPoint(pt)
            if under and user32.GetAncestor(under, GA_ROOT) == hwnd:
                return True
    return False
