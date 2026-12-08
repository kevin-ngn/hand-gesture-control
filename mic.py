"""Microphone mute (Windows) and an on-screen popup whenever it changes.

MIC.toggle() mutes / unmutes the default microphone for every app.
MIC.is_muted() reads the current state, so the popup also shows when the mic is
muted some other way (a headset button, the Windows settings, another app).

The popup is a small always-on-top box at the bottom of the screen. It never takes
the keyboard focus and clicks go straight through it, so it can't get in the way.
"""

from __future__ import annotations

import sys
import time

WM_APPCOMMAND = 0x0319
APPCOMMAND_MICROPHONE_VOLUME_MUTE = 24


class Microphone:
    """Default capture device(s) via pycaw. Every method returns None when unknown."""

    REFRESH_S = 3.0  # re-find the default mic now and then (it can change)

    def __init__(self):
        self._eps: list | None = None
        self._found_at = -1e9
        self.available = sys.platform == "win32"

    def _endpoints(self) -> list:
        now = time.monotonic()
        if self._eps is not None and now - self._found_at < self.REFRESH_S:
            return self._eps
        import comtypes
        from pycaw.api.endpointvolume import IAudioEndpointVolume
        from pycaw.api.mmdeviceapi import IMMDeviceEnumerator
        from pycaw.constants import CLSID_MMDeviceEnumerator

        comtypes.CoInitialize()
        enum = comtypes.CoCreateInstance(
            CLSID_MMDeviceEnumerator, IMMDeviceEnumerator, comtypes.CLSCTX_INPROC_SERVER
        )
        # Apps record from the "default" or the "communications" mic; cover both.
        eps, seen = [], set()
        for role in (0, 2):  # eConsole, eCommunications
            try:
                dev = enum.GetDefaultAudioEndpoint(1, role)  # 1 = eCapture
            except Exception:
                continue
            dev_id = dev.GetId()
            if dev_id in seen:
                continue
            seen.add(dev_id)
            iface = dev.Activate(IAudioEndpointVolume._iid_, comtypes.CLSCTX_ALL, None)
            eps.append(iface.QueryInterface(IAudioEndpointVolume))
        self._eps, self._found_at = eps, now
        return eps

    def is_muted(self) -> bool | None:
        if not self.available:
            return None
        try:
            eps = self._endpoints()
            return bool(eps[0].GetMute()) if eps else None
        except ImportError:
            return None
        except Exception:
            self._eps = None  # device unplugged etc.: look again next time
            return None

    def toggle(self) -> bool | None:
        """Flip mute on the microphone(s). Returns the new state (True = muted)."""
        if not self.available:
            return None
        try:
            eps = self._endpoints()
        except ImportError:
            # pycaw missing: ask Windows with an app command (works on some PCs only).
            import ctypes

            user32 = ctypes.windll.user32
            hwnd = user32.FindWindowW("Shell_TrayWnd", None) or user32.GetForegroundWindow()
            user32.SendMessageW(hwnd, WM_APPCOMMAND, hwnd, APPCOMMAND_MICROPHONE_VOLUME_MUTE << 16)
            print("Tip: py -3.12 -m pip install pycaw  makes microphone mute reliable.")
            return None
        if not eps:
            raise RuntimeError("no microphone found")
        muted = not bool(eps[0].GetMute())
        for ep in eps:
            ep.SetMute(muted, None)
        return muted


MIC = Microphone()


class MicWatcher:
    """Polls the mic state; returns the new state when it changes."""

    def __init__(self, mic: Microphone = MIC, every_s: float = 0.3):
        self.mic = mic
        self.every_s = every_s
        self._next = 0.0
        self.state = mic.is_muted()

    def update(self, now: float | None = None) -> bool | None:
        now = time.monotonic() if now is None else now
        if now < self._next:
            return None
        self._next = now + self.every_s
        state = self.mic.is_muted()
        if state is None or state == self.state:
            return None
        self.state = state
        return state


# --- popup ---------------------------------------------------------------------------

W, H = 300, 84
KEY = "#010203"  # painted see-through (Windows), gives the box round corners
BG = "#1f1f1f"
RED, GREEN, GREY = "#ff4d4f", "#4cd964", "#9a9a9a"


class MicPopup:
    """Small 'Microphone off / on' box. Call update() every frame; show() on a change."""

    def __init__(self, seconds: float = 1.6, bottom_margin: int = 110):
        self.seconds = seconds
        self._hide_at = 0.0
        self._visible = False
        self.root = None
        try:
            import tkinter as tk
        except ImportError:
            print("Mic popup unavailable (tkinter missing); the tracker window banner still shows it.")
            return
        try:
            root = tk.Tk()
        except Exception as e:  # no display
            print(f"Mic popup unavailable: {e}")
            return
        self.root, self._win = root, sys.platform == "win32"
        root.withdraw()
        root.overrideredirect(True)  # no title bar
        root.attributes("-topmost", True)
        self._set_alpha(0.0)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{W}x{H}+{(sw - W) // 2}+{sh - H - bottom_margin}")
        if self._win:
            try:
                root.attributes("-transparentcolor", KEY)
            except Exception:
                pass
        self.canvas = tk.Canvas(root, width=W, height=H, bg=KEY if self._win else BG, highlightthickness=0)
        self.canvas.pack()
        root.deiconify()  # stays mapped; shown / hidden with its opacity
        root.update()
        self._make_passive()

    # The window must not steal focus (Alt-Tab, typing) or catch mouse clicks.
    def _make_passive(self) -> None:
        if not self._win:
            return
        try:
            import ctypes

            user32 = ctypes.windll.user32
            hwnd = user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            GWL_EXSTYLE = -20
            NOACTIVATE, TOOLWINDOW, TOPMOST, TRANSPARENT, LAYERED = 0x08000000, 0x80, 0x8, 0x20, 0x80000
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | NOACTIVATE | TOOLWINDOW | TOPMOST | TRANSPARENT | LAYERED)
            self._hwnd = hwnd
        except Exception:
            self._hwnd = None

    def _set_alpha(self, a: float) -> None:
        try:
            self.root.attributes("-alpha", a)
        except Exception:
            pass

    def _draw(self, muted: bool | None) -> None:
        c = self.canvas
        c.delete("all")
        # Rounded box
        r, x1, y1, x2, y2 = 18, 2, 2, W - 2, H - 2
        pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2, x2 - r, y2,
               x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
        c.create_polygon(pts, smooth=True, fill=BG, outline="#3a3a3a", width=2)
        colour = {True: RED, False: GREEN, None: GREY}[muted]
        # Microphone icon
        cx, top = 50, 18
        c.create_oval(cx - 10, top, cx + 10, top + 20, fill=colour, outline=colour)
        c.create_rectangle(cx - 10, top + 10, cx + 10, top + 28, fill=colour, outline=colour)
        c.create_oval(cx - 10, top + 18, cx + 10, top + 38, fill=colour, outline=colour)
        c.create_arc(cx - 17, top + 10, cx + 17, top + 44, start=180, extent=180, style="arc", outline=colour, width=3)
        c.create_line(cx, top + 44, cx, top + 52, fill=colour, width=3)
        c.create_line(cx - 10, top + 52, cx + 10, top + 52, fill=colour, width=3, capstyle="round")
        if muted:
            c.create_line(cx - 20, top + 2, cx + 20, top + 50, fill=BG, width=8)
            c.create_line(cx - 20, top + 2, cx + 20, top + 50, fill=colour, width=4, capstyle="round")
        title = {True: "Microphone off", False: "Microphone on", None: "Microphone toggled"}[muted]
        c.create_text(88, 34, text=title, anchor="w", fill="white", font=("Segoe UI", 16, "bold"))
        sub = {True: "Nobody can hear you", False: "You can be heard", None: "State unknown"}[muted]
        c.create_text(89, 58, text=sub, anchor="w", fill=GREY, font=("Segoe UI", 10))

    def show(self, muted: bool | None) -> None:
        if self.root is None:
            return
        self._draw(muted)
        self._set_alpha(0.94)
        if self._win and getattr(self, "_hwnd", None):
            try:
                import ctypes

                # Back on top (other windows may have been pinned since), without focus.
                ctypes.windll.user32.SetWindowPos(self._hwnd, -1, 0, 0, 0, 0, 0x1 | 0x2 | 0x10)
            except Exception:
                pass
        self._visible = True
        self._hide_at = time.monotonic() + self.seconds

    def update(self) -> None:
        if self.root is None:
            return
        if self._visible and time.monotonic() > self._hide_at:
            self._set_alpha(0.0)
            self.canvas.delete("all")
            self._visible = False
        try:
            self.root.update()
        except Exception:
            self.root = None

    def close(self) -> None:
        if self.root is not None:
            try:
                self.root.destroy()
            except Exception:
                pass
            self.root = None
