"""Sends keyboard/mouse input, and runs the action configured for a gesture.

Action types (in config.json):
    {"type": "key",     "key": "playpause"}            press one key
    {"type": "hotkey",  "keys": ["ctrl", "shift", "t"]} press a key combo
    {"type": "type",    "text": "hello"}                type text
    {"type": "scroll",  "amount": -5}                   scroll wheel notches (negative = down)
    {"type": "click",   "button": "left"}               mouse click
    {"type": "command", "command": "start notepad"}     run a shell command
    {"type": "print",   "text": "anything"}             just log (good for testing)
    {"type": "mic_mute"}                                mute / unmute the microphone (Windows)
    {"type": "spotify_toggle"}                          open Spotify, or hide it if it's in front

Key names are pyautogui names, e.g. volumeup, volumedown, volumemute,
playpause, nexttrack, prevtrack, left, right, space, enter, esc, f5, win, command.
"""

from __future__ import annotations

import subprocess
import sys

# On Windows pyautogui.scroll() takes raw wheel units (120 = one notch);
# on macOS/Linux it takes notches.
WHEEL_UNIT = 120 if sys.platform == "win32" else 1


# Volume / media keys are sent to Windows as "app commands" (what the keyboard's media
# buttons trigger). pyautogui's way of pressing them is ignored on many PCs.
WM_APPCOMMAND = 0x0319
APPCOMMANDS = {
    "volumemute": 8,
    "volumedown": 9,
    "volumeup": 10,
    "nexttrack": 11,
    "prevtrack": 12,
    "stop": 13,
    "playpause": 14,
}


def send_windows_appcommand(key: str) -> bool:
    """Send a media/volume command to the Windows shell. Returns False if not possible."""
    if sys.platform != "win32" or key not in APPCOMMANDS:
        return False
    try:
        import ctypes

        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW("Shell_TrayWnd", None) or user32.GetForegroundWindow()
        if not hwnd:
            return False
        user32.SendMessageW(hwnd, WM_APPCOMMAND, hwnd, APPCOMMANDS[key] << 16)
        return True
    except Exception:
        return False


class ActionRunner:
    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run
        self._gui = None
        self._held: set[str] = set()
        self._scroll_rem = 0.0
        self.mic_muted: bool | None = None  # last known microphone state
        if not dry_run:
            import pyautogui  # imported lazily: needs a display

            pyautogui.FAILSAFE = True  # slam the mouse into a corner to abort
            pyautogui.PAUSE = 0
            self._gui = pyautogui

    @property
    def gui(self):
        return self._gui

    # ---- low-level input -------------------------------------------------

    def _log(self, text: str) -> None:
        print(("[dry-run] " if self.dry_run else "") + text)

    def press(self, key: str) -> None:
        if self.dry_run:
            self._log(f"press {key}")
        elif not send_windows_appcommand(key):
            self._gui.press(key)

    def hotkey(self, *keys: str) -> None:
        if self.dry_run:
            self._log("hotkey " + "+".join(keys))
        else:
            self._gui.hotkey(*keys)

    def key_down(self, key: str) -> None:
        self._held.add(key)
        if self.dry_run:
            self._log(f"hold {key}")
        else:
            self._gui.keyDown(key)

    def key_up(self, key: str) -> None:
        self._held.discard(key)
        if self.dry_run:
            self._log(f"release {key}")
        else:
            self._gui.keyUp(key)

    def release_all(self) -> None:
        """Let go of any held keys (called on exit so Alt never stays stuck)."""
        for key in list(self._held):
            try:
                self.key_up(key)
            except Exception:
                pass

    def scroll_notches(self, notches: float) -> int:
        """Scroll by a (possibly fractional) number of wheel notches; up is positive.

        Fractions are accumulated so slow hand movement still scrolls smoothly.
        Returns the raw amount actually sent.
        """
        unit = 1 if self.dry_run else WHEEL_UNIT
        self._scroll_rem += notches * unit
        send = int(self._scroll_rem)
        if send:
            self._scroll_rem -= send
            if self.dry_run:
                self._log(f"scroll {send:+d}")
            else:
                self._gui.scroll(send)
        return send

    def ctrl_scroll(self, notches: int) -> None:
        """Ctrl + mouse wheel: zooms in browsers, Office, Explorer, image viewers..."""
        if self.dry_run:
            self._log(f"ctrl+scroll {notches:+d}  (zoom {'in' if notches > 0 else 'out'})")
            return
        self._gui.keyDown("ctrl")
        try:
            self._gui.scroll(int(notches * WHEEL_UNIT))
        finally:
            self._gui.keyUp("ctrl")

    # ---- configured actions ----------------------------------------------

    def run(self, name: str, action: dict | None) -> str:
        """Execute an action from config; returns a short description for the on-screen log."""
        if not action or action.get("type") in (None, "none"):
            return f"{name}: (no action)"
        kind = action["type"]
        desc = f"{name}: {kind} {self._describe(action)}"
        if self.dry_run or kind == "print":
            self._log(desc)
            return desc

        g = self._gui
        if kind == "spotify_toggle":
            from spotify import toggle_spotify

            try:
                desc = f"{name}: {toggle_spotify()}"
            except Exception as e:  # e.g. Spotify not installed
                desc = f"{name}: couldn't open Spotify ({e})"
            print(desc)
            return desc
        if kind == "mic_mute":
            try:
                from mic import MIC

                self.mic_muted = MIC.toggle()
            except Exception as e:  # e.g. no microphone plugged in
                self.mic_muted = None
                return f"{name}: mic mute failed ({e})"
            state = {True: "MIC OFF", False: "MIC ON", None: "mic mute toggled"}[self.mic_muted]
            desc = f"{name}: {state}"
            print(desc)
            return desc
        if kind == "key":
            self.press(action["key"])
        elif kind == "hotkey":
            g.hotkey(*action["keys"])
        elif kind == "type":
            g.write(action["text"], interval=0.02)
        elif kind == "scroll":
            g.scroll(int(float(action.get("amount", -3)) * WHEEL_UNIT))
        elif kind == "click":
            g.click(button=action.get("button", "left"))
        elif kind == "command":
            # Runs from your own config file; non-blocking so tracking keeps going.
            subprocess.Popen(action["command"], shell=True)
        else:
            return f"{name}: unknown action type '{kind}'"
        print(desc)
        return desc

    @staticmethod
    def _describe(action: dict) -> str:
        for k in ("key", "keys", "text", "amount", "button", "command"):
            if k in action:
                v = action[k]
                return "+".join(v) if isinstance(v, list) else str(v)
        return ""
