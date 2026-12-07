"""Runs the action configured for a gesture.

Action types (in config.json):
    {"type": "key",     "key": "playpause"}            press one key
    {"type": "hotkey",  "keys": ["ctrl", "shift", "t"]} press a key combo
    {"type": "type",    "text": "hello"}                type text
    {"type": "scroll",  "amount": -5}                   scroll (negative = down)
    {"type": "click",   "button": "left"}               mouse click
    {"type": "command", "command": "notify-send hi"}    run a shell command
    {"type": "print",   "text": "anything"}             just log (good for testing)

Key names are pyautogui names, e.g. volumeup, volumedown, volumemute,
playpause, nexttrack, prevtrack, left, right, space, enter, esc, f5, win, command.
"""

from __future__ import annotations

import subprocess


class ActionRunner:
    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run
        self._gui = None
        if not dry_run:
            import pyautogui  # imported lazily: needs a display

            pyautogui.FAILSAFE = True  # slam the mouse into a corner to abort
            pyautogui.PAUSE = 0
            self._gui = pyautogui

    @property
    def gui(self):
        return self._gui

    def run(self, name: str, action: dict | None) -> str:
        """Execute an action; returns a short description for the on-screen log."""
        if not action or action.get("type") in (None, "none"):
            return f"{name}: (no action)"
        kind = action["type"]
        desc = f"{name}: {kind} {self._describe(action)}"
        if self.dry_run or kind == "print":
            print("[dry-run] " + desc if self.dry_run else desc)
            return desc

        g = self._gui
        if kind == "key":
            g.press(action["key"])
        elif kind == "hotkey":
            g.hotkey(*action["keys"])
        elif kind == "type":
            g.write(action["text"], interval=0.02)
        elif kind == "scroll":
            g.scroll(int(action.get("amount", -3)))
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
