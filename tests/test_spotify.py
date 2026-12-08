"""Tests which way the index finger points (Spotify controls)."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spotify import NEXT, PLAY_PAUSE, PREVIOUS, SpotifyWindow, point_direction  # noqa: E402
from test_gestures import hand, transform  # noqa: E402


def pointing(angle, thumb="tuck", fingers=(1, 0, 0, 0)):
    pts = transform(hand(thumb, *fingers), angle_deg=angle, at=(0.5, 0.5))
    return [SimpleNamespace(x=x, y=y, z=0.0) for x, y in pts]


def test_directions():
    assert point_direction(pointing(0), aspect=1) == PLAY_PAUSE  # finger straight up
    assert point_direction(pointing(90), aspect=1) == NEXT  # rotated to point right
    assert point_direction(pointing(-90), aspect=1) == PREVIOUS
    assert point_direction(pointing(80), aspect=1) == NEXT  # a little off is fine
    assert point_direction(pointing(-20), aspect=1) == PLAY_PAUSE


def test_thumb_out_still_counts():
    assert point_direction(pointing(90, thumb="out"), aspect=1) == NEXT


def test_diagonal_or_down_does_nothing():
    assert point_direction(pointing(45), aspect=1) is None
    assert point_direction(pointing(180), aspect=1) is None  # pointing down


def test_other_hand_shapes_do_nothing():
    assert point_direction(pointing(90, fingers=(1, 1, 0, 0)), aspect=1) is None  # peace
    assert point_direction(pointing(0, fingers=(1, 1, 1, 1)), aspect=1) is None  # open hand
    assert point_direction(None) is None


def test_not_windows_means_not_visible():
    w = SpotifyWindow()
    w.available = False
    assert not w.visible() and not w.send(NEXT)


class _FakeUser32:
    def __init__(self):
        self.calls = []

    def GetForegroundWindow(self):
        return 42

    def ShowWindow(self, hwnd, cmd):
        self.calls.append(("show", hwnd, cmd))


def _fake_windows(monkeypatch, foreground_exe):
    import ctypes
    import os

    import spotify

    user32 = _FakeUser32()
    opened = []
    monkeypatch.setattr(spotify.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=user32), raising=False)
    monkeypatch.setattr(spotify, "_exe_of", lambda hwnd: foreground_exe)
    monkeypatch.setattr(os, "startfile", lambda target: opened.append(target), raising=False)
    return spotify, user32, opened


def test_music_sign_hides_spotify_when_in_front(monkeypatch):
    spotify, user32, opened = _fake_windows(monkeypatch, r"c:\users\me\appdata\roaming\spotify\spotify.exe")
    assert spotify.toggle_spotify() == "spotify: hidden"
    assert user32.calls == [("show", 42, 6)] and opened == []


def test_music_sign_opens_spotify_otherwise(monkeypatch):
    spotify, user32, opened = _fake_windows(monkeypatch, r"c:\program files\google\chrome\chrome.exe")
    assert spotify.toggle_spotify() == "spotify: opened"
    assert opened == ["spotify:"] and user32.calls == []
