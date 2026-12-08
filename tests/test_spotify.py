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
