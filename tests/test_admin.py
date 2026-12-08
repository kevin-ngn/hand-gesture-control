"""Tests the admin lock: only the registered admin's hands give commands."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detectors import AdminGate  # noqa: E402

W, H = 1280, 720


class FakeWorker:
    def __init__(self, faces, t=0.0, has_admin=True):
        self.faces = SimpleNamespace(has_admin=has_admin)
        self._res = (t, faces)

    def latest(self, kind):
        return self._res if kind == "faces" else None


def hand_at(x, y):
    return [SimpleNamespace(x=x / W, y=y / H, z=0.0) for _ in range(21)]


ADMIN = ("ADMIN", 0.9, (500, 100, 650, 280))
OTHER = ("person", 0.9, (1000, 100, 1150, 280))


def test_locked_without_registered_admin():
    hands, why = AdminGate().update(FakeWorker([ADMIN], has_admin=False), [hand_at(560, 500)], W, H, 0.0)
    assert hands == [] and "register" in why


def test_locked_without_face_check():
    assert AdminGate().update(None, [hand_at(560, 500)], W, H, 0.0) == ([], "face check unavailable")


def test_stranger_alone_is_locked():
    hands, why = AdminGate().update(FakeWorker([("person", 0.9, (500, 100, 650, 280))]), [hand_at(560, 500)], W, H, 0.0)
    assert hands == [] and why == "admin not in view"


def test_admin_alone_any_hand():
    h = hand_at(900, 500)
    assert AdminGate().update(FakeWorker([ADMIN]), [h], W, H, 0.0) == ([h], None)


def test_only_admins_hands_when_others_in_view():
    mine, theirs = hand_at(560, 500), hand_at(1080, 500)
    hands, why = AdminGate().update(FakeWorker([ADMIN, OTHER]), [mine, theirs], W, H, 0.0)
    assert why is None and hands == [mine]


def test_admin_remembered_briefly_when_face_hidden():
    g, h = AdminGate(memory_s=3.0), hand_at(560, 300)
    g.update(FakeWorker([ADMIN], t=0.0), [h], W, H, 0.0)
    # hand over mouth: the face is no longer recognised as admin
    hidden = FakeWorker([("person", 0.5, ADMIN[2])], t=1.0)
    assert g.update(hidden, [h], W, H, 1.0) == ([h], None)
    assert g.update(hidden, [h], W, H, 3.5)[1] == "admin not in view"


def test_stale_face_result_does_not_unlock():
    assert AdminGate().update(FakeWorker([ADMIN], t=0.0), [hand_at(560, 500)], W, H, 10.0)[1] == "admin not in view"
