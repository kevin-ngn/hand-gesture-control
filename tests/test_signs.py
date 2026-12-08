"""Tests the face signs (finger on lips, hand over mouth) on synthetic hands."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from signs import FINGER_ON_LIPS, HAND_OVER_MOUTH, FaceSignDetector, Mouth, face_sign, near_face  # noqa: E402
from test_gestures import hand, transform  # noqa: E402

FACE_W = 0.25  # wrist -> middle knuckle of the test hand is 0.2, a normal ratio


def lms(pts):
    return [SimpleNamespace(x=x, y=y, z=0.0) for x, y in pts]


def mouth_at(x, y):
    return Mouth(x, y, FACE_W, 0.0)


AT = (0.5, 0.8)
POINT = lms(transform(hand("tuck", 1, 0, 0, 0), at=AT))
PALM = lms(transform(hand("out", 1, 1, 1, 1), at=AT))


def test_finger_on_lips():
    # Mouth on the middle of the raised index finger.
    assert face_sign(POINT, mouth_at(AT[0] - 0.06, AT[1] - 0.29), aspect=1) == FINGER_ON_LIPS


def test_finger_away_from_lips():
    assert face_sign(POINT, mouth_at(AT[0] + 0.3, AT[1] - 0.29), aspect=1) is None
    assert face_sign(POINT, None, aspect=1) is None


def test_finger_pointing_sideways_is_not_shh():
    side = lms(transform(hand("tuck", 1, 0, 0, 0), angle_deg=90, at=AT))
    tip = side[8]
    assert face_sign(side, mouth_at(tip.x, tip.y), aspect=1) is None


def test_hand_over_mouth():
    assert face_sign(PALM, mouth_at(AT[0], AT[1] - 0.15), aspect=1) == HAND_OVER_MOUTH
    assert face_sign(PALM, mouth_at(AT[0] + 0.4, AT[1] - 0.15), aspect=1) is None


def test_far_hand_in_front_of_face_does_not_count():
    tiny = lms(transform(hand("out", 1, 1, 1, 1), scale=0.2, at=AT))  # hand far behind / tiny
    assert face_sign(tiny, mouth_at(AT[0], AT[1] - 0.03), aspect=1) is None


def test_near_face():
    assert near_face(PALM, mouth_at(AT[0], AT[1] - 0.3), aspect=1)
    assert not near_face(PALM, mouth_at(AT[0], AT[1] - 0.8), aspect=1)


def test_detector_holds_then_fires_once():
    d = FaceSignDetector(hold_s=0.4, release_s=0.3)
    out = [d.update(HAND_OVER_MOUTH, k * 0.05) for k in range(40)]  # held 2 s
    assert out.count(HAND_OVER_MOUTH) == 1 and out.index(HAND_OVER_MOUTH) == 8
    # a short tracking dropout doesn't re-arm it
    d.update(None, 2.05)
    assert d.update(HAND_OVER_MOUTH, 2.1) is None
    # letting go re-arms
    for k in range(10):
        d.update(None, 2.2 + k * 0.05)
    out = [d.update(HAND_OVER_MOUTH, 3 + k * 0.05) for k in range(12)]
    assert out.count(HAND_OVER_MOUTH) == 1


def test_brief_sign_does_not_fire():
    d = FaceSignDetector(hold_s=0.4)
    assert not any(d.update(FINGER_ON_LIPS, k * 0.05) for k in range(5))  # 0.2 s only
