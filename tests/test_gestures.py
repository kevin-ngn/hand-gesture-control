"""Tests the gesture classifier on synthetic hand skeletons (no camera needed).

Run: python -m pytest tests  (or: python tests/test_gestures.py)
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gestures import GestureStabilizer, SwipeDetector, classify  # noqa: E402

# Upright right hand seen palm-on, image coords (y down), wrist at origin.
MCP = {"index": (-0.06, -0.18), "middle": (-0.02, -0.20), "ring": (0.02, -0.19), "pinky": (0.06, -0.16)}
SEG = {"index": 0.06, "middle": 0.065, "ring": 0.06, "pinky": 0.045}


def finger(name, up):
    x, y = MCP[name]
    s = SEG[name]
    if up:
        return [(x, y), (x, y - s), (x, y - 2 * s), (x, y - 3 * s)]
    # Curled: PIP rises a little, then the finger folds back toward the palm.
    return [(x, y), (x, y - s * 0.8), (x + 0.005, y - s * 0.3), (x + 0.01, y + s * 0.3)]


def thumb(state):
    cmc, mcp = (-0.05, -0.04), (-0.09, -0.08)
    if state == "out":
        return [cmc, mcp, (-0.13, -0.11), (-0.17, -0.13)]
    if state == "up":
        return [cmc, (-0.08, -0.12), (-0.09, -0.22), (-0.09, -0.30)]
    if state == "down":
        return [cmc, (-0.08, 0.0), (-0.08, 0.06), (-0.08, 0.12)]
    if state == "pinch":
        return [cmc, mcp, (-0.10, -0.16), (-0.09, -0.27)]
    # tucked across the palm
    return [cmc, (-0.07, -0.09), (-0.04, -0.12), (0.0, -0.12)]


def hand(thumb_state, i, m, r, p, pinch=False):
    pts = [(0.0, 0.0)] + thumb(thumb_state)
    if pinch:
        # index bent forward so its tip meets the thumb tip
        x, y = MCP["index"]
        pts += [(x, y), (x, y - 0.06), (x - 0.02, y - 0.09), (-0.085, -0.27)]
    else:
        pts += finger("index", i)
    pts += finger("middle", m) + finger("ring", r) + finger("pinky", p)
    return pts


def transform(pts, angle_deg=0.0, scale=1.0, mirror=False, at=(0.5, 0.7)):
    a = math.radians(angle_deg)
    out = []
    for x, y in pts:
        if mirror:
            x = -x
        x, y = x * scale, y * scale
        x, y = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)
        out.append((x + at[0], y + at[1]))
    return out


CASES = {
    "open_palm": hand("out", 1, 1, 1, 1),
    "four": hand("tuck", 1, 1, 1, 1),
    "fist": hand("tuck", 0, 0, 0, 0),
    "point": hand("tuck", 1, 0, 0, 0),
    "gun": hand("out", 1, 0, 0, 0),
    "peace": hand("tuck", 1, 1, 0, 0),
    "three": hand("tuck", 1, 1, 1, 0),
    "rock": hand("tuck", 1, 0, 0, 1),
    "call_me": hand("out", 0, 0, 0, 1),
    "thumbs_up": hand("up", 0, 0, 0, 0),
    "thumbs_down": hand("down", 0, 0, 0, 0),
    "pinch": hand("pinch", 0, 1, 1, 1, pinch=True),
}


def test_static_gestures_any_hand_size_and_side():
    for expected, pts in CASES.items():
        for scale in (0.6, 1.0, 1.5):
            for mirror in (False, True):
                got = classify(transform(pts, scale=scale, mirror=mirror))
                assert got == expected, f"{expected} (scale={scale}, mirror={mirror}) -> {got}"


def test_rotation_tolerance():
    for expected, pts in CASES.items():
        if expected in ("thumbs_up", "thumbs_down"):
            continue  # these depend on which way is up, by design
        for angle in (-30, 30):
            got = classify(transform(pts, angle_deg=angle))
            assert got == expected, f"{expected} rotated {angle} -> {got}"


def test_stabilizer_needs_hold_and_fires_once():
    s = GestureStabilizer(hold_frames=3, cooldown_s=0.5)
    out = [s.update("fist", now=t * 0.03) for t in range(10)]
    assert out.count("fist") == 1 and out[2] == "fist"
    # flicker never fires
    s2 = GestureStabilizer(hold_frames=3, cooldown_s=0)
    assert all(s2.update(g, now=i) is None for i, g in enumerate(["a", "b", "a", "b"]))


def test_swipe():
    d = SwipeDetector(min_distance=0.25, window_s=0.4)
    res = [d.update(0.3 + k * 0.06, 0.5, now=k * 0.03) for k in range(8)]
    assert "swipe_right" in res
    d.reset()
    res = [d.update(0.5, 0.5 + k * 0.001, now=k * 0.03) for k in range(20)]
    assert not any(res)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
