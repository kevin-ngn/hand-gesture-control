"""Tests swipes, two-hand zoom, Alt-Tab toggle, smooth scroll and pinch volume."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from controls import (  # noqa: E402
    AltTabToggle,
    PinchVolume,
    SmoothScroller,
    SwipeTracker,
    TwoHandZoom,
    two_fingertips,
)
from gestures import full_pinch_ratio  # noqa: E402
from test_gestures import CASES, transform  # noqa: E402


class FakeRunner:
    def __init__(self):
        self.events = []
        self.scrolled = 0.0
        self.held = set()

    def scroll_notches(self, n):
        self.scrolled += n

    def ctrl_scroll(self, n):
        self.events.append(("zoom", n))

    def press(self, k):
        self.events.append(("press", k))

    def hotkey(self, *k):
        self.events.append(("hotkey",) + k)

    def key_down(self, k):
        self.held.add(k)
        self.events.append(("down", k))

    def key_up(self, k):
        self.held.discard(k)
        self.events.append(("up", k))


class P:  # landmark-like point
    def __init__(self, x, y):
        self.x, self.y, self.z = x, y, 0.0


def pts(name, at=(0.5, 0.7), scale=1.0):
    return [P(x, y) for x, y in transform(CASES[name], scale=scale, at=at)]


FPS = 30


def test_two_finger_swipe_up_then_return_is_ignored():
    t = SwipeTracker(["peace"], two_fingertips, min_hand_lengths=0.6, window_s=0.6)
    out = []
    frame = 0
    for y in [0.7] * 3 + [0.7 - k * 0.03 for k in range(1, 9)]:  # fast flick up
        out.append(t.update(pts("peace", (0.5, y)), "peace", frame / FPS))
        frame += 1
    for y in [0.46 + k * 0.03 for k in range(1, 9)]:  # bring the hand back down
        out.append(t.update(pts("peace", (0.5, y)), "peace", frame / FPS))
        frame += 1
    fired = [s for s in out if s]
    assert fired == ["swipe_up"], fired


def test_swipe_survives_brief_misclassification():
    t = SwipeTracker(["peace"], two_fingertips, min_hand_lengths=0.6, window_s=0.6)
    out = []
    for k in range(10):
        g = "three" if k == 4 else "peace"  # one blurry frame mid-swipe
        out.append(t.update(pts("peace", (0.4 + k * 0.03, 0.7)), g, k / FPS))
    assert "swipe_right" in out


def wrist_turn(direction, k):
    """Peace hand rotating about the wrist (fingertips swing, knuckles barely move)."""
    return [P(x, y) for x, y in transform(CASES["peace"], angle_deg=direction * k * 6, at=(0.5, 0.7))]


def test_sideways_wrist_flick_is_detected():
    t = SwipeTracker(["peace"], two_fingertips, min_hand_lengths=0.6, window_s=0.6)
    out = [t.update(wrist_turn(+1, k), "peace", k / FPS) for k in range(8)]
    assert "swipe_right" in out, out
    t2 = SwipeTracker(["peace"], two_fingertips, min_hand_lengths=0.6, window_s=0.6)
    out = [t2.update(wrist_turn(-1, k), "peace", k / FPS) for k in range(8)]
    assert "swipe_left" in out, out


def test_fast_flick_with_lost_frames():
    """Fast flick: hand blurs out (None) and is misread mid-motion, then reappears."""
    t = SwipeTracker(["peace"], two_fingertips, min_hand_lengths=0.6, window_s=0.6)
    seq = [(0.40, "peace"), (0.41, "peace"), (None, None), (None, None),
           (None, None), (0.62, "open_palm"), (0.63, "peace")]
    out = []
    for k, (x, g) in enumerate(seq):
        lms = pts("peace", (x, 0.7)) if x is not None else None
        out.append(t.update(lms, g, k / FPS))
    assert "swipe_right" in out, out


def test_moderate_speed_sweep_counts():
    """A deliberate half-second sweep also counts, so you don't need to flick fast."""
    t = SwipeTracker(["peace"], two_fingertips, min_hand_lengths=0.6, window_s=0.6)
    out = [t.update(pts("peace", (0.6 - k * 0.009, 0.7)), "peace", k / FPS) for k in range(18)]
    assert "swipe_left" in out, out


def test_suppress_blocks_other_tracker():
    t = SwipeTracker(["open_palm"], two_fingertips, min_hand_lengths=0.6, window_s=0.6)
    t.suppress(0.6, now=0)
    out = [t.update(pts("open_palm", (0.4 + k * 0.05, 0.7)), "open_palm", k / FPS) for k in range(8)]
    assert not any(out)


def test_left_right_need_same_movement_as_up_down_on_widescreen():
    """On a 16:9 image, a sideways flick of the same physical size as a vertical one
    must be detected just the same (this was the left/right bug)."""
    aspect = 16 / 9
    for direction, (dx, dy) in {"swipe_right": (1, 0), "swipe_left": (-1, 0),
                                "swipe_up": (0, -1), "swipe_down": (0, 1)}.items():
        t = SwipeTracker(["peace"], two_fingertips, min_hand_lengths=0.6, window_s=0.6)
        out = []
        for k in range(8):
            step = 0.02 * k  # physical distance, in frame heights (~0.7 hand lengths total)
            # Hand drawn with the right shape on a wide image: x squashed by the aspect ratio.
            lms = [P(0.5 + (p.x - 0.5) / aspect + dx * step / aspect, p.y + dy * step)
                   for p in pts("peace", (0.5, 0.6))]
            out.append(t.update(lms, "peace", k / FPS, aspect))
        assert direction in out, (direction, out)


def test_windup_before_flick():
    """A small backswing to the left before flicking right still counts."""
    t = SwipeTracker(["peace"], two_fingertips, min_hand_lengths=0.6, window_s=0.6)
    xs = [0.5, 0.49, 0.47, 0.46] + [0.46 + k * 0.025 for k in range(1, 7)]
    out = [t.update(pts("peace", (x, 0.7)), "peace", k / FPS) for k, x in enumerate(xs)]
    assert "swipe_right" in out, out


def test_slow_drift_is_not_a_swipe():
    t = SwipeTracker(["peace"], two_fingertips, min_hand_lengths=0.6, window_s=0.6)
    out = [t.update(pts("peace", (0.5, 0.7 - k * 0.003)), "peace", k / FPS) for k in range(60)]
    assert not any(out)


def test_smooth_scroller_delivers_everything():
    s, r = SmoothScroller(), FakeRunner()
    s.add(-6)
    for _ in range(30):
        s.update(r)
    assert abs(r.scrolled + 6) < 0.06 and s.pending == 0


# All five fingertips bunched together ("beak"), upright hand, wrist at the origin.
TIP = (-0.02, -0.36)
MCPS = [(-0.06, -0.18), (-0.02, -0.20), (0.02, -0.19), (0.06, -0.16)]
OFFS = [(-0.012, 0.004), (0.0, -0.012), (0.012, 0.0), (0.008, 0.012)]


def _beak():
    out = [(0.0, 0.0), (-0.05, -0.04), (-0.09, -0.08), (-0.07, -0.22), (TIP[0] - 0.014, TIP[1] + 0.012)]
    for (mx, my), (ox, oy) in zip(MCPS, OFFS):
        tx, ty = TIP[0] + ox, TIP[1] + oy
        out += [(mx, my), (mx + (tx - mx) * 0.4, my + (ty - my) * 0.45),
                (mx + (tx - mx) * 0.75, my + (ty - my) * 0.75), (tx, ty)]
    return out


BEAK = _beak()


def pinching_hand(at):
    """Full pinch: all five fingertips together."""
    return [P(x, y) for x, y in transform(BEAK, at=at)]


def test_two_hand_zoom():
    z, r = TwoHandZoom(step=0.08, hold_frames=3), FakeRunner()
    for _ in range(3):
        active, ev = z.update([pinching_hand((0.4, 0.6)), pinching_hand((0.6, 0.6))], r)
    assert active and ev == "start"
    # pull the hands apart
    for k in range(1, 11):
        z.update([pinching_hand((0.4 - k * 0.02, 0.6)), pinching_hand((0.6 + k * 0.02, 0.6))], r)
    for _ in range(5):
        z.update([pinching_hand((0.2, 0.6)), pinching_hand((0.8, 0.6))], r)
    ins = [n for kind, n in r.events if kind == "zoom"]
    assert len(ins) >= 6 and all(n == 1 for n in ins), r.events
    r.events.clear()
    # push them back together
    for k in range(1, 11):
        z.update([pinching_hand((0.2 + k * 0.02, 0.6)), pinching_hand((0.8 - k * 0.02, 0.6))], r)
    outs = [n for kind, n in r.events if kind == "zoom"]
    assert outs and all(n == -1 for n in outs)
    # let go with one hand -> zoom ends
    evs = [z.update([pinching_hand((0.4, 0.6)), pts("open_palm", (0.6, 0.6))], r)[1] for _ in range(4)]
    assert evs[-1] == "stop" and not z.active


def test_full_pinch_ratio_shapes():
    assert full_pinch_ratio(pinching_hand((0.5, 0.6))) < 0.4
    assert full_pinch_ratio(pts("pinch", (0.5, 0.6))) > 0.6  # thumb + index only (OK sign)
    assert full_pinch_ratio(pts("open_palm", (0.5, 0.6))) > 0.5
    assert full_pinch_ratio(pts("fist", (0.5, 0.6))) == float("inf")


def test_thumb_index_pinch_no_longer_triggers():
    v, z, r = PinchVolume(hold_frames=3), TwoHandZoom(hold_frames=3), FakeRunner()
    for _ in range(10):
        assert v.update([pts("pinch", (0.5, 0.6))], r) == (False, None)
        assert z.update([pts("pinch", (0.4, 0.6)), pts("pinch", (0.6, 0.6))], r) == (False, None)
    for _ in range(10):  # a fist doesn't either
        assert v.update([pts("fist", (0.5, 0.6))], r) == (False, None)


def test_one_hand_pinch_does_not_zoom():
    z, r = TwoHandZoom(), FakeRunner()
    for _ in range(10):
        active, _ = z.update([pinching_hand((0.5, 0.6))], r)
    assert not active and not r.events


def test_alt_tab_toggle():
    a, r = AltTabToggle(auto_close_s=3), FakeRunner()
    a.toggle(r, now=0)
    assert r.events == [("down", "alt"), ("press", "tab")] and "alt" in r.held
    a.move(1, r)
    a.move(-1, r)
    assert r.events[2:] == [("press", "tab"), ("hotkey", "shift", "tab")]
    a.toggle(r, now=1)
    assert "alt" not in r.held and not a.is_open


def test_alt_tab_released_when_hand_leaves():
    a, r = AltTabToggle(auto_close_s=3), FakeRunner()
    a.toggle(r, now=0)
    a.update(False, r, now=1)
    assert "alt" in r.held
    assert a.update(False, r, now=3.5) is not None and "alt" not in r.held


def test_pinch_volume_slider():
    v, r = PinchVolume(step=0.035, hold_frames=3, presses_per_step=1), FakeRunner()
    for _ in range(3):
        active, ev = v.update([pinching_hand((0.5, 0.6))], r)
    assert active and ev == "start"
    for k in range(1, 11):  # move up 0.15 -> ~4 steps louder
        v.update([pinching_hand((0.5, 0.6 - k * 0.015))], r)
    for _ in range(5):
        v.update([pinching_hand((0.5, 0.45))], r)
    ups = r.events.count(("press", "volumeup"))
    assert 3 <= ups <= 5 and ("press", "volumedown") not in r.events, r.events
    r.events.clear()
    for k in range(1, 11):  # back down -> quieter
        v.update([pinching_hand((0.5, 0.45 + k * 0.015))], r)
    assert r.events.count(("press", "volumedown")) >= 3
    evs = [v.update([pts("open_palm", (0.5, 0.6))], r)[1] for _ in range(4)]
    assert evs[-1] == "stop" and not v.active


def test_pinch_volume_presses_five_times_per_step():
    v, r = PinchVolume(step=0.035, hold_frames=3), FakeRunner()
    for _ in range(3):
        v.update([pinching_hand((0.5, 0.6))], r)
    for k in range(1, 6):
        v.update([pinching_hand((0.5, 0.6 - k * 0.01))], r)
    for _ in range(5):
        v.update([pinching_hand((0.5, 0.55))], r)
    assert v.level == 1 and r.events.count(("press", "volumeup")) == 5, r.events


def test_pinch_volume_stays_off_for_two_hand_pinch():
    v, r = PinchVolume(hold_frames=3), FakeRunner()
    for _ in range(10):
        active, _ = v.update([pinching_hand((0.4, 0.6)), pinching_hand((0.6, 0.6))], r)
    assert not active and not r.events


def test_still_pinch_does_not_change_volume():
    v, r = PinchVolume(hold_frames=3), FakeRunner()
    for _ in range(40):
        v.update([pinching_hand((0.5, 0.6))], r)
    assert not r.events


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
