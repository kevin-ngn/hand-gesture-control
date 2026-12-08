"""Tests drag scrolling / swiping, two-hand zoom, Alt-Tab toggle and pinch volume."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from controls import (  # noqa: E402
    AltTabToggle,
    PinchVolume,
    DragTracker,
    MainHand,
    Momentum,
    Ratchet,
    TwoHandZoom,
)
from gestures import full_pinch_ratio, hand_size  # noqa: E402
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


HL = 0.2  # the synthetic hand is 0.2 frame-heights long (wrist to middle knuckle)


def run(t, frames, start=0):
    """frames: list of (gesture, (x, y) or None). Returns per-frame deltas."""
    out = []
    for k, (g, at) in enumerate(frames):
        lms = pts(g if g in CASES else "peace", at) if at is not None else None
        out.append(t.update(lms, g, (start + k) / FPS, aspect=1.0))
    return out


def still(n, at=(0.5, 0.6), g="peace"):
    return [(g, at)] * n


def move(n, a, b, g="peace"):
    return [(g, (a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)) for k in range(1, n + 1)]


def test_no_grab_without_holding_still():
    t = DragTracker(["peace"])
    out = run(t, move(30, (0.5, 0.8), (0.5, 0.3)))
    assert not any(out) and not t.engaged


def test_drag_up_follows_hand():
    t = DragTracker(["peace"])
    out = run(t, still(8) + move(15, (0.5, 0.6), (0.5, 0.3)))
    assert t.engaged and t.axis == "y"
    assert abs(sum(out) - (-0.3 / HL)) < 0.05  # moved 1.5 hand lengths up


def test_slow_drag_works_too():
    t = DragTracker(["peace"])
    out = run(t, still(8) + move(90, (0.5, 0.6), (0.5, 0.4)))  # 3 seconds
    assert abs(sum(out) - (-0.2 / HL)) < 0.05


def test_axis_locks_so_wobble_cannot_flip_it():
    t = DragTracker(["peace"])
    out = run(t, still(8) + move(10, (0.5, 0.6), (0.5, 0.45)) + move(10, (0.5, 0.45), (0.7, 0.44)))
    assert t.axis == "y" and abs(sum(out) - (-0.16 / HL)) < 0.05  # sideways part ignored


def test_hand_coming_back_after_letting_go_does_not_count():
    t = DragTracker(["peace"])
    out = run(t, still(8) + move(10, (0.5, 0.6), (0.5, 0.4)) + move(10, (0.5, 0.4), (0.5, 0.6), g="fist"))
    assert all(d <= 0 for d in out) and not t.engaged


def test_misread_frame_mid_drag_keeps_the_grab():
    t = DragTracker(["peace"])
    frames = still(8) + move(5, (0.5, 0.6), (0.5, 0.5)) + [("four", (0.5, 0.48))] + move(5, (0.5, 0.46), (0.5, 0.4))
    run(t, frames)
    assert t.engaged and t.axis == "y"


def test_lost_hand_does_not_jump():
    t = DragTracker(["peace"])
    out = run(t, still(8) + move(5, (0.5, 0.6), (0.5, 0.5)) + [("peace", None)] * 3 + still(5, (0.5, 0.2)))
    assert abs(sum(out) - (-0.1 / HL)) < 0.05  # the 0.3 jump while lost isn't counted


def test_sideways_drag_and_ratchet_steps():
    t, r = DragTracker(["peace"]), Ratchet(0.5)
    steps = [r.update(d) for d in run(t, still(8, (0.4, 0.6)) + move(20, (0.4, 0.6), (0.65, 0.6)))]
    assert t.axis == "x" and sum(steps) == 2  # 1.25 hand lengths right = 2 steps
    steps = [r.update(d) for d in run(t, move(20, (0.65, 0.6), (0.4, 0.6)), start=28)]
    assert sum(steps) == -2  # dragging back while still holding = back


def test_fling_glides_but_a_pause_does_not():
    t = DragTracker(["peace"])
    run(t, still(8) + move(6, (0.5, 0.6), (0.5, 0.3)) + [("fist", (0.5, 0.3))] * 10)
    assert t.release_velocity < -3  # fast upward fling
    t2 = DragTracker(["peace"])
    run(t2, still(8) + move(6, (0.5, 0.6), (0.5, 0.3)) + still(10, (0.5, 0.3)) + [("fist", (0.5, 0.3))] * 10)
    assert abs(t2.release_velocity) < 0.5


def test_momentum_decays_and_ignores_slow():
    m = Momentum()
    m.start(-5.0, now=0)
    total = sum(m.update(k / FPS) for k in range(1, 60))
    assert -2.0 < total < -0.5 and m.v == 0
    m.start(0.5, now=0)
    assert m.update(0.1) == 0


def test_suppress_drops_grab():
    t = DragTracker(["open_palm"])
    run(t, still(10, g="open_palm"))
    assert t.engaged
    t.suppress(0.5, now=10 / FPS)
    assert not t.engaged and not any(run(t, move(5, (0.5, 0.6), (0.5, 0.4), g="open_palm"), start=11))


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


def test_main_hand_sticks_to_the_same_hand():
    m = MainHand()
    a, b = pts("open_palm", (0.3, 0.7)), pts("open_palm", (0.7, 0.7), scale=1.05)
    first = m.pick([a, b], hand_size)
    assert first is b  # biggest to start with
    a2 = pts("open_palm", (0.3, 0.7), scale=1.1)  # now the other one is a bit bigger
    b2 = pts("open_palm", (0.72, 0.7))
    assert m.pick([a2, b2], hand_size) is b2  # but we stay with the same hand
    a3 = pts("open_palm", (0.3, 0.7), scale=1.8)  # clearly bigger (much closer) wins
    assert m.pick([a3, b2], hand_size) is a3
