"""Tests scroll / zoom / alt-tab modes by feeding synthetic hand movement."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from controls import AltTabMode, ModeManager, ScrollMode, ZoomMode  # noqa: E402
from gestures import classify  # noqa: E402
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


def pts(name, at=(0.5, 0.7)):
    return [P(x, y) for x, y in transform(CASES[name], scale=1.5, at=at)]


def manager():
    return ModeManager([ScrollMode(), ZoomMode(), AltTabMode()], hold_frames=3, release_frames=3)


def feed(m, r, frames):
    events = []
    for lms in frames:
        g = classify(lms) if lms else None
        _, ev = m.update(lms, g, r)
        if ev:
            events.append(ev)
    return events


def test_scroll_follows_hand():
    m, r = manager(), FakeRunner()
    ys = [0.7] * 4 + [0.7 - k * 0.02 for k in range(1, 11)] + [0.5] * 4  # hand moves up 0.2
    ev = feed(m, r, [pts("peace", (0.5, y)) for y in ys])
    assert ev == ["start:scroll"]
    assert 5 < r.scrolled <= 8.5, r.scrolled  # ~0.2 * 40 notches, upward
    ev = feed(m, r, [pts("open_palm")] * 3)
    assert ev == ["stop:scroll"] and m.active is None


def test_scroll_ignores_still_hand():
    m, r = manager(), FakeRunner()
    feed(m, r, [pts("peace")] * 30)
    assert r.scrolled == 0


def test_zoom_in_and_out():
    m, r = manager(), FakeRunner()
    base = pts("gun")
    feed(m, r, [base] * 4)
    assert m.active and m.active.name == "zoom"
    idx_tip = base[8]

    def with_thumb(frac):  # move thumb tip toward the index tip (frac=1 -> touching)
        p = list(base)
        t = base[4]
        p[4] = P(t.x + (idx_tip.x - t.x) * frac, t.y + (idx_tip.y - t.y) * frac)
        return p

    feed(m, r, [with_thumb(f / 10) for f in range(0, 9)] + [with_thumb(0.8)] * 6)
    outs = [n for kind, n in r.events if kind == "zoom"]
    assert outs and all(n == -1 for n in outs), r.events
    r.events.clear()
    feed(m, r, [with_thumb(0.8 - f / 10) for f in range(0, 9)] + [with_thumb(0.0)] * 6)
    ins = [n for kind, n in r.events if kind == "zoom"]
    assert ins and all(n == 1 for n in ins), r.events


def test_alt_tab_holds_alt_and_releases():
    m, r = manager(), FakeRunner()
    xs = [0.5] * 4 + [0.5 + k * 0.02 for k in range(1, 9)] + [0.66] * 4  # move right 0.16
    feed(m, r, [pts("three", (x, 0.7)) for x in xs])
    assert r.events[:2] == [("down", "alt"), ("press", "tab")]
    assert r.events.count(("press", "tab")) == 3  # opening tab + 2 steps of 0.07
    assert "alt" in r.held
    ev = feed(m, r, [pts("open_palm")] * 3)
    assert ev == ["stop:alt_tab"] and "alt" not in r.held


def test_hand_lost_releases_alt():
    m, r = manager(), FakeRunner()
    feed(m, r, [pts("three")] * 4 + [None] * 3)
    assert "alt" not in r.held and m.active is None


def test_brief_glitch_does_not_end_mode():
    m, r = manager(), FakeRunner()
    feed(m, r, [pts("three")] * 4 + [pts("open_palm")] * 2 + [pts("three")] * 2)
    assert m.active is not None and "alt" in r.held


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
