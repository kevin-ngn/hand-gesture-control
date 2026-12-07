# Hand Gesture Control

Tracks your hand through the webcam (MediaPipe Hand Landmarker) and runs an action
whenever you make a gesture: media keys, shortcuts, shell commands, scrolling, or
moving the mouse pointer with your finger.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The hand model (~8 MB) downloads into `models/` the first time you run it.

## Step 1: see your hands tracked

```bash
python hand_viewer.py
```

This opens a live window that tracks up to two hands and draws the 21 joints of each one,
with a separate color for each finger. Each hand is labeled Left or Right. A side panel shows
which fingers are up, the pinch distance and the recognized gesture, and fingertip trails
show how your fingers move. It runs no actions, so it's safe to just play with.

Keys: `n` landmark numbers · `t` trails · `i` info panel · `m` mirror · `s` screenshot · `q` quit.
Options: `--camera 1`, `--hands 1`, `--width 640 --height 480` (lower resolution means higher FPS on slow machines).

## Step 2: control your PC with gestures

```bash
python tracker.py --dry-run      # try it first: shows what would happen, sends nothing
python tracker.py                # real commands
```

In the window: `c` turns commands on/off (handy when you need your hands for something
else), `n` shows landmark numbers, `q` quits. The top bar shows the current gesture, and a
colored banner appears while a scroll, zoom or Alt-Tab mode is active.

### Continuous controls (follow your hand)

| Command | Gesture | How |
|---|---|---|
| **Scroll** | ✌️ index + middle up | Hold it briefly, then move your hand up or down and the page follows like a trackpad. Change the gesture to stop. |
| **Zoom** | 🤏 "L": thumb + index out | Spread thumb and index apart to zoom in, bring them together to zoom out (Ctrl + wheel, works in browsers, Office, Explorer, Photos). |
| **Alt-Tab** | 3 fingers (index, middle, ring) | Opens the window switcher. Move your hand right or left to pick a window, then **open your hand** to switch to it. |

### Quick gestures

| Gesture | Default command |
|---|---|
| Open palm, quick swipe left / right | ← / → arrow keys (slides, photos, video seeking) |
| Open palm, swipe up | Task View (Win+Tab) |
| Open palm, swipe down | Show desktop (Win+D) |
| ✊ fist (hold) | play / pause |
| 👍 / 👎 | volume up / down |
| 🤘 index + pinky | mute |

One-shot gestures fire once per hold; to repeat, drop the gesture and make it again.

### Mouse mode (optional)

`python tracker.py --mouse`: point with your index finger to move the cursor, and pinch thumb
and index to click.

## Customizing (`config.json`)

**Continuous modes** (`"modes"`):
- `scroll.sensitivity`: notches per full camera height of movement (default 40). Set `invert: true` for "natural" direction.
- `zoom.step`: how far your fingers must move per zoom step (smaller means more sensitive).
- `alt_tab.step`: how far your hand moves per window (fraction of frame width).
- Each mode has `enabled` and `gesture` (any gesture name from the list below).

**Quick gestures** (`"actions"`): map any gesture or swipe to a command:

```json
"swipe_left":  {"type": "hotkey",  "keys": ["alt", "left"]},
"swipe_right": {"type": "hotkey",  "keys": ["alt", "right"]},
"call_me":     {"type": "command", "command": "start chrome"},
"four":        {"type": "key",     "key": "f5"},
"rock":        {"type": "type",    "text": "On my way!"}
```

(Alt+Left / Alt+Right are browser back / forward; `ctrl+tab` switches browser tabs.)

Gesture names: `open_palm`, `fist`, `point`, `gun`, `peace`, `three`, `four`, `thumbs_up`,
`thumbs_down`, `rock`, `call_me`, `pinch`, `swipe_left`, `swipe_right`, `swipe_up`, `swipe_down`.
Action types: `key`, `hotkey`, `type`, `scroll`, `click`, `command`, `print`, `none`.
Key names follow pyautogui (`volumeup`, `playpause`, `left`, `win`, `ctrl`, `f5`, letters...).

Tuning:
- `hold_frames`: raise it if gestures trigger by accident, lower it to react faster.
- `cooldown_seconds`: minimum time between quick commands.
- `swipe.min_distance`: how far (fraction of frame width) a swipe must travel.

Safety: Alt is always released when a mode ends, your hand leaves the frame, you press `c`,
or the app closes. pyautogui's fail-safe is on: slamming the real mouse into a screen corner aborts.

## OS notes
- **macOS**: give your terminal Camera *and* Accessibility permission (System Settings → Privacy & Security) or key presses won't go through.
- **Linux**: needs an X11 session for pyautogui (on Wayland, log in with "Ubuntu on Xorg" or similar). Media keys depend on your desktop environment.
- **Windows**: works out of the box.

## Tests

```bash
python tests/test_gestures.py
python tests/test_controls.py
```

## Files
- `hand_viewer.py`: tracking-only viewer (start here)
- `tracker.py`: gesture control app (commands, HUD, mouse control)
- `controls.py`: continuous scroll / zoom / Alt-Tab modes
- `hand_model.py`: downloads and loads the hand model
- `gestures.py`: gesture classification from landmarks, swipe detection, debouncing
- `actions.py`: sends keys / scroll / clicks and runs configured actions
- `config.json`: your gesture → action mappings
