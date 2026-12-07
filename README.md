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

## Step 2: control things with gestures

```bash
python tracker.py --dry-run      # try it first: shows gestures, only prints actions
python tracker.py                # actually run the actions
python tracker.py --mouse        # point to move the cursor, pinch to click
python tracker.py --camera 1     # use a different webcam
```

Press `q` or `Esc` in the preview window to quit. In the preview, green fingertips are
fingers the tracker sees as extended and red ones are folded, which helps when a gesture
isn't recognized.

## Gestures

| Gesture       | How                                   | Default action   |
|---------------|---------------------------------------|------------------|
| `fist`        | all fingers closed                    | play / pause     |
| `thumbs_up`   | fist, thumb up                        | volume up        |
| `thumbs_down` | fist, thumb down                      | volume down      |
| `rock`        | index + pinky up                      | mute             |
| `peace`       | index + middle up                     | prints a message |
| `point`       | index up (moves the cursor in mouse mode) | none         |
| `pinch`       | thumb tip touches index tip (clicks in mouse mode) | none |
| `three`, `four`, `open_palm`, `call_me` | | none        |
| `swipe_left` / `swipe_right` | open palm, sweep sideways | previous / next track |
| `swipe_up` / `swipe_down`    | open palm, sweep up/down  | scroll           |

A static gesture fires once after you hold it for `hold_frames` frames. To repeat it,
drop the gesture and make it again. After any action there's a `cooldown_seconds` wait.

## Customizing actions (`config.json`)

```json
"peace":    {"type": "hotkey",  "keys": ["ctrl", "shift", "t"]},
"three":    {"type": "command", "command": "firefox https://example.com"},
"call_me":  {"type": "type",    "text": "On my way!"},
"four":     {"type": "key",     "key": "f5"},
"open_palm":{"type": "none"}
```

Action types: `key`, `hotkey`, `type`, `scroll`, `click`, `command`, `print`, `none`.
Key names follow pyautogui: `volumeup`, `volumedown`, `volumemute`, `playpause`,
`nexttrack`, `prevtrack`, `left`, `right`, `space`, `enter`, `esc`, `f1`–`f12`, `win`,
`command`, `ctrl`, `alt`, `shift`, letters, and so on.

Tuning:
- `hold_frames`: raise it if gestures trigger by accident, lower it to react faster.
- `pinch_threshold`: how close the fingertips must be to count as a pinch (relative to hand size).
- `swipe.min_distance`: how far (as a fraction of the frame width) a swipe must travel.
- `mouse_control.smoothing`: 0 means raw and jittery, 0.8 means very smooth but laggy.
- `mouse_control.frame_margin`: the inner area of the camera frame mapped to the whole screen.

Safety: pyautogui's fail-safe is on, so slamming the real mouse into a screen corner aborts.

## OS notes
- **macOS**: give your terminal Camera *and* Accessibility permission (System Settings → Privacy & Security) or key presses won't go through.
- **Linux**: needs an X11 session for pyautogui (on Wayland, log in with "Ubuntu on Xorg" or similar). Media keys depend on your desktop environment.
- **Windows**: works out of the box.

## Tests

```bash
python tests/test_gestures.py
```

## Files
- `hand_viewer.py`: tracking-only viewer (start here)
- `tracker.py`: camera loop, overlay, mouse control, and wiring
- `gestures.py`: gesture classification from landmarks, swipe detection, debouncing
- `actions.py`: runs the configured action
- `config.json`: your gesture → action mappings
