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

Keys: `p` pin on top · `b` boxes · `e` register admin face · `x` forget it · `n` landmark numbers · `t` trails · `i` info panel · `m` mirror · `s` screenshot · `q` quit.
Options: `--camera 1`, `--hands 1`, `--fps 60`, `--window-width 1600`.

### Identification boxes and pin

Both the viewer and `tracker.py` draw labeled boxes: **hands**, **cell phone**, **earring**, and
faces: **ADMIN** for you, **person** for anyone else.

- Press `e` once while you're alone in view to register your face as ADMIN (it takes ~5
  samples over a couple of seconds). It refuses if two faces are visible or if the face
  doesn't match. `x` forgets it. Your face data is saved only on this PC
  (`models/admin_face.npy`, never uploaded to git). This labels faces; it's **not** a security lock.
- Press `p` to **pin** the window on top of other windows. `b` turns the boxes off.
- Earrings are searched for around each face, where they're bigger in the image.
  Small studs are hard to see: good light and being close to the camera help.
- The face models (~40 MB) download on first start. `--no-boxes` starts without them.
- To look for other things, see `tools/build_object_model.py`.

The object model is Ultralytics YOLOE (AGPL-3.0), exported to ONNX so it runs with OpenCV alone.

## Step 2: control your PC with gestures

```bash
python tracker.py --dry-run      # try it first: shows what would happen, sends nothing
python tracker.py                # real commands
```

In the window: `c` turns commands on/off (handy when you need your hands for something
else), `n` shows landmark numbers, `q` quits. The top bar shows the current gesture, and a
colored banner appears while a scroll, zoom or Alt-Tab mode is active.

### Gestures

The full list is in [CONTROLS.md](CONTROLS.md).


| Command | Gesture |
|---|---|
| **Scroll** | ✌️ index + middle finger: **hold still a moment to grab**, then move your hand up / down. The page follows your hand like dragging on a phone, and glides on if you let go mid-movement. Drop the ✌️ to let go. `natural_scrolling: false` reverses it. |
| **Alt-Tab** | Show **3 fingers** to open the window switcher (Alt stays held). **Grab with ✌️ and move left/right**: every half hand-length is one window. Show **3 fingers again** to switch. |
| **Zoom** | **Both hands**: pinch all five fingertips together (🤌) on each hand, then **pull your hands apart** to zoom in or **push them together** to zoom out. Let go of either pinch to stop. (Ctrl + wheel: browsers, Office, Explorer, Photos.) |
| **Volume** | Pinch all five fingertips together (🤌) on **one hand**, then move it up (louder) or down (quieter), about 10% per step. Let go to stop. |
| **Mute sound** | 🤫 Hold your **index finger up against your lips** ("shh"). Toggles mute. |
| **Mute microphone** | ✋ **Cover your mouth with a flat hand**. Toggles the mic for every app (Windows). |
| **Open / hide Spotify** | 🤘 index + pinky (hold). Opens Spotify or brings it to the front; if it is already in front, hides it. |
| **Spotify tracks** | ☝️ Point **left** = previous, **right** = next, **up** = play / pause. Hold ½ s. Only while Spotify is visible on screen. |
| Open palm swipe left / right | 🖐 hold still to grab, then move ~a hand length: ← / → arrow keys (slides, photos, video) |
| Open palm swipe up / down | Same, up / down: Task View (Win+Tab) / show desktop (Win+D). One swipe per grab. |

Scrolling and swiping are **grab and drag**, not flicks: nothing happens until you've held the
pose still for a moment, so moving your hand around doesn't trigger anything. Each drag locks to
the first direction you move (up/down or left/right), so a wobbly hand can't flip it, and
movement after you drop the pose (bringing your hand back) is ignored. Slow movements work.
The meter (bottom-right cross) shows "hold still to grab", then how far you've dragged. Hold gestures fire once per hold; to repeat, drop the gesture and make it again.

Notes:
- Scroll and zoom go to the window **under the mouse pointer**; arrow keys go to the **active**
  window (click it once first). Volume, mute, play/pause, Alt-Tab and Task View work anywhere.
- If Alt-Tab is open and your hand leaves the camera for 3 seconds, it lets go of Alt automatically.
- The two mute signs need your **face in view**: the app finds your mouth with a small face
  detector. Hold the sign for about half a second (an orange "hold to mute" bar fills up);
  it fires once, so take your hand away before doing it again. Open-palm swipes are paused
  while your hand is up by your face, so reaching for your mouth doesn't swipe.
- **Only the ADMIN gives commands.** The app checks faces all the time; commands only work
  while your registered face is in view (it remembers you for 3 seconds, e.g. while your
  hand covers your mouth). If other people are in view, only the hands nearest your face
  count. The top bar shows **LOCKED: ...** with the reason otherwise. Register with `e`;
  start with `--anyone` (or set `"admin_only": false`) to let everyone use it.
- A **microphone popup** appears at the bottom of the screen whenever the mic is muted or
  unmuted, by the sign or any other way (headset button, Windows, another app). It stays on
  top, doesn't take focus and clicks go through it. `mic_popup.enabled: false` turns it off.
- Mic mute needs `pycaw` (it's in requirements.txt): `py -3.12 -m pip install pycaw`. It mutes
  your default microphone in Windows, so Discord, Teams, Zoom, etc. all stop hearing you.
  The banner shows **MIC OFF** / **MIC ON**.

### Mouse mode (optional)

`python tracker.py --mouse`: point with your index finger to move the cursor, and pinch thumb
and index to click.

## Customizing (`config.json`)

- `two_finger_drag.scroll_notches_per_hand_length`: scroll speed: wheel notches per hand length moved (default 10).
- `two_finger_drag.hold_seconds`: how long to hold ✌️ still to grab (default 0.2). `palm_swipe.hold_seconds` is the same for the open palm (0.3).
- `two_finger_drag.step_hand_lengths`: left/right distance per step, in hand lengths (default 0.5).
- `two_finger_drag.momentum`: glide after letting go mid-movement (default on).
- `two_finger_drag.natural_scrolling`: `true` = phone style (page follows hand), `false` = reversed.
- `palm_swipe.min_hand_lengths`: how far to move an open palm for a swipe (default 0.8).
- `two_hand_zoom.step`: how far your hands move per zoom step (smaller means faster zoom).
- `alt_tab.toggle_gesture` / `auto_close_seconds`.
- `full_pinch_threshold`: how close the five fingertips must be to count as a pinch for volume / zoom (default 0.4; bigger = easier).
- `pinch_volume.step`: how far you move per volume step (smaller = faster). `presses_per_step`: volume key presses per step (each is ~2%; default 5 = ~10%). `enabled: false` turns it off.
- `spotify_pointing.hold_seconds`: how long to hold a point (default 0.5). `enabled: false` turns it off.
- `face_signs.hold_seconds`: how long to hold a mute sign (default 0.4). `enabled: false` turns both off.

**Commands** (`"actions"`): map any gesture to a command. Besides the gesture names, you can
map `finger_on_lips`, `hand_over_mouth`, `swipe_left/right/up/down` (open palm) and `two_finger_left/right`
(✌️ dragged left/right when Alt-Tab is closed, one per step). For example:

```json
"two_finger_left":  {"type": "hotkey",  "keys": ["alt", "left"]},
"two_finger_right": {"type": "hotkey",  "keys": ["alt", "right"]},
"call_me":          {"type": "command", "command": "start chrome"},
"four":             {"type": "key",     "key": "f5"}
```

(Alt+Left / Alt+Right are browser back / forward; `ctrl+tab` switches browser tabs.)

Gesture names: `open_palm`, `fist`, `point`, `gun`, `peace`, `three`, `four`, `thumbs_up`,
`thumbs_down`, `rock`, `call_me`, `pinch`.
Action types: `key`, `hotkey`, `type`, `scroll`, `click`, `command`, `mic_mute`, `print`, `none`.
Key names follow pyautogui (`volumeup`, `volumemute`, `playpause`, `left`, `win`, `ctrl`, `f5`, letters...).

**Camera & speed:**
- `camera_width` / `camera_height` / `camera_fps`: requested camera mode (default 1280×720 at 30 fps).
  Your webcam gives the closest mode it supports.
- `camera_mjpg`: ask for the compressed MJPG format, which many webcams need for 60 fps. Set it to `false` if the image looks wrong.
- `detect_width`: tracking runs on a copy shrunk to this width (default 640), so the camera size doesn't slow it down.
- `window_width`: starting window size; you can also drag the window edges.
- The top-right shows **cam X / track Y fps**. If *track* is much lower than *cam*, your PC is the
  limit (close heavy apps or lower `camera_width`). If *cam* is low (~30 or less), the webcam is the
  limit: more light helps, because many webcams drop their frame rate in dim rooms.
- The app asks Windows for high process priority on start.

Tuning: `hold_frames` (raise it if hold gestures trigger by accident), `cooldown_seconds`
(minimum time between hold commands).

Safety: Alt is always released when Alt-Tab closes, you press `c`, or the app quits.
pyautogui's fail-safe is on: slamming the real mouse into a screen corner aborts.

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
- `controls.py`: grab-and-drag (scroll / swipes), two-hand zoom, Alt-Tab toggle, pinch volume
- `spotify.py`: pointing direction and the "is Spotify visible" check
- `signs.py`: face signs (finger on lips, hand over mouth) and the mouth finder
- `hand_model.py`: downloads and loads the hand model
- `camera.py`: threaded 60 fps webcam capture, process priority
- `detectors.py`: identification boxes (objects, admin face), window pin
- `detectors/`: the object model; `tools/build_object_model.py` rebuilds it
- `gestures.py`: gesture classification from landmarks, swipe detection, debouncing
- `actions.py`: sends keys / scroll / clicks and runs configured actions
- `config.json`: your gesture → action mappings
