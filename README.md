# Hand Gesture Control

**Control your Windows PC with hand gestures through an ordinary webcam.** No special
hardware, no gloves, no cloud: everything runs locally on your computer.

Make a ✌️ and move it to scroll, pinch to change the volume or zoom, hold a finger to your
lips to mute, point to skip Spotify tracks. The app watches your hands with Google's
MediaPipe hand tracking (21 points per hand, up to two hands), recognises the hand shape
and movement, and presses the matching keys for you.

![The tracker window: hands, face and gesture shown live](docs/tracker.png)

## What it can do

| | |
|---|---|
| **Scroll** | Grab with ✌️ and drag up / down: the page follows your hand like on a phone |
| **Switch windows** | 3 fingers opens Alt-Tab, drag ✌️ left / right to pick, 3 fingers to switch |
| **Volume** | Pinch all five fingertips (🤌) and move up / down |
| **Zoom** | 🤌 with both hands, pull apart / push together |
| **Mute sound** | 🤫 finger on your lips |
| **Mute microphone** | ✋ hand over your mouth, with an on-screen "Microphone off / on" popup |
| **Spotify** | 🤘 opens / hides it; point left / right / up for previous / next / play-pause |
| **Swipes** | Open palm: arrow keys (slides, photos), Task View, show desktop |
| **Anything else** | Map gestures to your own keys, shortcuts or programs in `config.json` |

Plus: labelled boxes around hands, phones, earrings and faces (your registered face is
labelled ADMIN), and a pin button to keep the window on top. The full list of gestures is in [CONTROLS.md](CONTROLS.md).

## How it works

1. **Camera**: frames are read in a background thread at 30 fps.
2. **Hand tracking**: MediaPipe's hand landmarker finds 21 joints per hand on a shrunk copy
   of each frame (fast), and the results are drawn on the full-size picture.
3. **Gestures**: which fingers are straight, how far fingertips are from each other and
   where the hand moves are turned into gestures. Distances are measured in hand lengths,
   so it works whether you sit close to the camera or far away.
4. **Safety against accidents**: every command needs a deliberate action: hold a pose still
   to "grab" before dragging, hold a sign for half a second, all five fingertips for a pinch.
   Scrolling and swiping lock to one direction per drag and ignore your hand moving back.
5. **Faces**: OpenCV's YuNet model finds faces for the mute signs (which need to know where
   your mouth is), and SFace recognises your registered face for the ADMIN label.
6. **Actions**: keys and scrolling go through pyautogui; volume, media and microphone use
   Windows' own audio controls.

**Privacy**: video never leaves your computer and nothing is recorded. Your registered face
is stored only as numbers in `models/admin_face.npy` on your PC, which is never uploaded.

## Quick start (Windows)

You need a webcam and [Python 3.12](https://www.python.org/downloads/) (or
`winget install Python.Python.3.12`). In PowerShell:

```bash
git clone https://github.com/kevin-ngn/hand-gesture-control.git
cd hand-gesture-control
py -3.12 -m pip install -r requirements.txt
py -3.12 tracker.py
```

The first start downloads the hand and face models (about 50 MB). Press `c` to pause
commands and `q` to quit. Optionally press `e` while you're alone in front of the camera
to register your face, so its box is labelled ADMIN.

Not sure yet? `py -3.12 hand_viewer.py` only shows the tracking and never sends any input,
and `py -3.12 tracker.py --dry-run` shows what each gesture would do without doing it.

macOS and Linux mostly work too (see [OS notes](#os-notes)); the mic mute, Spotify and
popup features are Windows-only.

## Step 1: see your hands tracked

```bash
py -3.12 hand_viewer.py
```

This opens a live window that tracks up to two hands and draws the 21 joints of each one. Each hand is labeled Left or Right. A side panel shows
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
py -3.12 tracker.py --dry-run      # try it first: shows what would happen, sends nothing
py -3.12 tracker.py                # real commands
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
- A **microphone popup** appears at the bottom of the screen whenever the mic is muted or
  unmuted, by the sign or any other way (headset button, Windows, another app). It stays on
  top, doesn't take focus and clicks go through it. `mic_popup.enabled: false` turns it off.
- Mic mute needs `pycaw` (it's in requirements.txt): `py -3.12 -m pip install pycaw`. It mutes
  your default microphone in Windows, so Discord, Teams, Zoom, etc. all stop hearing you.
  The banner shows **MIC OFF** / **MIC ON**.

### Mouse mode (optional)

`py -3.12 tracker.py --mouse`: point with your index finger to move the cursor, and pinch thumb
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
py -3.12 -m pip install pytest
py -3.12 -m pytest tests
```

The tests use synthetic hands, so they need no camera.

## Files
- `hand_viewer.py`: tracking-only viewer (start here)
- `tracker.py`: gesture control app (commands, HUD, mouse control)
- `controls.py`: grab-and-drag (scroll / swipes), two-hand zoom, Alt-Tab toggle, pinch volume
- `spotify.py`: pointing direction and the "is Spotify visible" check
- `signs.py`: face signs (finger on lips, hand over mouth) and the mouth finder
- `hand_model.py`: downloads and loads the hand model
- `camera.py`: threaded webcam capture, process priority
- `detectors.py`: identification boxes (objects, faces), window pin
- `mic.py`: Windows microphone mute and the on-screen popup
- `detectors/`: the object model; `tools/build_object_model.py` rebuilds it
- `gestures.py`: gesture classification from landmarks, five-finger pinch, debouncing
- `actions.py`: sends keys / scroll / clicks and runs configured actions
- `config.json`: your gesture → action mappings

## Licence

This project is licensed under the **GNU Affero General Public License v3.0** (AGPL-3.0),
see [LICENSE](LICENSE). You may use, change and share it; if you share a changed version,
or run it as a service for others, you must publish your source code under the same licence.

## Credits

- Hand tracking: [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache 2.0); the
  hand model is downloaded from Google on first run.
- Face detection and recognition: [OpenCV Zoo](https://github.com/opencv/opencv_zoo) YuNet and
  SFace (downloaded on first run).
- Object boxes: Ultralytics [YOLOE](https://github.com/ultralytics/ultralytics), exported to
  ONNX in `detectors/objects_yoloe.onnx`. That model is licensed **AGPL-3.0**.
