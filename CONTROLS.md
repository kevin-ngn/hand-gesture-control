# All controls

Run `py -3.12 tracker.py`. Every gesture is mirrored like a mirror: your right is the screen's right.

**Only the ADMIN (your registered face) can give commands.** Your face must be in view;
others' hands are ignored. The top bar says LOCKED when it isn't you. `--anyone` turns this off.

## Moving controls (follow your hand)

| Control | How to do it | What happens |
|---|---|---|
| **Volume slider** | Pinch **all five fingertips together** on **one hand** (🤌), hold briefly, then move the hand **up / down** | Louder / quieter (about 10% per step). Let go of the pinch to stop. |
| **Zoom** | Pinch **all five fingertips together** on **both hands** (🤌🤌), then pull hands **apart / together** | Zoom in / out (Ctrl + mouse wheel). Let go of either pinch to stop. |
| **Scroll** | ✌️ index + middle finger: **hold still to grab**, then move **up / down** | The page follows your hand (like a phone). Let go mid-movement and it glides on. Drop ✌️ to let go. |

## Alt-Tab (window switching)

| Step | How to do it |
|---|---|
| 1. Open the switcher | Hold up **3 fingers** (index, middle, ring) |
| 2. Pick a window | **Grab with ✌️, move left / right**: each half hand-length = one window (or swipe an open palm) |
| 3. Switch to it | Hold up **3 fingers** again |

If your hand leaves the camera for 3 seconds while it's open, it switches automatically.

## Swipes with an open palm

🖐 Hold your open hand still for a moment to grab, then move it about one hand length.
One swipe per grab: drop the hand (or make a fist) and grab again for the next one.

| Swipe | What happens |
|---|---|
| Left / right | ← / → arrow keys (slides, photos, video seeking) |
| Up | Task View (Win + Tab) |
| Down | Show desktop (Win + D) |

## Mute signs (face in view, hold about half a second)

| Sign | What happens |
|---|---|
| 🤫 **Index finger up against your lips** ("shh") | Sound mute / unmute |
| ✋ **Flat hand covering your mouth** | Microphone mute / unmute (all apps). A popup shows **Microphone off / on** |

## Hold gestures (fire once per hold)

| Gesture | What happens |
|---|---|
| 🤘 index + pinky ("music" sign) | Open Spotify (or bring it to the front). If Spotify is already the active window, it hides (minimises) it instead |

## Spotify (only while a Spotify window is open and visible on screen)

Point with your **index finger** and hold it for half a second:

| Point | What happens |
|---|---|
| 👈 Left | Previous track |
| 👉 Right | Next track |
| ☝️ Straight up (centre) | Play / pause |

Pointing does nothing when Spotify is closed, minimised or completely hidden behind other
windows. Commands go to Spotify itself, not to other players. Pointing up next to your
mouth is the 🤫 mute sign, not play/pause.

## Identification boxes & pin (in `tracker.py` and the viewer)

| Key | What happens |
|---|---|
| `p` | **Pin**: keep the window on top of all other windows (press again to unpin) |
| `b` | Identification boxes on / off |
| `e` | Register **you** as ADMIN: look at the camera alone for ~2 seconds |
| `x` | Forget the ADMIN face |

Boxes: **hand (Left/Right)** blue · **cell phone** purple · **earring** gold ·
**ADMIN** thick red (you) · **person** grey (anyone else). Boxes update a few times a second.
Your registered face is shared by both apps. `--no-boxes` starts without boxes (saves CPU).

## Keyboard (click the camera window first)

| Key | What happens |
|---|---|
| `c` | Commands on / off (tracking keeps running) |
| `n` | Show landmark numbers |
| `q` or `Esc` | Quit |

## On screen

- **Top bar:** commands on/off, the gesture it currently sees, camera / tracking frame rate.
- **Colored banner:** shows the active control (VOLUME, ZOOM, ALT-TAB, SCROLL).
- **Drag meter** (bottom-right cross): "hold still to grab", then shows which way and how far you are dragging.
- **Log** (bottom-left): the last commands sent.

## Optional: mouse mode

`py -3.12 tracker.py --mouse`: point your index finger to move the cursor, and pinch to click.
In mouse mode, pinch means click, so the pinch volume slider is turned off.

## Spare gestures (no command yet; set one in `config.json` → `"actions"`)

`point` (index only), `gun` (thumb + index "L"), `four` (four fingers, thumb tucked),
`call_me` (thumb + pinky), `thumbs_up`, `thumbs_down`, and ✌️ drag steps left/right while Alt-Tab is closed
(`two_finger_left` / `two_finger_right`).
