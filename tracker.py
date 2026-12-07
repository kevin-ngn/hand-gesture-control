"""Hand gesture control: tracks your hand with the webcam and turns gestures into commands.

Usage:
    python tracker.py                 # run with config.json
    python tracker.py --dry-run       # recognise gestures but only print commands
    python tracker.py --mouse         # also control the mouse pointer with your finger
    python tracker.py --config my.json --camera 1

Keys in the window:  c  commands on/off   n  landmark numbers   q / Esc  quit
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp

from actions import ActionRunner
from controls import ModeManager, build_modes
from gestures import INDEX_TIP, WRIST, GestureStabilizer, SwipeDetector, classify
from hand_model import create_landmarker
from hand_viewer import draw_hand, label

HERE = Path(__file__).resolve().parent

MODE_COLOURS = {"scroll": (60, 200, 60), "zoom": (0, 200, 255), "alt_tab": (230, 140, 30)}


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class MouseController:
    """Moves the pointer with the index fingertip; smoothed to cut jitter."""

    def __init__(self, gui, smoothing: float, margin: float):
        self.gui = gui
        self.smoothing = smoothing
        self.margin = margin
        self.screen_w, self.screen_h = gui.size()
        self._pos: tuple[float, float] | None = None

    def move(self, x: float, y: float) -> None:
        m = self.margin
        # Map the inner part of the camera frame to the full screen,
        # so you can reach the edges without your hand leaving the frame.
        nx = min(max((x - m) / (1 - 2 * m), 0.0), 1.0)
        ny = min(max((y - m) / (1 - 2 * m), 0.0), 1.0)
        target = (nx * (self.screen_w - 1), ny * (self.screen_h - 1))
        if self._pos is None:
            self._pos = target
        else:
            a = self.smoothing
            self._pos = (self._pos[0] * a + target[0] * (1 - a), self._pos[1] * a + target[1] * (1 - a))
        self.gui.moveTo(*self._pos, _pause=False)

    def reset(self) -> None:
        self._pos = None


def draw_hud(frame, gesture, mode, commands_on, log, fps, dry_run):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 44), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    state = "COMMANDS ON" if commands_on else "COMMANDS OFF (press c)"
    if dry_run and commands_on:
        state += " - dry run"
    label(frame, state, (12, 29), 0.65, (120, 255, 120) if commands_on else (80, 80, 255), 2)
    state_w = cv2.getTextSize(state, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0][0]
    label(frame, f"gesture: {gesture or '-'}", (max(int(w * 0.42), state_w + 40), 29), 0.65)
    label(frame, f"{fps:.0f} fps", (w - 85, 29), 0.55, (200, 200, 200))

    if mode is not None:
        colour = MODE_COLOURS.get(mode.name, (255, 255, 255))
        cv2.rectangle(frame, (0, 44), (w, 84), colour, -1)
        label(frame, mode.status, (12, 72), 0.75, (255, 255, 255), 2)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), colour, 6)

    for n, line in enumerate(reversed(log[-4:])):
        label(frame, line, (12, h - 14 - n * 26), 0.6, (0, 255, 255), 1)


def main() -> int:
    ap = argparse.ArgumentParser(description="Control your computer with hand gestures.")
    ap.add_argument("--config", type=Path, default=HERE / "config.json")
    ap.add_argument("--camera", type=int, help="camera index (overrides config)")
    ap.add_argument("--dry-run", action="store_true", help="only print commands, don't run them")
    ap.add_argument("--mouse", action="store_true", help="enable mouse control")
    ap.add_argument("--no-preview", action="store_true", help="don't show the camera window")
    args = ap.parse_args()

    cfg = load_config(args.config)
    actions_cfg: dict = cfg.get("actions", {})
    mouse_cfg = cfg.get("mouse_control", {})
    swipe_cfg = cfg.get("swipe", {})
    modes_cfg = cfg.get("modes", {})

    runner = ActionRunner(dry_run=args.dry_run)
    modes = ModeManager(
        build_modes(modes_cfg), modes_cfg.get("hold_frames", 5), modes_cfg.get("release_frames", 6)
    )

    mouse = None
    if (args.mouse or mouse_cfg.get("enabled", False)) and not args.dry_run:
        mouse = MouseController(runner.gui, mouse_cfg.get("smoothing", 0.35), mouse_cfg.get("frame_margin", 0.15))
    move_gesture = mouse_cfg.get("move_gesture", "point")
    click_gesture = mouse_cfg.get("click_gesture", "pinch")

    stabilizer = GestureStabilizer(cfg.get("hold_frames", 6), cfg.get("cooldown_seconds", 1.0))
    swipe = (
        SwipeDetector(swipe_cfg.get("min_distance", 0.25), swipe_cfg.get("window_seconds", 0.4))
        if swipe_cfg.get("enabled", True)
        else None
    )
    swipe_gestures = set(swipe_cfg.get("while_gestures", ["open_palm", "four"]))
    pinch_threshold = cfg.get("pinch_threshold", 0.3)

    cam_index = args.camera if args.camera is not None else cfg.get("camera_index", 0)
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"Could not open camera {cam_index}. Try --camera 1.", file=sys.stderr)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    landmarker = create_landmarker(num_hands=1)
    commands_on, show_numbers = True, False
    log: list[str] = []
    start = time.monotonic()
    last_ts, prev_t, fps = -1, start, 0.0
    print("Running. Press c to pause commands, q or Esc to quit.")

    def add_log(text: str) -> None:
        log.append(text)
        del log[:-20]

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame grab failed.", file=sys.stderr)
                break
            frame = cv2.flip(frame, 1)  # mirror, so moving right looks like right
            ts = max(int((time.monotonic() - start) * 1000), last_ts + 1)
            last_ts = ts
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            lms = result.hand_landmarks[0] if result.hand_landmarks else None
            gesture = classify(lms, pinch_threshold) if lms else None
            now = time.monotonic()

            if commands_on:
                # 1. Continuous modes (scroll / zoom / alt-tab) take priority.
                consumed, event = modes.update(lms, gesture, runner)
                kind, name = event.split(":") if event else (None, None)
                if event:
                    add_log(f"{name} {'started' if kind == 'start' else 'ended'}")

                if consumed:
                    if kind == "stop":
                        # Don't let the hand pose you leave the mode with fire something.
                        stabilizer.mark_fired(now)
                        stabilizer.block_until_change(gesture)
                        if swipe:
                            swipe.reset()
                    else:
                        stabilizer.update(None, now)
                    if mouse:
                        mouse.reset()
                else:
                    # 2. Mouse: pointing moves the cursor, pinch clicks.
                    mouse_active = mouse is not None and gesture in (move_gesture, click_gesture)
                    if mouse is not None:
                        if gesture == move_gesture:
                            mouse.move(lms[INDEX_TIP].x, lms[INDEX_TIP].y)
                        elif gesture != click_gesture:
                            mouse.reset()

                    # 3. Swipes with an open hand.
                    fired = None
                    if swipe is not None:
                        if lms and gesture in swipe_gestures:
                            s = swipe.update(lms[WRIST].x, lms[WRIST].y, now)
                            if s and not stabilizer.in_cooldown(now):
                                fired = s
                                stabilizer.mark_fired(now)
                        else:
                            swipe.reset()

                    # 4. One-shot gestures (held briefly), e.g. fist = play/pause.
                    stable = stabilizer.update(gesture, now)
                    if fired is None and stable is not None and stable not in modes.entry_gestures:
                        if mouse_active and stable == click_gesture:
                            runner.run(stable, {"type": "click", "button": "left"})
                            add_log(f"{stable}: click")
                        elif not (mouse_active and stable == move_gesture):
                            fired = stable

                    if fired:
                        add_log(runner.run(fired, actions_cfg.get(fired)))

            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = fps * 0.9 + (1 / dt) * 0.1

            if not args.no_preview:
                if lms:
                    draw_hand(frame, lms, show_numbers)
                draw_hud(frame, gesture, modes.active, commands_on, log, fps, args.dry_run)
                cv2.imshow("Hand Gesture Control", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    commands_on = not commands_on
                    modes.stop(runner)
                    runner.release_all()
                    add_log("commands " + ("on" if commands_on else "off"))
                elif key == ord("n"):
                    show_numbers = not show_numbers
    except KeyboardInterrupt:
        pass
    finally:
        try:
            modes.stop(runner)
        except Exception:
            pass
        runner.release_all()  # never leave Alt held down
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
