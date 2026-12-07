"""Hand gesture control: tracks your hand with the webcam and runs actions on gestures.

Usage:
    python tracker.py                 # run with config.json
    python tracker.py --dry-run       # recognise gestures but only print actions
    python tracker.py --mouse         # also control the mouse pointer with your finger
    python tracker.py --config my.json --camera 1

Press q or Esc in the preview window to quit.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from actions import ActionRunner
from gestures import (
    INDEX_TIP,
    WRIST,
    GestureStabilizer,
    SwipeDetector,
    classify,
    fingers_extended,
)

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "models" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand model to {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def load_config(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def create_landmarker() -> vision.HandLandmarker:
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model())),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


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
            self._pos = (
                self._pos[0] * a + target[0] * (1 - a),
                self._pos[1] * a + target[1] * (1 - a),
            )
        self.gui.moveTo(*self._pos, _pause=False)

    def reset(self) -> None:
        self._pos = None


def draw_overlay(frame, lms, gesture, log, mouse_on, fps):
    h, w = frame.shape[:2]
    if lms:
        pts = [(int(p.x * w), int(p.y * h)) for p in lms]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
        ext = fingers_extended(lms)
        tips = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
        for i, p in enumerate(pts):
            cv2.circle(frame, p, 4, (90, 90, 90), -1)
        for name, idx in tips.items():
            colour = (60, 200, 60) if ext[name] else (60, 60, 220)
            cv2.circle(frame, pts[idx], 8, colour, -1)

    cv2.rectangle(frame, (0, 0), (w, 36), (0, 0, 0), -1)
    status = f"gesture: {gesture or '-'}"
    if mouse_on:
        status += "   [mouse]"
    cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"{fps:4.0f} fps", (w - 100, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    for n, line in enumerate(reversed(log[-4:])):
        cv2.putText(frame, line, (10, h - 12 - n * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)


def main() -> int:
    ap = argparse.ArgumentParser(description="Control your computer with hand gestures.")
    ap.add_argument("--config", type=Path, default=HERE / "config.json")
    ap.add_argument("--camera", type=int, help="camera index (overrides config)")
    ap.add_argument("--dry-run", action="store_true", help="only print actions, don't run them")
    ap.add_argument("--mouse", action="store_true", help="enable mouse control")
    ap.add_argument("--no-preview", action="store_true", help="don't show the camera window")
    args = ap.parse_args()

    cfg = load_config(args.config)
    actions_cfg: dict = cfg.get("actions", {})
    mouse_cfg = cfg.get("mouse_control", {})
    swipe_cfg = cfg.get("swipe", {})
    mouse_enabled = args.mouse or mouse_cfg.get("enabled", False)

    runner = ActionRunner(dry_run=args.dry_run)
    mouse = None
    if mouse_enabled and not args.dry_run:
        mouse = MouseController(
            runner.gui, mouse_cfg.get("smoothing", 0.35), mouse_cfg.get("frame_margin", 0.15)
        )
    move_gesture = mouse_cfg.get("move_gesture", "point")
    click_gesture = mouse_cfg.get("click_gesture", "pinch")

    stabilizer = GestureStabilizer(cfg.get("hold_frames", 6), cfg.get("cooldown_seconds", 1.0))
    swipe = (
        SwipeDetector(swipe_cfg.get("min_distance", 0.25), swipe_cfg.get("window_seconds", 0.4))
        if swipe_cfg.get("enabled", True)
        else None
    )
    swipe_gesture = swipe_cfg.get("while_gesture", "open_palm")
    pinch_threshold = cfg.get("pinch_threshold", 0.3)

    cam_index = args.camera if args.camera is not None else cfg.get("camera_index", 0)
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"Could not open camera {cam_index}. Try --camera 1.", file=sys.stderr)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    landmarker = create_landmarker()
    log: list[str] = []
    start = time.monotonic()
    last_ts = -1
    prev_t = start
    fps = 0.0
    print("Running. Press q or Esc in the preview window (or Ctrl+C) to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame grab failed.", file=sys.stderr)
                break
            frame = cv2.flip(frame, 1)  # mirror, so moving right looks like right
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = int((time.monotonic() - start) * 1000)
            ts = max(ts, last_ts + 1)  # timestamps must strictly increase
            last_ts = ts
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            lms = result.hand_landmarks[0] if result.hand_landmarks else None
            gesture = classify(lms, pinch_threshold) if lms else None
            now = time.monotonic()
            fired: str | None = None

            # Mouse mode: pointing moves the cursor, pinch clicks.
            mouse_active = mouse is not None and gesture in (move_gesture, click_gesture)
            if mouse is not None:
                if gesture == move_gesture:
                    tip = lms[INDEX_TIP]
                    mouse.move(tip.x, tip.y)
                elif gesture != click_gesture:
                    mouse.reset()

            # Swipes: wave the hand left/right/up/down while holding the swipe gesture.
            if swipe is not None:
                if lms and gesture == swipe_gesture:
                    s = swipe.update(lms[WRIST].x, lms[WRIST].y, now)
                    if s:
                        fired = s
                        stabilizer.mark_fired(now)
                else:
                    swipe.reset()

            # Static gestures, debounced.
            stable = stabilizer.update(gesture, now)
            if fired is None and stable is not None:
                if mouse_active and stable == click_gesture:
                    runner.run(stable, {"type": "click", "button": "left"})
                    log.append(f"{stable}: click")
                elif not (mouse_active and stable == move_gesture):
                    fired = stable

            if fired:
                log.append(runner.run(fired, actions_cfg.get(fired)))
                log = log[-20:]

            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = fps * 0.9 + (1 / dt) * 0.1

            if not args.no_preview:
                draw_overlay(frame, lms, gesture, log, mouse is not None, fps)
                cv2.imshow("Hand Gesture Control", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
