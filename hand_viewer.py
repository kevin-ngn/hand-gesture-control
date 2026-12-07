"""Hand & finger tracking viewer: shows your hands and fingers live, no actions.

Usage:
    python hand_viewer.py              # default webcam
    python hand_viewer.py --camera 1   # another webcam
    python hand_viewer.py --hands 1    # track only one hand

Keys in the window:
    n  toggle landmark numbers (0-20)
    t  toggle fingertip trails
    i  toggle the info panel
    m  toggle mirror view
    s  save a screenshot
    q / Esc  quit
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from gestures import classify, fingers_extended, pinch_ratio
from tracker import ensure_model

HERE = Path(__file__).resolve().parent

# BGR colours, one per finger (like the classic MediaPipe drawing).
FINGERS = {
    "thumb":  ([1, 2, 3, 4],     (0, 140, 255)),   # orange
    "index":  ([5, 6, 7, 8],     (0, 220, 255)),   # yellow
    "middle": ([9, 10, 11, 12],  (60, 200, 60)),   # green
    "ring":   ([13, 14, 15, 16], (230, 140, 30)),  # blue
    "pinky":  ([17, 18, 19, 20], (200, 80, 200)),  # purple
}
PALM = [(0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)]
PALM_COLOUR = (200, 200, 200)
WRIST_COLOUR = (60, 60, 230)
TIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}


def create_landmarker(num_hands: int) -> vision.HandLandmarker:
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model())),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def draw_hand(frame, lms, show_numbers: bool) -> list[tuple[int, int]]:
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lms]
    # Bigger dots for joints closer to the camera (z is negative toward the camera).
    zs = [p.z for p in lms]

    def radius(i: int) -> int:
        return int(min(max(6 - zs[i] * 40, 3), 12))

    for a, b in PALM:
        cv2.line(frame, pts[a], pts[b], PALM_COLOUR, 2, cv2.LINE_AA)
    for idxs, colour in FINGERS.values():
        for a, b in zip(idxs, idxs[1:]):
            cv2.line(frame, pts[a], pts[b], colour, 3, cv2.LINE_AA)
        for i in idxs:
            cv2.circle(frame, pts[i], radius(i), colour, -1, cv2.LINE_AA)
            cv2.circle(frame, pts[i], radius(i), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(frame, pts[0], radius(0) + 2, WRIST_COLOUR, -1, cv2.LINE_AA)

    if show_numbers:
        for i, p in enumerate(pts):
            cv2.putText(frame, str(i), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return pts


def label(frame, text, org, scale=0.55, colour=(255, 255, 255), thickness=1):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)


def draw_info_panel(frame, hands_info, fps):
    h, w = frame.shape[:2]
    panel_w = 250
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    y = 28
    label(frame, f"Hands: {len(hands_info)}   {fps:.0f} fps", (12, y), 0.6)
    y += 14
    for info in hands_info:
        y += 26
        label(frame, f"{info['side']} hand ({info['score']:.0%})", (12, y), 0.6, (0, 255, 255), 2)
        for name, (_, colour) in FINGERS.items():
            y += 22
            up = info["fingers"][name]
            cv2.circle(frame, (20, y - 5), 6, colour, -1 if up else 2, cv2.LINE_AA)
            label(frame, f"{name:<7}{'up' if up else 'down'}", (34, y), 0.5)
        y += 24
        label(frame, f"fingers up: {sum(info['fingers'].values())}", (12, y), 0.5)
        y += 20
        label(frame, f"pinch: {info['pinch']:.2f}", (12, y), 0.5)
        y += 20
        label(frame, f"gesture: {info['gesture'] or '-'}", (12, y), 0.5, (120, 255, 120))
        y += 8
    label(frame, "n numbers  t trails  i info  m mirror  s shot  q quit", (12, h - 12), 0.4, (180, 180, 180))


def main() -> int:
    ap = argparse.ArgumentParser(description="Live hand and finger tracking viewer.")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--hands", type=int, default=2, help="max hands to track (1-4)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}. Try --camera 1.", file=sys.stderr)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    landmarker = create_landmarker(args.hands)
    show_numbers, show_trails, show_info, mirror = False, True, True, True
    trails: dict[str, dict[str, deque]] = {}
    start = time.monotonic()
    last_ts, prev_t, fps = -1, start, 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame grab failed.", file=sys.stderr)
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            ts = max(int((time.monotonic() - start) * 1000), last_ts + 1)
            last_ts = ts
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            hands_info = []
            seen = set()
            for lms, handed in zip(result.hand_landmarks, result.handedness):
                cat = handed[0]
                side = cat.category_name
                if not mirror:  # MediaPipe assumes a mirrored (selfie) image
                    side = "Left" if side == "Right" else "Right"
                pts = draw_hand(frame, lms, show_numbers)
                seen.add(side)

                if show_trails:
                    t = trails.setdefault(side, {n: deque(maxlen=20) for n in TIPS})
                    for name, idx in TIPS.items():
                        t[name].append(pts[idx])
                        trail = list(t[name])
                        colour = FINGERS[name][1]
                        for k in range(1, len(trail)):
                            thick = max(1, int(k / len(trail) * 5))
                            cv2.line(frame, trail[k - 1], trail[k], colour, thick, cv2.LINE_AA)

                wx, wy = pts[0]
                label(frame, side, (wx - 20, wy + 30), 0.7, (0, 255, 255), 2)
                hands_info.append({
                    "side": side,
                    "score": cat.score,
                    "fingers": fingers_extended(lms),
                    "pinch": pinch_ratio(lms),
                    "gesture": classify(lms),
                })
            for side in list(trails):
                if side not in seen:
                    del trails[side]

            now = time.monotonic()
            if now > prev_t:
                fps = fps * 0.9 + (1 / (now - prev_t)) * 0.1
            prev_t = now

            if show_info:
                draw_info_panel(frame, sorted(hands_info, key=lambda d: d["side"]), fps)
            cv2.imshow("Hand Tracker", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("n"):
                show_numbers = not show_numbers
            elif key == ord("t"):
                show_trails = not show_trails
                trails.clear()
            elif key == ord("i"):
                show_info = not show_info
            elif key == ord("m"):
                mirror = not mirror
                trails.clear()
            elif key == ord("s"):
                path = HERE / f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(path), frame)
                print(f"Saved {path}")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
