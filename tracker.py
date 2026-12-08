"""Hand gesture control: tracks your hands with the webcam and turns gestures into commands.

Usage:
    python tracker.py                 # run with config.json
    python tracker.py --dry-run       # recognise gestures but only print commands
    python tracker.py --mouse         # also control the mouse pointer with your finger
    python tracker.py --no-boxes      # skip phone / earring boxes (saves CPU)
    python tracker.py --anyone        # let anyone give commands, not only the admin
    python tracker.py --config my.json --camera 1

Keys in the window:
    c  commands on/off          p  pin window on top
    b  identification boxes     e  register admin face    x  forget admin face
    n  landmark numbers         q / Esc  quit
"""

from __future__ import annotations

import argparse
import math
import json
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp

from actions import ActionRunner
from controls import (
    AltTabToggle,
    DragTracker,
    MainHand,
    Momentum,
    Ratchet,
    PinchVolume,
    TwoHandZoom,
)
from gestures import INDEX_TIP, GestureStabilizer, classify, hand_size
from camera import CameraStream, detection_image, raise_process_priority
from detectors import AdminGate, DetectionWorker, draw_box, hand_box, set_window_on_top
from hand_model import create_landmarker
from mic import MicPopup, MicWatcher
from spotify import LABEL as SPOTIFY_LABEL, PLAY_PAUSE, SpotifyWindow, point_direction
from signs import FINGER_ON_LIPS, FaceSignDetector, MouthFinder, face_sign, near_face
from hand_viewer import draw_hand, draw_status, hand_side, label

HERE = Path(__file__).resolve().parent

GREEN, ORANGE, BLUE = (60, 200, 60), (0, 160, 255), (230, 140, 30)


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


def draw_swipe_meter(frame, progress: dict[str, float], text: str = "swipe") -> None:
    """Cross-shaped meter: each arm fills toward the edge as a drag builds up."""
    h, w = frame.shape[:2]
    cx, cy, arm = w - 110, h - 160, 80
    dirs = {"swipe_right": (1, 0), "swipe_left": (-1, 0), "swipe_down": (0, 1), "swipe_up": (0, -1)}
    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), arm + 18, (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for d, (ux, uy) in dirs.items():
        end = (cx + ux * arm, cy + uy * arm)
        cv2.line(frame, (cx, cy), end, (90, 90, 90), 10, cv2.LINE_AA)
        p = min(progress.get(d, 0.0), 1.0)
        if p > 0.02:
            colour = (60, 220, 60) if p >= 1.0 else (0, 200, 255)
            tip = (cx + int(ux * arm * p), cy + int(uy * arm * p))
            cv2.line(frame, (cx, cy), tip, colour, 10, cv2.LINE_AA)
    tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
    label(frame, text, (cx - tw // 2, cy + arm + 34), 0.5, (220, 220, 220))


def drag_meter(t: DragTracker, now: float, full: float, ratchet: Ratchet | None = None, text: str = "swipe"):
    """(progress per direction, caption) for the on-screen meter, or None when idle."""
    if not t.armed:
        return None
    dirs = ("swipe_left", "swipe_right", "swipe_up", "swipe_down")
    if not t.engaged:
        h = t.hold_progress(now)
        return {d: 0.35 * h for d in dirs}, "hold still to grab"
    if t.axis is None:
        return {d: 0.35 for d in dirs}, "grabbed - move"
    neg, pos = ("swipe_left", "swipe_right") if t.axis == "x" else ("swipe_up", "swipe_down")
    if ratchet is not None:
        v = ratchet.acc / ratchet.step
    elif t.fired:
        v = math.copysign(1.0, t.offset)
    else:
        v = t.offset / full
    return {neg: max(-v, 0.0), pos: max(v, 0.0)}, text


def draw_key_help(frame) -> None:
    h, w = frame.shape[:2]
    text = "c commands  p pin  b boxes  e admin  x forget  n nums  q quit"
    tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
    label(frame, text, (w - tw - 14, h - 12), 0.45, (180, 180, 180))


def draw_hud(frame, gesture, banner, commands_on, log, fps, cam_fps, dry_run, locked=None):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 44), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    state = "COMMANDS ON" if commands_on else "COMMANDS OFF (press c)"
    colour = (120, 255, 120) if commands_on else (80, 80, 255)
    if commands_on and locked:
        state, colour = f"LOCKED: {locked}", (0, 165, 255)
    elif dry_run and commands_on:
        state += " - dry run"
    label(frame, state, (12, 29), 0.65, colour, 2)
    state_w = cv2.getTextSize(state, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0][0]
    label(frame, f"gesture: {gesture or '-'}", (max(int(w * 0.42), state_w + 40), 29), 0.65)
    # Camera = frames the webcam delivers; tracking = frames the app processes.
    # If tracking is well below camera, the PC is the limit; otherwise the camera is.
    label(frame, f"cam {cam_fps:.0f} / track {fps:.0f} fps", (w - 230, 29), 0.55, (200, 200, 200))

    if banner is not None:
        text, colour = banner
        cv2.rectangle(frame, (0, 44), (w, 84), colour, -1)
        label(frame, text, (12, 72), 0.75, (255, 255, 255), 2)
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
    ap.add_argument("--no-boxes", action="store_true", help="don't search for phones / earrings")
    ap.add_argument("--anyone", action="store_true", help="anyone's hands can give commands (no admin lock)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    actions_cfg: dict = cfg.get("actions", {})
    mouse_cfg = cfg.get("mouse_control", {})
    tf_cfg = cfg.get("two_finger_drag", {})
    palm_cfg = cfg.get("palm_swipe", {})
    alt_cfg = cfg.get("alt_tab", {})
    zoom_cfg = cfg.get("two_hand_zoom", {})
    vol_cfg = cfg.get("pinch_volume", {})
    fs_cfg = cfg.get("face_signs", {})
    sp_cfg = cfg.get("spotify_pointing", {})

    runner = ActionRunner(dry_run=args.dry_run)

    mouse = None
    if (args.mouse or mouse_cfg.get("enabled", False)) and not args.dry_run:
        mouse = MouseController(runner.gui, mouse_cfg.get("smoothing", 0.35), mouse_cfg.get("frame_margin", 0.15))
    move_gesture = mouse_cfg.get("move_gesture", "point")
    click_gesture = mouse_cfg.get("click_gesture", "pinch")

    stabilizer = GestureStabilizer(cfg.get("hold_frames", 6), cfg.get("cooldown_seconds", 1.0))
    pinch_threshold = cfg.get("pinch_threshold", 0.3)
    # Volume and zoom need ALL five fingertips together (harder to do by accident).
    full_pinch = cfg.get("full_pinch_threshold", 0.4)

    # ✌️ grab and drag: up/down scrolls with your hand, left/right steps (Alt-Tab).
    two_finger = (
        DragTracker([tf_cfg.get("gesture", "peace")], hold_s=tf_cfg.get("hold_seconds", 0.2))
        if tf_cfg.get("enabled", True) else None
    )
    scroll_speed = float(tf_cfg.get("scroll_notches_per_hand_length", 10))
    natural = tf_cfg.get("natural_scrolling", True)
    side_steps = Ratchet(tf_cfg.get("step_hand_lengths", 0.5))
    momentum = Momentum() if tf_cfg.get("momentum", True) else None
    was_grabbed = False

    # 🖐 open palm: grab, then move about a hand length = one swipe (once per grab).
    palm = (
        DragTracker(palm_cfg.get("gestures", ["open_palm", "four"]), hold_s=palm_cfg.get("hold_seconds", 0.3))
        if palm_cfg.get("enabled", True) else None
    )
    palm_distance = float(palm_cfg.get("min_hand_lengths", 0.8))
    meter = None
    main_hand = MainHand()
    alt_tab = AltTabToggle(alt_cfg.get("auto_close_seconds", 3)) if alt_cfg.get("enabled", True) else None
    alt_gesture = alt_cfg.get("toggle_gesture", "three")
    zoom = TwoHandZoom(zoom_cfg.get("step", 0.08), full_pinch) if zoom_cfg.get("enabled", True) else None
    # In mouse mode a pinch is a click, so the pinch volume slider is off there.
    volume = (
        PinchVolume(vol_cfg.get("step", 0.035), full_pinch, hold_frames=vol_cfg.get("hold_frames", 5),
                    presses_per_step=vol_cfg.get("presses_per_step", 5))
        if vol_cfg.get("enabled", True) and mouse is None
        else None
    )
    # 🤫 finger on lips = mute sound, ✋ hand over mouth = mute microphone.
    # Point left / right / up = previous / next / play-pause, only while Spotify is visible.
    spotify, spotify_hold = None, None
    if sp_cfg.get("enabled", True):
        spotify = SpotifyWindow()
        spotify_hold = FaceSignDetector(sp_cfg.get("hold_seconds", 0.5))  # same hold-to-fire logic
    mouth_finder, face_signs = None, None
    if fs_cfg.get("enabled", True):
        try:
            mouth_finder = MouthFinder()
            face_signs = FaceSignDetector(fs_cfg.get("hold_seconds", 0.4))
        except Exception as e:
            print(f"Face signs (mute) unavailable: {e}")

    print(raise_process_priority())
    cam_index = args.camera if args.camera is not None else cfg.get("camera_index", 0)
    cap = CameraStream(
        cam_index,
        cfg.get("camera_width", 1280),
        cfg.get("camera_height", 720),
        cfg.get("camera_fps", 30),
        cfg.get("camera_mjpg", True),
    )
    if not cap.isOpened():
        print(f"Could not open camera {cam_index}. Try --camera 1.", file=sys.stderr)
        return 1
    cam_w, cam_h = cap.size
    print(f"Camera: {cam_w}x{cam_h}")
    cap.start()
    detect_width = cfg.get("detect_width", 640)
    window_width = cfg.get("window_width", 1280)
    window_name = "Hand Gesture Control"
    # Mic popup: shows whenever the microphone is muted / unmuted (by a sign or any other way).
    mic_popup, mic_watch = None, None
    if cfg.get("mic_popup", {}).get("enabled", True):
        mic_popup = MicPopup(cfg.get("mic_popup", {}).get("seconds", 1.6))
        mic_watch = MicWatcher()

    if not args.no_preview:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)  # drag the edges to resize
        cv2.resizeWindow(window_name, window_width, int(window_width * cam_h / max(cam_w, 1)))

    # Faces (ADMIN / person) and object boxes (phone, earrings) run in a background thread.
    # Faces are always checked when only the admin may give commands.
    admin_only = cfg.get("admin_only", True) and not args.anyone
    want_objects = (cfg.get("identification_boxes", {}).get("enabled", True)
                    and not (args.no_boxes or args.no_preview))
    worker = None
    if want_objects or admin_only:
        try:
            worker = DetectionWorker(objects=want_objects)
        except Exception as e:
            print(f"Face check / boxes unavailable: {e}")
    show_boxes = worker is not None and not args.no_preview
    if worker:
        worker.objects_on = show_boxes
    admin_gate = AdminGate(cfg.get("admin_memory_seconds", 3.0)) if admin_only else None
    if admin_only:
        print("Only the ADMIN face can give commands (run with --anyone to allow everyone).")

    landmarker = create_landmarker(num_hands=2)
    commands_on, show_numbers, pinned = True, False, False
    log: list[str] = []
    flash: tuple[str, tuple, float] | None = None  # short-lived banner, e.g. after a scroll
    start = time.monotonic()
    last_ts, prev_t, fps, seq = -1, start, 0.0, 0
    print("Running. Press c to pause commands, q or Esc to quit.")

    def add_log(text: str) -> None:
        log.append(text)
        del log[:-20]

    def release_everything() -> None:
        if alt_tab:
            try:
                alt_tab.close(runner)
            except Exception:
                pass
        runner.release_all()  # never leave Alt held down

    try:
        while True:
            ok, frame, seq = cap.read(seq)
            if not ok:
                print("Camera frame grab failed.", file=sys.stderr)
                break
            frame = cv2.flip(frame, 1)  # mirror, so moving right looks like right
            fh, fw = frame.shape[:2]
            if worker:
                worker.submit(frame.copy())  # clean copy: we draw on `frame` below
            ts = max(int((time.monotonic() - start) * 1000), last_ts + 1)
            last_ts = ts
            # Track on a smaller copy (fast); draw on the full-size frame (sharp).
            small = detection_image(frame, detect_width)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            hands = list(result.hand_landmarks)
            now = time.monotonic()
            # Only the admin's hands give commands (others are still drawn).
            locked = None
            if admin_gate:
                hands_cmd, locked = admin_gate.update(worker, hands, fw, fh, now)
            else:
                hands_cmd = hands
            # One-hand gestures use the biggest (closest) hand that may give commands.
            lms = main_hand.pick(hands_cmd, hand_size)
            gesture = classify(lms, pinch_threshold) if lms else None
            mouth = mouth_finder.update(small, now) if (mouth_finder and hands) else None

            if commands_on:
                zooming = False
                if zoom:
                    zooming, ev = zoom.update(hands_cmd, runner, aspect=fw / fh)
                    if ev:
                        add_log(f"zoom {'started' if ev == 'start' else 'ended'}")
                        if ev == "stop":
                            stabilizer.block_until_change(gesture)

                # One-hand pinch volume slider (only when not zooming).
                adjusting_volume = False
                if volume:
                    if zooming:
                        volume.stop()
                    else:
                        adjusting_volume, ev = volume.update(hands_cmd, runner)
                        if ev:
                            add_log(f"volume {'started' if ev == 'start' else 'ended'}")
                            if ev == "stop":
                                stabilizer.block_until_change(gesture)

                if zooming or adjusting_volume:
                    stabilizer.update(None, now)
                    for t in (two_finger, palm):
                        if t:
                            t.reset()
                else:
                    if alt_tab:
                        msg = alt_tab.update(lms is not None, runner, now)
                        if msg:
                            add_log(msg)

                    # Signs against the face: 🤫 finger on lips, ✋ hand over mouth.
                    sign = None
                    if face_signs:
                        sign = face_sign(lms, mouth, fw / fh)
                        fired = face_signs.update(sign, now)
                        if palm and (sign or near_face(lms, mouth, fw / fh, radius_faces=1.0)):
                            palm.suppress(0.4, now)  # raising a hand to your mouth isn't a swipe
                        if fired:
                            msg = runner.run(fired, actions_cfg.get(fired))
                            add_log(msg)
                            if fired == FINGER_ON_LIPS:
                                flash = ("SOUND MUTE / UNMUTE", (90, 90, 90), now + 1.2)
                            else:
                                state = {True: "MIC OFF", False: "MIC ON"}.get(runner.mic_muted, "MIC MUTE / UNMUTE")
                                flash = (state, (40, 40, 200) if runner.mic_muted else (90, 90, 90), now + 1.2)
                                if mic_popup and not args.dry_run:
                                    mic_popup.show(runner.mic_muted)
                                    if mic_watch and runner.mic_muted is not None:
                                        mic_watch.state = runner.mic_muted  # already shown

                    # Spotify: point left / right / up (only while a Spotify window is visible).
                    if spotify:
                        direction = None
                        if lms is not None and sign is None and mouse is None and spotify.visible(now):
                            direction = point_direction(lms, fw / fh)
                            if direction == PLAY_PAUSE and mouth is not None:
                                # A finger up by your face is the "shh" sign, not play/pause.
                                tip = (lms[INDEX_TIP].x * fw / fh, lms[INDEX_TIP].y)
                                m = (mouth.x * fw / fh, mouth.y)
                                if ((tip[0] - m[0]) ** 2 + (tip[1] - m[1]) ** 2) ** 0.5 < 1.3 * mouth.face_w * fw / fh:
                                    direction = None
                        fired = spotify_hold.update(direction, now)
                        if fired:
                            if args.dry_run:
                                print(f"[dry-run] spotify: {SPOTIFY_LABEL[fired]}")
                                add_log(f"[dry-run] spotify: {SPOTIFY_LABEL[fired]}")
                            elif spotify.send(fired):
                                add_log(f"spotify: {SPOTIFY_LABEL[fired]}")
                            flash = (f"SPOTIFY  {SPOTIFY_LABEL[fired]}", (84, 185, 30), now + 1.0)

                    # ✌️ drag: up/down scrolls with the hand, left/right steps (Alt-Tab).
                    meter = None
                    if two_finger:
                        delta = two_finger.update(lms, gesture, now, fw / fh)
                        if two_finger.engaged and not was_grabbed:
                            side_steps.reset()
                            if momentum:
                                momentum.stop()  # grabbing again stops a glide
                        was_grabbed = two_finger.engaged
                        sign_ = 1 if natural else -1  # natural: hand up = page moves up (like a phone)
                        if two_finger.axis == "y" and delta:
                            runner.scroll_notches(delta * scroll_speed * sign_)
                        elif two_finger.axis == "x" and delta:
                            step = side_steps.update(delta)
                            for _ in range(abs(step)):
                                one = 1 if step > 0 else -1
                                if alt_tab and alt_tab.is_open:
                                    alt_tab.move(one, runner)
                                    add_log(f"alt-tab: {'next' if one > 0 else 'previous'} window")
                                    flash = ("NEXT >" if one > 0 else "< PREVIOUS", BLUE, now + 0.5)
                                else:
                                    name = "two_finger_right" if one > 0 else "two_finger_left"
                                    add_log(runner.run(name, actions_cfg.get(name)))
                        if momentum and two_finger.released_axis == "y":
                            momentum.start(two_finger.release_velocity, now)
                        meter = (drag_meter(two_finger, now, 1.0, side_steps, "next / previous") if two_finger.axis == "x"
                                 else drag_meter(two_finger, now, 1.0, None, "scrolling"))

                    # 🖐 Palm swipes: grab, then move ~a hand length (once per grab).
                    s = None
                    if palm:
                        palm.update(lms, gesture, now, fw / fh)
                        if palm.axis and not palm.fired and abs(palm.offset) >= palm_distance:
                            palm.fired = True
                            if palm.axis == "x":
                                s = "swipe_right" if palm.offset > 0 else "swipe_left"
                            else:
                                s = "swipe_down" if palm.offset > 0 else "swipe_up"
                        meter = meter or drag_meter(palm, now, palm_distance)
                    if s:
                        if alt_tab and alt_tab.is_open and s in ("swipe_left", "swipe_right"):
                            step = 1 if s == "swipe_right" else -1
                            alt_tab.move(step, runner)
                            add_log(f"alt-tab: {'next' if step > 0 else 'previous'} window")
                            flash = ("NEXT >" if step > 0 else "< PREVIOUS", BLUE, now + 0.5)
                        else:
                            add_log(runner.run(s, actions_cfg.get(s)))

                    # Mouse: pointing moves the cursor, pinch clicks.
                    mouse_active = mouse is not None and gesture in (move_gesture, click_gesture)
                    if mouse is not None:
                        if gesture == move_gesture:
                            mouse.move(lms[INDEX_TIP].x, lms[INDEX_TIP].y)
                        elif gesture != click_gesture:
                            mouse.reset()

                    # One-shot gestures held briefly.
                    stable = stabilizer.update(gesture, now)
                    if stable is not None:
                        if alt_tab and stable == alt_gesture:
                            add_log(alt_tab.toggle(runner, now))
                        elif mouse_active and stable == click_gesture:
                            runner.run(stable, {"type": "click", "button": "left"})
                            add_log(f"{stable}: click")
                        elif not (mouse_active and stable == move_gesture):
                            action = actions_cfg.get(stable)
                            if action and action.get("type") not in (None, "none"):
                                add_log(runner.run(stable, action))

                if momentum:
                    glide = momentum.update(now)
                    if glide:
                        runner.scroll_notches(glide * scroll_speed * (1 if natural else -1))

            # Mic muted / unmuted some other way (headset button, Windows, another app).
            if mic_watch:
                changed = mic_watch.update(now)
                if changed is not None and mic_popup:
                    mic_popup.show(changed)
            if mic_popup:
                mic_popup.update()

            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = fps * 0.9 + (1 / dt) * 0.1

            if not args.no_preview:
                for hand, handed in zip(hands, result.handedness):
                    draw_hand(frame, hand, show_numbers)
                    if show_boxes:
                        draw_box(frame, f"hand ({hand_side(handed)})", hand_box(hand, fw, fh), None, "hand")
                if worker and show_boxes:
                    for name, score, box in worker.fresh_results():
                        draw_box(frame, name, box, score)
                if mouth is not None and face_signs and face_signs.current:
                    cv2.circle(frame, (int(mouth.x * fw), int(mouth.y * fh)), 6, (0, 215, 255), -1, cv2.LINE_AA)
                banner = None
                hold = face_signs.progress if (face_signs and commands_on) else 0.0
                sp_hold = spotify_hold.progress if (spotify_hold and commands_on) else 0.0
                if 0 < hold < 1:
                    what = "mute sound" if face_signs.current == FINGER_ON_LIPS else "mute microphone"
                    banner = (f"hold to {what}  {'|' * int(hold * 20)}", (0, 140, 255))
                elif 0 < sp_hold < 1:
                    what = SPOTIFY_LABEL[spotify_hold.current].strip("<> ").lower()
                    banner = (f"Spotify: hold to {what}  {'|' * int(sp_hold * 20)}", (84, 185, 30))
                elif volume and volume.active:
                    banner = (f"VOLUME {volume.level * volume.presses_per_step * 2:+d}%   move up = louder, down = quieter", (200, 80, 200))
                elif zoom and zoom.active:
                    banner = (f"ZOOM {zoom.level:+d}   pull apart = in, together = out", ORANGE)
                elif flash and now < flash[2]:
                    banner = (flash[0], flash[1])
                elif alt_tab and alt_tab.is_open:
                    banner = (f"ALT-TAB  window {alt_tab.position}   swipe left/right, 3 fingers to switch", BLUE)
                draw_hud(frame, gesture, banner, commands_on, log, fps, cap.fps, args.dry_run, locked)
                draw_status(frame, pinned, show_boxes, worker, top=110)  # below the top bar and banner
                draw_key_help(frame)
                if commands_on and meter:
                    draw_swipe_meter(frame, *meter)
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    commands_on = not commands_on
                    release_everything()
                    if momentum:
                        momentum.stop()
                    add_log("commands " + ("on" if commands_on else "off"))
                elif key == ord("n"):
                    show_numbers = not show_numbers
                elif key == ord("p"):
                    pinned = not pinned
                    set_window_on_top(window_name, pinned)
                    add_log("pinned on top" if pinned else "unpinned")
                elif key == ord("b") and worker:
                    show_boxes = not show_boxes
                    worker.objects_on = show_boxes
                elif key == ord("e") and worker and worker.faces:
                    worker.enroll()
                    show_boxes = True
                elif key == ord("x") and worker and worker.faces:
                    worker.faces.forget()
                    worker.last_enroll_msg = "admin face forgotten"
    except KeyboardInterrupt:
        pass
    finally:
        release_everything()
        if worker:
            worker.stop()
        if mic_popup:
            mic_popup.close()
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
