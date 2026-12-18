"""
Magic circle gesture detector - MediaPipe Tasks API.

Open your palm toward the camera (all five fingers spread/extended) and
a rotating, glowing magic circle appears centered on your hand - like
casting a spell. Close your hand and it fades out.

Setup (same as the finger-gun detector):
    pip install opencv-python mediapipe

    Download the hand landmarker model and put it next to this file:
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

Run:
    python magic_circle_detector.py
    python magic_circle_detector.py --debug
Press q or ESC to quit.
"""

import argparse
import math
import os
import time
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# --- Landmark indices --------------------------------------------------
WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

# --- Pose thresholds (degrees) ------------------------------------------
EXTENDED_DEG = 150       # a straight finger
SMOOTH_WINDOW = 6
SMOOTH_MIN_TRUE = 4

# --- Magic circle look ----------------------------------------------------
RING_COLOR = (40, 160, 255)   # BGR - warm amber-orange
GLOW_COLOR = (30, 120, 255)


def _angle(a, b, c):
    ux, uy, uz = a.x - b.x, a.y - b.y, a.z - b.z
    vx, vy, vz = c.x - b.x, c.y - b.y, c.z - b.z
    nu = math.sqrt(ux * ux + uy * uy + uz * uz)
    nv = math.sqrt(vx * vx + vy * vy + vz * vz)
    if nu == 0.0 or nv == 0.0:
        return 180.0
    cos = (ux * vx + uy * vy + uz * vz) / (nu * nv)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def is_open_palm(lm):
    """All five fingers extended = palm open."""
    fingers = [
        _angle(lm[THUMB_MCP], lm[THUMB_IP], lm[THUMB_TIP]),
        _angle(lm[INDEX_MCP], lm[INDEX_PIP], lm[INDEX_TIP]),
        _angle(lm[MIDDLE_MCP], lm[MIDDLE_PIP], lm[MIDDLE_TIP]),
        _angle(lm[RING_MCP], lm[RING_PIP], lm[RING_TIP]),
        _angle(lm[PINKY_MCP], lm[PINKY_PIP], lm[PINKY_TIP]),
    ]
    return all(a > EXTENDED_DEG for a in fingers), fingers


def hand_scale_px(lm_px):
    """Rough hand size in pixels, used to scale the circle to the hand."""
    wx, wy = lm_px[WRIST]
    mx, my = lm_px[MIDDLE_MCP]
    return math.hypot(mx - wx, my - wy)


def draw_segmented_ring(layer, center, radius, segments, gap_frac, thickness, color, rot):
    arc = (2 * math.pi) / segments
    gap = arc * gap_frac
    for i in range(segments):
        start = i * arc + rot
        end = start + (arc - gap)
        cv2.ellipse(layer, center, (radius, radius), 0,
                    math.degrees(start), math.degrees(end), color, thickness, cv2.LINE_AA)


def draw_glyphs(layer, center, radius, count, rot, size, color):
    for i in range(count):
        a = (2 * math.pi / count) * i + rot
        x = int(center[0] + radius * math.cos(a))
        y = int(center[1] + radius * math.sin(a))
        dx, dy = math.cos(a + math.pi / 2), math.sin(a + math.pi / 2)
        p1 = (int(x - dx * size - dy * size * 0.4), int(y - dy * size + dx * size * 0.4))
        p2 = (int(x + dx * size), int(y + dy * size))
        cv2.line(layer, p1, p2, color, 1, cv2.LINE_AA)


def draw_magic_circle(frame, center, scale, rot, strength=1.0):
    """scale: base radius in px. strength: 0..1 fade in/out amount."""
    glow = np.zeros_like(frame)

    r_outer = int(scale * 2.2)
    r_mid = int(scale * 1.7)
    r_inner = int(scale * 1.15)

    cv2.circle(glow, center, r_outer, RING_COLOR, 2, cv2.LINE_AA)
    draw_segmented_ring(glow, center, r_mid, 24, 0.5, 3, RING_COLOR, rot * 1.4)
    draw_segmented_ring(glow, center, r_inner, 10, 0.6, 4, RING_COLOR, -rot * 2.0)
    draw_glyphs(glow, center, int(scale * 1.4), 8, rot, max(4, int(scale * 0.08)), RING_COLOR)
    cv2.circle(glow, center, int(scale * 0.35), (200, 230, 255), -1, cv2.LINE_AA)

    blurred = cv2.GaussianBlur(glow, (0, 0), sigmaX=6, sigmaY=6)
    combined = cv2.addWeighted(glow, 1.0, blurred, 0.6, 0)
    combined = (combined.astype(np.float32) * strength).astype(np.uint8)

    return cv2.add(frame, combined)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="hand_landmarker.task")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit(
            f"Model file not found: {args.model}\n"
            "Download hand_landmarker.task and place it beside this script "
            "(or pass --model PATH)."
        )

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.model),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    history = deque(maxlen=SMOOTH_WINDOW)
    rot = 0.0
    strength = 0.0   # fades in/out smoothly instead of popping on/off
    start = time.time()

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            open_palm = False
            fingers = None
            center = None
            scale = 60

            if result.hand_landmarks:
                screen = result.hand_landmarks[0]
                open_palm, fingers = is_open_palm(screen)
                lm_px = [(int(p.x * w), int(p.y * h)) for p in screen]
                center = lm_px[MIDDLE_MCP]
                scale = max(40, int(hand_scale_px(lm_px) * 1.3))

            history.append(open_palm)
            stable = sum(history) >= SMOOTH_MIN_TRUE

            target = 1.0 if stable else 0.0
            strength += (target - strength) * 0.15  # smooth fade
            rot += 0.03

            if center is not None and strength > 0.02:
                frame = draw_magic_circle(frame, center, scale, rot, strength)

            label = "CASTING" if stable else "open palm to cast"
            colour = (0, 220, 0) if stable else (160, 160, 160)
            cv2.putText(frame, label, (16, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, colour, 2, cv2.LINE_AA)

            if args.debug and fingers:
                names = ["thumb", "index", "middle", "ring", "pinky"]
                for i, (n, v) in enumerate(zip(names, fingers)):
                    cv2.putText(frame, f"{n}: {v:5.1f}", (16, 90 + i * 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            cv2.imshow("magic circle detector", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()