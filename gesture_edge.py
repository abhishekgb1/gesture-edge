"""GestureEdge: webcam hand gesture recognition using HSV and contour geometry."""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Settings:
    camera: int = 0
    width: int = 640
    height: int = 480
    min_area: int = 2500
    cooldown: float = 1.0
    smoothing_frames: int = 4
    actions_enabled: bool = False


def angle_degrees(a: np.ndarray, vertex: np.ndarray, c: np.ndarray) -> float:
    """Angle at vertex, computed with the dot product; clamp for acos stability."""
    va = a.astype(np.float32) - vertex.astype(np.float32)
    vc = c.astype(np.float32) - vertex.astype(np.float32)
    denominator = float(np.linalg.norm(va) * np.linalg.norm(vc))
    if denominator == 0:
        return 180.0
    cosine = float(np.dot(va, vc) / denominator)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def count_fingers(contour: np.ndarray, hull_indices: np.ndarray) -> tuple[int, list[tuple[int, int]]]:
    """Estimate raised fingers from deep, narrow valleys between hull vertices.

    A convexity defect is the inward dip between adjacent convex-hull points.
    OpenCV stores its depth in units of 1/256 pixel. Requiring both a minimum
    depth relative to the hand and an angle below 90 degrees ignores shallow
    contour noise and most gaps at the palm. Finger count is valleys + one.
    This geometric heuristic is approximate (especially for a fist or thumb).
    """
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0 or len(hull_indices) < 4:
        return 0, []
    defects = cv2.convexityDefects(contour, hull_indices)
    if defects is None:
        return 0, []
    minimum_depth = max(12.0, perimeter * 0.025)
    accepted: list[tuple[int, int]] = []
    for start_i, end_i, far_i, depth_256 in np.asarray(defects).reshape(-1, 4):
        start = contour[start_i][0]
        end = contour[end_i][0]
        far = contour[far_i][0]
        depth = depth_256 / 256.0
        if depth >= minimum_depth and angle_degrees(start, far, end) < 90.0:
            accepted.append((int(far[0]), int(far[1])))
    if accepted:
        return min(5, len(accepted) + 1), accepted
    # A single extended finger often has no valley at all. Use a conservative
    # upright silhouette check as a fallback; this can still confuse a fist.
    _x, _y, width, height = cv2.boundingRect(contour)
    if height > width * 1.25:
        return 1, []
    return 0, []


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(index)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open camera {index}. Check camera permissions or try --camera 1.")
    return camera


TRACKBARS = {
    "H min": (0, 179), "H max": (25, 179),
    "S min": (30, 255), "S max": (180, 255),
    "V min": (60, 255), "V max": (255, 255),
}


def load_calibration(path: Path) -> dict[str, int]:
    """Load saved slider values, falling back safely when the file is absent/invalid."""
    values = {name: default for name, (default, _maximum) in TRACKBARS.items()}
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        for name, (_default, maximum) in TRACKBARS.items():
            if name in saved:
                values[name] = max(0, min(maximum, int(saved[name])))
    except (OSError, ValueError, TypeError):
        pass
    return values


def save_calibration(path: Path) -> None:
    """Persist current HSV sliders as human-readable JSON."""
    values = {name: cv2.getTrackbarPos(name, "GestureEdge - HSV calibration")
              for name in TRACKBARS}
    path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="GestureEdge webcam gesture controller")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--min-area", type=int, default=2500, help="minimum contour area in pixels")
    parser.add_argument("--cooldown", type=float, default=1.0, help="seconds between key presses")
    parser.add_argument("--calibration", type=Path, default=Path("gestureedge_hsv.json"),
                        help="HSV calibration file (default: gestureedge_hsv.json)")
    parser.add_argument("--actions", action="store_true", help="enable keyboard actions (disabled by default)")
    args = parser.parse_args()
    settings = Settings(args.camera, args.width, args.height, args.min_area, args.cooldown, 4, args.actions)

    try:
        import pyautogui
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0
    except ImportError:
        pyautogui = None

    camera = open_camera(settings.camera, settings.width, settings.height)
    cv2.namedWindow("GestureEdge - HSV calibration", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("GestureEdge - HSV calibration", 440, 180)
    # Starting bounds are only a starting point. Tune these sliders for the
    # user's skin tone and room; HSV is less sensitive to brightness than RGB.
    calibration = load_calibration(args.calibration)
    for name, (default, maximum) in TRACKBARS.items():
        value = calibration[name] if args.calibration.exists() else default
        cv2.createTrackbar(name, "GestureEdge - HSV calibration", value, maximum, lambda _v: None)

    history: list[int] = []
    last_action = 0.0
    fps = 0.0
    previous_frame = time.perf_counter()
    last_gesture = 0
    keymap = {1: "right", 2: "left", 5: "space"}
    print("GestureEdge running. Put one hand inside the rectangle. Press S to save HSV; R resets; Q/Esc quits.")
    if not settings.actions_enabled:
        print("Keyboard actions are OFF. Restart with --actions to enable them.")
    elif pyautogui is None:
        print("pyautogui is not installed; keyboard actions remain unavailable.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Camera frame could not be read; stopping.")
                break
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            x1, y1 = int(width * 0.25), int(height * 0.18)
            x2, y2 = int(width * 0.75), int(height * 0.88)
            roi = frame[y1:y2, x1:x2]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            lower = np.array([cv2.getTrackbarPos("H min", "GestureEdge - HSV calibration"),
                              cv2.getTrackbarPos("S min", "GestureEdge - HSV calibration"),
                              cv2.getTrackbarPos("V min", "GestureEdge - HSV calibration")])
            upper = np.array([cv2.getTrackbarPos("H max", "GestureEdge - HSV calibration"),
                              cv2.getTrackbarPos("S max", "GestureEdge - HSV calibration"),
                              cv2.getTrackbarPos("V max", "GestureEdge - HSV calibration")])
            mask = cv2.inRange(hsv, lower, upper)
            mask = cv2.GaussianBlur(mask, (7, 7), 0)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            gesture = 0
            if contours:
                contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(contour)
                if area >= settings.min_area:
                    hull_indices = cv2.convexHull(contour, returnPoints=False)
                    if hull_indices is not None and len(hull_indices) >= 4:
                        gesture, valleys = count_fingers(contour, hull_indices)
                        offset_contour = contour + np.array([[[x1, y1]]])
                        cv2.drawContours(frame, [offset_contour], -1, (0, 255, 0), 2)
                        hull = cv2.convexHull(contour) + np.array([[[x1, y1]]])
                        cv2.polylines(frame, [hull], True, (255, 180, 0), 2)
                        for vx, vy in valleys:
                            cv2.circle(frame, (vx + x1, vy + y1), 6, (0, 0, 255), -1)
                        cv2.putText(frame, f"Fingers: {gesture}", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            history.append(gesture)
            history = history[-settings.smoothing_frames:]
            stable = max(set(history), key=history.count) if history else 0
            now = time.perf_counter()
            elapsed = now - previous_frame
            previous_frame = now
            if elapsed > 0:
                instant_fps = 1.0 / elapsed
                fps = instant_fps if fps == 0 else 0.85 * fps + 0.15 * instant_fps
            if stable != 0 and stable != last_gesture and now - last_action >= settings.cooldown:
                key = keymap.get(stable)
                if settings.actions_enabled and pyautogui is not None and key:
                    pyautogui.press(key)
                    last_action = now
                    print(f"{stable} fingers -> {key}")
            last_gesture = stable

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}", (width - 150, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            state = "ACTIONS ON" if settings.actions_enabled else "ACTIONS OFF"
            cv2.putText(frame, state, (20, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            cv2.imshow("GestureEdge - camera", frame)
            cv2.imshow("GestureEdge - mask", mask)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                try:
                    save_calibration(args.calibration)
                    print(f"HSV calibration saved to {args.calibration}")
                except OSError as error:
                    print(f"Could not save calibration: {error}")
            elif key == ord("r"):
                for name, (default, _maximum) in TRACKBARS.items():
                    cv2.setTrackbarPos(name, "GestureEdge - HSV calibration", default)
                print("HSV sliders reset to defaults.")
            elif key in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
