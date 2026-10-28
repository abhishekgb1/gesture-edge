# GestureEdge

A lightweight webcam hand gesture demo using OpenCV color thresholding and contour geometry. It does not use MediaPipe or a neural network. It segments a hand-colored region inside an on-screen region of interest (ROI), estimates raised fingers from convexity defects, and can optionally send keyboard shortcuts.

## Requirements

- Python 3.10 or newer
- A webcam and permission to access it
- Windows, macOS, or Linux with a desktop session (keyboard control via PyAutoGUI may require accessibility permission on macOS)

## Install

Run these commands from the project folder. If you cloned the repository into the default folder, enter it first with `cd Real-Time-Hand-Gesture-Recognition`.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```bash
python gesture_edge.py
```

## Live video demo

This is a local live webcam application. GitHub hosts the source code and documentation, but it cannot run the OpenCV camera window or access a visitor's webcam from the repository page. To run the live demo after cloning:

```bash
git clone https://github.com/abhireddy18/Real-Time-Hand-Gesture-Recognition.git
cd Real-Time-Hand-Gesture-Recognition
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python gesture_edge.py --actions
```

Allow camera access when prompted. The live windows show the camera feed, the HSV mask, the detected contour, the estimated finger count, and FPS. Use the calibration sliders before testing keyboard actions.

The app opens the camera, mask, and HSV calibration windows. It mirrors the camera view and draws the ROI rectangle. Place one hand inside the rectangle. Press **S** while the camera window is active to save current HSV sliders to `gestureedge_hsv.json`; the saved values load the next time the app starts. Press **R** to reset sliders. Press **Q** or **Esc** to exit. Try `--camera 1` if the default camera does not open. Use `--width` and `--height` to change capture resolution. Choose another calibration file with `--calibration path\to\settings.json`.

Keyboard control is deliberately off by default. To enable it:

```bash
python gesture_edge.py --actions
```

With actions enabled, a stable 1-finger estimate presses **Right Arrow**, 2 fingers presses **Left Arrow**, and 5 fingers presses **Space**. A one-second cooldown is applied, and an action fires only when the stable gesture changes. Use `--cooldown 1.5` to change the interval. Keep the GestureEdge camera window active while trying controls. PyAutoGUI's fail-safe remains enabled: moving the pointer to a screen corner aborts its control operation. The one-finger estimate uses an upright-contour fallback when no valleys are found, so a closed fist can still be mistaken for one finger.

## Calibrate HSV bounds

The **GestureEdge - HSV calibration** window has six sliders. Adjust them while the hand is inside the ROI:

1. Move **H min / H max** to include the hand hue.
2. Raise **S min** until the background is removed; adjust **S max** if highlights disappear.
3. Adjust **V min / V max** for room brightness and shadows.
4. Aim for a mostly white hand in **GestureEdge - mask** and a mostly black background. Keep the hand and background visually distinct; diffuse light and a plain background help.

Initial bounds are only a starting point, not universal skin-tone values. HSV is somewhat less sensitive to brightness than RGB, but shadows, colored lighting, and similar-colored backgrounds still affect the mask.

## How finger estimation works

The largest external contour in the ROI is treated as the hand. Its convex hull wraps the contour. A convexity defect is a concave valley between neighboring hull points. For each valley, the script measures the angle between the two hull-to-valley vectors using the dot product and `acos`; it counts only valleys with a narrow angle and sufficient depth relative to the contour perimeter. The estimated count is the number of accepted gaps plus one, capped at five. A Gaussian blur and morphological opening/closing reduce isolated pixels and small holes before contour extraction.

This is a heuristic, not a robust hand-pose model. A closed fist can be confused with one raised finger, and thumb orientation, occlusion, hand rotation, and segmentation quality change the result. Use it as a controlled demo with one hand, palm toward the camera, fingers separated, and the hand centered in the ROI.

## Performance and limitations

This pipeline uses thresholding, morphology, and contour geometry; it has no neural-network inference step. The displayed FPS measures the app's processing loop, and actual speed depends on webcam resolution, CPU, camera drivers, and display overhead. No fixed 60+ FPS or zero-CPU guarantee is made. Lower capture resolution can improve throughput. HSV skin segmentation is not a reliable identity or gesture detector across arbitrary environments.
