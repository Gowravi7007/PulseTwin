# PulseTwin

**Educational simulation, not a medical device.**

PulseTwin is a Windows Computer Graphics + Machine Learning college project that combines a C++17/OpenGL/FreeGLUT 3D anatomical avatar & four-chamber heart renderer with Python MediaPipe Pose vision, PhysioNet ECG rhythm classification, and tabular Q-learning arrest response coaching.

## Features

1. **3D OpenGL/FreeGLUT Renderer (`renderer/`)**:
   - Proportional 3D avatar built from spheres and cylinders with a translucent chest cavity, embedded four-chamber heart, great vessels, and oxygenated (red) / deoxygenated (blue) blood particles.
   - Simulates `normal`, `VT`, `VF` (quivering chambers and jittering flow), and `asystole` (still).
   - Supine cardiac arrest pose with blue rescuer gloves on the lower half of the sternum, real-time ECG strip, HUD, camera orbit/zoom, and `H` heart-study cutaway/exploded view.
2. **Body Scan (`vision/body_scan.py`)**:
   - 3-second MediaPipe Pose average rejecting low-visibility or clipped frames.
   - Scales shoulder, hip, torso, arm, and leg ratios; height in cm is typed and persisted in `runtime/user_height.txt` (never estimated from video).
3. **Waist-to-Height Screen (`vision/waist_screen.py`)**:
   - Adults-only opt-in (`YES` required).
   - Front and side silhouette widths at 62% shoulder-to-hip level using Ramanujan's ellipse circumference and typed height, with repeat-scan/tape uncertainty range (`Uncertain: use a tape` whenever the range crosses `0.4`, `0.5`, or `0.6`).
4. **CPR Rate Coach (`vision/cpr_coach.py`)**:
   - Side-view wrist oscillation rate tracker for **pillow or manikin only** (stops immediately if a horizontal real person is detected).
   - Gives `faster` / `good` / `slower` rate cues around 100–120 compressions/min. Never claims to measure compression depth.
5. **ECG ML Classifier (`ml/`)**:
   - Trained on PhysioNet `mitdb`, `vfdb`, and `cudb` (250 Hz, 0.5–40 Hz bandpass, 4-second windows, split strictly by record ID) using a Random Forest (`Normal`, `VT`, `VF`) plus a pre-forest rule-based flatline detector for `Asystole`.
   - Replays unseen held-out test records only (`ml/replay.py`).
6. **RL Response Policy (`rl/`)**:
   - Tabular Q-learning (`monitor`, `cpr`, `shock`) in a simplified virtual-patient environment (`rl/config.yaml` illustrative probabilities).
   - Never shocks predicted `asystole` or `normal`; resumes CPR after a shock attempt.

## Fresh-Laptop Setup (Windows)

### 1. Python 3.12 (MediaPipe-supported)
Install Python 3.12 (64-bit) and create/activate a virtual environment (or install into Python 3.12):
```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. C++17 + FreeGLUT (Code::Blocks or MSYS2/MinGW)
- **Option A (Code::Blocks)**: Install Code::Blocks with MinGW and FreeGLUT (`freeglut` headers in `include\GL\` and `libfreeglut.a` / `freeglut.dll`). Open `HeartSimulator.cbp` and build the `Debug` or `Release` target (produces `bin\Debug\PulseTwin.exe`).
- **Option B (MSYS2 UCRT64 / MinGW-w64)**: Install `mingw-w64-ucrt-x86_64-gcc` and `mingw-w64-ucrt-x86_64-freeglut`. If `bin\Debug\PulseTwin.exe` is not built yet, `run.bat` compiles it automatically with `g++ -std=c++17`.

### 3. Optional: Train ECG ML & Evaluate RL
If you have internet access and want to re-download PhysioNet (`mitdb`, `vfdb`, `cudb`) and retrain:
```bat
python ml\train_ecg.py
python rl\evaluate.py
```
To run completely offline without camera or internet, use `DEMO DATA` fallback mode:
```bat
run.bat --demo --height 170
```

### 4. Launch PulseTwin
Double-click or run:
```bat
run.bat
```

## Controls
- `S`: Body scan (3-second Pose average)
- `W`: Waist-to-height screen (adults only, opt-in)
- `A`: Cardiac arrest simulation + ML replay + RL suggestion
- `C`: CPR rate coach (pillow/manikin side view)
- `R`: Reset to standing normal baseline
- `1`–`4`: Simulated rhythm (`Normal`, `VT`, `VF`, `Asystole`)
- `V`: Toggle external / cutaway heart inside avatar (or cycle views in heart study)
- `H`: Toggle full heart-study mode (`F1`–`F5` chamber focus, `X` explode, `L` labels)
- `Arrow keys` / Mouse drag: Orbit camera; Mouse wheel / `[` `]`: Zoom
- `Esc`: Quit

## Privacy & Safety
- Webcam frames are processed in memory only; **no images or video are ever written to disk**.
- Always displays `"Educational simulation, not a medical device"` and `"DEMO DATA"` whenever sample/synthetic data is active.
