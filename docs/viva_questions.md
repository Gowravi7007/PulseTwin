# PulseTwin Viva Questions & Answers

### 1. Why did you split C++ rendering and Python Vision/ML/RL into two processes?
FreeGLUT/OpenGL gives deterministic 60 fps 3D graphics in C++17, while MediaPipe, scikit-learn, SciPy, and `wfdb` live natively in Python. Decoupling them via atomic `os.replace` writes to `runtime/state.json` (~20 Hz) prevents webcam inference or model loading from stalling the 3D render loop, and allows the renderer to degrade gracefully to `DEMO DATA` if Python is offline.

### 2. How do you guarantee the C++ renderer never reads a half-written JSON file?
Python writes to `runtime/state.json.tmp`, calls `flush()` and `os.fsync()`, and atomically swaps it onto `runtime/state.json` using `os.replace()`. On the C++ side, `StateFile.cpp` parses the entire JSON object into a temporary struct and only overwrites `g_state` if parsing succeeds.

### 3. How is the 3D heart rendered inside the avatar without disappearing behind the chest?
In `renderer/Avatar.cpp`, the four-chamber heart and blood particles are drawn first inside the torso coordinate frame (`glScalef` into `chestY`), and the outer chest ellipsoid is drawn afterward with `GL_BLEND` enabled (`GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA`, alpha `0.28`) and `glDepthMask(GL_FALSE)` so the translucent chest blends over the beating chambers without occluding them in the depth buffer.

### 4. How does the avatar change when cardiac arrest (`A`) is triggered?
`Avatar.cpp` applies `glRotatef(-90.0f, 1.0f, 0.0f, 0.0f)` around the X-axis so the standing avatar lies supine with the chest facing `+Y`, switches the camera to a side view (`pulseCameraArrest()`), draws blue rescuer gloves over the lower half of the sternum, and switches the heart/ECG animation to the active rhythm (`VF` quivering, `VT` rapid 180 bpm, or `Asystole` frozen).

### 5. Why do you require the user to type their height instead of estimating it from webcam pixels?
A single monocular webcam cannot distinguish a tall person standing far away from a shorter person standing close without a calibrated reference object. Requiring typed height in `runtime/user_height.txt` makes the scaling assumption transparent and avoids false precision.

### 6. How is waist-to-height ratio (WHtR) estimated, and when does the UI say `"Uncertain: use a tape"`?
Waist height is approximated at `62%` of the shoulder-midpoint-to-hip-midpoint distance (`vision/waist_math.py`). Front width and side depth are extracted from the contiguous torso run in MediaPipe's segmentation mask, scaled by typed height, and combined via Ramanujan's ellipse circumference formula. Repeat scans, optional tape checks, `±8%` head-top/perspective uncertainty, and `±1 cm` height tolerance form an interval `[whtr_lo, whtr_hi]`. Whenever that interval crosses `0.4`, `0.5`, or `0.6`, the UI displays `"Uncertain: use a tape"`.

### 7. Why are there strict privacy and safety rules in the vision modules?
1) **No saved images**: `vision/` never imports or calls `cv2.imwrite`, `VideoWriter`, or `imencode` (verified by an AST unit test).
2) **Adults-only WHtR**: requires exact uppercase `YES` opt-in.
3) **CPR safety**: tracks wrist oscillation speed only (never claims compression depth) and stops immediately (`is_lying_person`) if nose, shoulders, hips, and ankles are all visible horizontally so no one performs chest compressions on a real person.

### 8. Why did you split PhysioNet records by record ID instead of splitting 4-second windows randomly?
Randomly splitting overlapping or adjacent 4-second windows leaks patient-specific ECG morphology and baseline characteristics between train and test sets, artificially inflating F1 scores. Splitting strictly by record ID ensures all 25 test records (`docs/results/ecg_report.json`) belong to completely unseen patients.

### 9. Why isn't Asystole one of the Random Forest classes, and why is `VFL` dropped?
In PhysioNet annotations, clean sustained asystole windows are rare and mostly flatline noise, so a deterministic pre-forest flatline rule (`ptp < 0.05 mV` and `std < 0.015 mV` in `ml/asystole.py`) handles it cleanly without training bias. Ventricular flutter (`VFL`) is explicitly dropped rather than forced into `VF` per `DECISIONS.md` to keep class definitions faithful to expert annotations.

### 10. Why did `VT` and `VF` show lower F1 (`0.300` and `0.477`) than `Normal` (`0.977`) on held-out PhysioNet records?
Because of three real-world factors: (1) >15:1 class imbalance (`4590` Normal vs `238` VT and `302` VF test windows), (2) cross-database domain shift (`mitdb` is mostly Normal, `vfdb` supplies most VT, `cudb` supplies most VF via defibrillator pads), and (3) genuine spectral overlap between fast VT and coarse VF in 4-second single-lead windows. Removing raw amplitude features (`std`, `ptp`) in favor of gain-invariant features like spectral flatness and autocorrelation periodicity improved VF F1 from `0.434` to `0.477`.

### 11. How does the RL environment enforce clinical safety rules in the simulation?
`rl/env.py` defines `legal_actions(pred_rhythm)` so `shock` (`action=2`) is never legal when the predicted rhythm is `normal` or `asystole`. Simulated `VT` is pulseless (so `VT` and `VF` are shockable), a shock immediately resumes CPR (`cpr_on = 1`), delays decay survival (`decay_per_step`), and wrong shocks (when a mispredicted VT/VF is actually asystole) incur `-1.0` reward and `10%` extra decay.

### 12. What did the paired 1000-episode RL experiment show?
On 1,000 identical episodes across 5 training seeds (`docs/results/rl_report.json`):
- **Fixed Rules** achieved `82.30%` survival only by shocking relentlessly (`2,331` wrong shocks / 1,000 episodes, mean return `-1.47`).
- **RL without confidence** had high variance (`59.44% ± 22.13%` survival, mean return `+0.75 ± 0.26`) because it could not separate reliable from noisy predictions.
- **RL with confidence** achieved the highest mean return (`+0.85 ± 0.11`), `72.00% ± 9.43%` survival, and `164.2 ± 96.4` wrong shocks / 1,000 episodes (a ~93% reduction in wrong shocks compared to fixed rules).
