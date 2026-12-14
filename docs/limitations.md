# PulseTwin Limitations & Ethics

PulseTwin is an **educational simulation, not a medical device**. Key technical and clinical limitations are listed below.

## 1. Graphics & Anatomical Simplification
- **Generic 3D model**: The avatar uses spheres and cylinders scaled by 2D pose segment ratios; the four-chamber heart is a stylized procedural mesh rather than patient-specific CT/MRI anatomy.
- **Visual CPR animation**: The blue rescuer gloves on the lower half of the sternum animate at the detected rate for visual feedback only; motion amplitude on screen does not represent physical chest compression depth.

## 2. Webcam Vision & Anthropometry
- **No depth sensor**: A single RGB webcam suffers from perspective foreshortening and camera tilt.
- **Typed height requirement**: Height in centimetres must be typed by the user and is never estimated from pixels.
- **Head-top & waist approximation**: Pose landmarks do not include the skull vertex or palpated ribs/iliac crests. Waist height is approximated at `62%` of the shoulder-to-hip distance, and head-top is extrapolated above the nose landmark with an explicit `±8%` uncertainty band (`SCALE_UNCERTAINTY = 0.08`) plus `±1 cm` height tolerance.
- **Waist-to-height scope**: Adults-only opt-in (`YES`). It is a coarse body-shape screening cue, never a measurement of cholesterol, body fat, or cardiac arrest risk.
- **CPR rate only**: Wrist oscillation tracking estimates compressions/min only. It **cannot and does not measure compression depth**, chest recoil, or hand force. It is restricted to pillow or manikin practice and refuses tracking if a horizontal full-body person is detected.

## 3. ECG Machine Learning
- **Single-lead 4-second windows**: Real clinical monitors use multi-lead morphology, patient history, and pulse checks.
- **Record-level generalization gap**: Under strict unseen-record splitting across `mitdb`, `vfdb`, and `cudb`, Normal rhythm achieves `0.977` F1, whereas `VT` (`0.300` F1) and `VF` (`0.477` F1) show substantial overlap (`165` VF windows predicted as VT and `123` VT windows predicted as Normal) due to lead differences across databases and >15:1 class imbalance.
- **Asystole is rule-based**: `ml/asystole.py` checks bandpass peak-to-peak `< 0.05 mV` and std `< 0.015 mV` on clean/simulated signals and can be fooled by lead-off artifacts or gain scaling in real hardware.

## 4. Reinforcement Learning
- **Illustrative virtual patient**: Transition probabilities, shock success rates (`vt: 0.55`, `vf: 0.45`), and time decay in `rl/config.yaml` are invented for classroom simulation and must never be quoted as clinical survival statistics.
- **Discrete state abstraction**: Tabular Q-learning discretizes time into 4 coarse bins and confidence into 2 bits (`high`/`low`), omitting continuous hemodynamic states, drugs, airway management, and real clinical guidelines.
