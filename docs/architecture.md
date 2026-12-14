# PulseTwin Architecture

PulseTwin separates real-time 3D OpenGL rendering (C++17) from computer vision, ECG machine learning, and tabular reinforcement learning (Python 3.12) across an atomic file boundary (`runtime/state.json` and `runtime/command.json`).

## System Diagram

```mermaid
flowchart LR
    Cam["Webcam (in-memory only, never saved)"] -->|"30 fps frames"| Vis["vision/ (MediaPipe Pose)\nbody_scan.py\nwaist_screen.py\ncpr_coach.py"]
    PN["PhysioNet (mitdb, vfdb, cudb)"] -->|"250 Hz, 4s windows,\nrecord-level split"| ML["ml/train_ecg.py\nRandom Forest + Asystole Rule\nml/replay.py (test records only)"]
    CFG["rl/config.yaml\n(illustrative probabilities)"] --> RL["rl/env.py + rl/q_learning.py\nTabular Q-Learning\n(monitor, cpr, shock)"]

    Vis -->|"proportions, WHtR, CPR bpm"| App["app/main.py\nPulseController"]
    ML -->|"rhythm, probs, conf, ECG strip"| App
    RL -->|"recommended action"| App

    App -->|"atomic os.replace\n~20 Hz"| State["runtime/state.json"]
    State -->|"polled every 50 ms\n(fallback DEMO DATA if missing)"| Cpp["renderer/ (C++17 + OpenGL + FreeGLUT)\nmain.cpp, Avatar.cpp, HeartGeometry.cpp,\nBloodFlow.cpp, EcgStrip.cpp, PulseHud.cpp"]
    Cpp -->|"key commands (S,W,A,C,R,1-4)"| Cmd["runtime/command.json"]
    Cmd -->|"polled every tick by seq"| App
```

## Module Responsibilities

| Folder | Role | Key Files |
| --- | --- | --- |
| `renderer/` | C++17 OpenGL/FreeGLUT 3D avatar, translucent chest, 4-chamber heart, blood flow, ECG strip, HUD, JSON reader | `main.cpp`, `Avatar.cpp`, `HeartGeometry.cpp`, `BloodFlow.cpp`, `StateFile.cpp`, `PulseApp.cpp`, `PulseHud.cpp`, `EcgStrip.cpp` |
| `vision/` | MediaPipe Pose body ratios, adult opt-in WHtR ellipse screen, pillow/manikin CPR wrist tracker | `proportions.py`, `body_scan.py`, `waist_math.py`, `waist_screen.py`, `cpr_coach.py` |
| `ml/` | PhysioNet downloader/resampler, bandpass + 19 features, Random Forest, flatline rule, held-out replay | `annotations.py`, `features.py`, `asystole.py`, `train_ecg.py`, `replay.py`, `signals.py` |
| `rl/` | Virtual arrest MDP, tabular Q-learning, paired 1000-episode multi-seed evaluator | `config.yaml`, `env.py`, `q_learning.py`, `evaluate.py` |
| `app/` | Integrated controller loop and atomic JSON state I/O | `main.py`, `state_io.py` |
| `tests/` | Automated unit and integration tests | `test_body_scan.py`, `test_waist.py`, `test_cpr.py`, `test_ml.py`, `test_rl.py`, `test_integration.py` |
| `docs/` | Architecture, honest evaluation plots/reports, limitations, and viva Q&A | `architecture.md`, `results.md`, `limitations.md`, `viva_questions.md`, `results/` |

## Atomic IPC & Fallback Guarantees
- **Atomic writes**: Python writes `runtime/state.json.tmp`, calls `flush()` + `os.fsync()`, and renames via `os.replace()`. C++ writes `runtime/command.json.tmp` and renames to `runtime/command.json`.
- **Partial-read safety**: `StateFile.cpp` validates the full JSON object before updating `g_state`, keeping the last valid state if a read fails.
- **Standalone / offline fallback**: If `runtime/state.json` is absent, the renderer displays built-in sample proportions and synthetic ECG strips tagged `DEMO DATA`. If `--demo` is passed or no camera/PhysioNet data is present, `app/main.py` falls back cleanly with the `DEMO DATA` banner active.
