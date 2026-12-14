# Progress

Stage order is fixed: renderer, body scan, waist-to-height, CPR coach, ECG ML, RL, then integration.

| Stage | Status | Notes |
| --- | --- | --- |
| 1 Renderer | done | C++17 FreeGLUT renderer compiled with zero warnings; avatar, 4-chamber heart, blood particles, rhythms, lying CPR pose, ECG strip, HUD, and Code::Blocks `.cbp` verified. |
| 2 Body scan | done | 3-second MediaPipe Pose scan, typed height storage, demo fallback, and 7 pytest checks passing. |
| 3 Waist-to-height | done | Adult opt-in gate, front+side silhouette segmentation, Ramanujan ellipse, repeat/tape range, uncertainty note, and 7 pytest checks passing. |
| 4 CPR coach | done | Side-view wrist rate tracker, 100-120/min faster/good/slower cues, horizontal-person stop rule, and 3 pytest checks passing. |
| 5 ECG ML | done | PhysioNet `mitdb`+`vfdb`+`cudb` downloaded & split by record; Random Forest trained (`91.50%` acc, `0.585` macro-F1 on held-out records); replay & 7 pytest checks passing. |
| 6 RL | done | Tabular Q-learning trained across 5 seeds; paired 1000-episode comparison (`rl_comparison.png`, `rl_report.json`) and 4 pytest checks passing. |
| 7 Integration | done | `app/main.py`, `run.bat`, `requirements.txt`, `README.md`, `docs/*`, 30 pytest checks passing, and live `run.bat --demo` launch verified. |
