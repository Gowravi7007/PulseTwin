# PulseTwin Results

All results below were generated directly from the code in `ml/` and `rl/` without cherry-picking or synthetic inflation.

## 1. ECG Rhythm Classification (PhysioNet `mitdb`, `vfdb`, `cudb`)

- **Protocol**: 250 Hz resampling, 0.5–40 Hz Butterworth bandpass (`order=2`), 4-second non-overlapping pure windows, **record-level split** (75% train records / 25% held-out test records; zero record overlap), Random Forest (`n_estimators=200`, `min_samples_leaf=2`, `class_weight="balanced"`).
- **Asystole**: Not a Random Forest class; handled prior to classification by the flatline rule (`ptp < 0.05 mV` and `std < 0.015 mV` after bandpass in `ml/asystole.py`).
- **Held-out Test Set Metrics** (`docs/results/ecg_report.json`, 25 unseen test records, 5,130 windows):
  - **Overall accuracy**: `91.50%`
  - **Macro F1**: `0.5846` (mean of per-class F1 below)
  - **Normal** (support `4590`): Precision `0.973`, Recall `0.982`, F1 `0.977`
  - **VT** (support `238`): Precision `0.301`, Recall `0.298`, F1 `0.300`
  - **VF** (support `302`): Precision `0.515`, Recall `0.444`, F1 `0.477`
- **Confusion Matrix** (`rows = annotation [Normal, VT, VF]`, `cols = predicted`):
  - Normal: `[4508, 0, 82]`
  - VT: `[123, 71, 44]`
  - VF: `[3, 165, 134]`

![ECG Confusion Matrix on Held-Out PhysioNet Records](results/ecg_confusion.png)

### Honest Interpretation
Normal sinus rhythm generalizes strongly (`0.977` F1) across held-out patients. Distinguishing VT from VF and some VT bursts from Normal remains challenging under strict record-level held-out evaluation because `mitdb` is predominantly Normal, `vfdb` supplies most VT, and `cudb` supplies most VF with differing surface/defibrillator lead morphologies and heavy class imbalance (>15:1).

---

## 2. RL Arrest Response Comparison (Simplified Virtual Patient)

> **Important**: All survival probabilities, decay rates, and observation accuracies in `rl/config.yaml` are **illustrative classroom simulation numbers**, not clinical survival rates.

- **Protocol**: 3 policies compared on **1,000 identical episodes** (`episode_master_seed = 12345`), with observation noise and shock outcomes deterministically seeded per `(episode_seed, step)`. Tabular Q-learning (`alpha=0.12`, `gamma=0.95`, `2500` training episodes) was trained across **5 separate training seeds (`[1, 2, 3, 4, 5]`)**.
- **Legality constraint**: Shock (`action=2`) is masked out whenever predicted rhythm is `normal` or `asystole`.

| Policy | Survival Rate (%) | Mean Episode Return | Wrong Shocks / 1000 Eps |
| --- | --- | --- | --- |
| **Fixed Rules** | `82.30%` | `-1.47` | `2331.0` |
| **RL (no confidence)** | `59.44% ± 22.13%` | `+0.75 ± 0.26` | `258.4 ± 261.9` |
| **RL (with confidence)** | `72.00% ± 9.43%` | `+0.85 ± 0.11` | `164.2 ± 96.4` |

![Paired Arrest Policy Comparison](results/rl_comparison.png)

### Honest Interpretation
- **Fixed Rules** shocks every predicted `VT`/`VF` regardless of confidence. In this virtual patient that yields `82.30%` survival only by shocking aggressively (`3,941` shocks / 1,000 episodes), causing **`2,331` wrong shocks** and a negative mean return (`-1.47`).
- **RL (no confidence)** cannot distinguish reliable high-confidence predictions (`85%` accuracy) from noisy low-confidence predictions (`55%` accuracy), leading to wide seed-to-seed variance (`std = 22.13%` survival).
- **RL (with confidence)** achieves the highest mean return (`+0.85 ± 0.11`), reduces wrong shocks by **~93%** compared to fixed rules (`164.2` vs `2331.0`), and cuts seed-to-seed survival variance by more than half compared to RL without confidence.
