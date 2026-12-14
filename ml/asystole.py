"""Rule-based flatline check. Asystole is not a class the forest is trained on."""

import numpy as np

from ml.features import bandpass

# Thresholds are for a signal in millivolts after a 0.5–40 Hz bandpass.
# They mark a simulated or recorded flatline. They are not a trained detector.
PTP_MAX_MV = 0.05
STD_MAX_MV = 0.015


def is_asystole(window, fs=250):
    x = bandpass(np.asarray(window, dtype=float), fs=fs)
    if len(x) < 8:
        return False
    return bool(np.ptp(x) < PTP_MAX_MV and np.std(x) < STD_MAX_MV)
