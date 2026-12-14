"""Window features for the rhythm forest. Sampling rate is 250 Hz."""

import numpy as np
from scipy.signal import butter, filtfilt, welch, find_peaks

FS = 250
WINDOW_SEC = 4
WINDOW = FS * WINDOW_SEC


def bandpass(x, fs=FS, low=0.5, high=40.0, order=2):
    x = np.asarray(x, dtype=float)
    if len(x) < fs:
        return x.copy()
    nyq = fs / 2.0
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, x)


def window_features(x, fs=FS):
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    std = float(np.std(x)) + 1e-8
    ptp = float(np.ptp(x))
    zcr = float(np.mean(np.abs(np.diff(np.sign(x)))) / 2.0)
    spec_f, spec_p = welch(x, fs=fs, nperseg=min(256, len(x)))
    power = spec_p.sum() + 1e-12

    def band(lo, hi):
        m = (spec_f >= lo) & (spec_f < hi)
        return float(spec_p[m].sum() / power)

    peak_hz = float(spec_f[int(np.argmax(spec_p))]) if len(spec_f) else 0.0
    # Shannon entropy of the normalised spectrum.
    p = spec_p / power
    p = p[p > 0]
    entropy = float(-(p * np.log(p)).sum())
    peaks, _ = find_peaks(x, distance=int(0.25 * fs), prominence=std * 0.4)
    if len(peaks) >= 2:
        rr = np.diff(peaks) / fs
        rr_mean = float(rr.mean())
        rr_std = float(rr.std())
    else:
        rr_mean, rr_std = 0.0, 0.0
    qrs_sharp = float(np.percentile(np.abs(np.diff(x)), 98)) / std if len(x) > 1 else 0.0
    skew = float(np.mean((x / std) ** 3))
    kurt = float(np.mean((x / std) ** 4))
    crest = ptp / std
    spec_centroid = float((spec_f * spec_p).sum() / power) if len(spec_f) else 0.0
    pos_p = spec_p[spec_p > 0]
    spec_flatness = float(np.exp(np.mean(np.log(pos_p))) / (np.mean(pos_p) + 1e-12)) if len(pos_p) else 0.0
    # Autocorrelation periodicity in the 0.20s - 1.25s lag range (48 - 300 bpm).
    xn = x / std
    ac = np.correlate(xn, xn, mode="full")[len(xn) - 1:] / float(len(xn))
    lo_lag, hi_lag = int(0.20 * fs), min(len(ac) - 1, int(1.25 * fs))
    ac_peak = float(np.max(ac[lo_lag:hi_lag + 1])) if hi_lag > lo_lag else 0.0
    return np.array([
        band(0.5, 1.5), spec_flatness,
        zcr, peak_hz, spec_centroid, entropy,
        band(0.5, 3.0), band(3.0, 6.0), band(6.0, 12.0),
        band(12.0, 25.0), band(25.0, 40.0),
        rr_mean, rr_std, float(len(peaks)),
        qrs_sharp, skew, kurt, crest, ac_peak,
    ], dtype=float)
