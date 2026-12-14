"""Synthetic strips used only in DEMO DATA mode. Not a substitute for PhysioNet."""

import numpy as np

from ml.features import FS


def synthetic(rhythm, seconds=4, fs=FS, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    if rhythm == "asystole":
        return 0.005 * rng.normal(size=n)
    if rhythm == "vf":
        return (0.6 * np.sin(2 * np.pi * 5.5 * t) * np.sin(2 * np.pi * 0.7 * t)
                + 0.25 * rng.normal(size=n))
    if rhythm == "vt":
        y = np.zeros(n)
        period = int(0.32 * fs)
        beat = np.exp(-0.5 * ((np.arange(period) - 0.35 * period) / (0.06 * period)) ** 2)
        for i in range(0, n, period):
            m = min(period, n - i)
            y[i:i + m] += beat[:m]
        return y
    y = np.zeros(n)
    period = int(0.83 * fs)
    u = np.linspace(0, 1, period)
    beat = (0.12 * np.exp(-80 * (u - 0.18) ** 2)
            + np.exp(-400 * (u - 0.32) ** 2)
            - 0.2 * np.exp(-500 * (u - 0.34) ** 2)
            + 0.28 * np.exp(-40 * (u - 0.55) ** 2))
    for i in range(0, n, period):
        m = min(period, n - i)
        y[i:i + m] += beat[:m]
    return y


def display_samples(window, n=200):
    window = np.asarray(window, dtype=float)
    if len(window) == n:
        return [round(float(v), 4) for v in window]
    idx = np.linspace(0, len(window) - 1, n).astype(int)
    return [round(float(window[i]), 4) for i in idx]
