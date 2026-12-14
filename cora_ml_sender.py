#!/usr/bin/env python3
"""
Cora ML sender: signal-quality classifier + R-peak/HR estimation -> UDP JSON -> HeartSimulator.

Needs:  pip install numpy scipy scikit-learn
Run:    python cora_ml_sender.py            (trains once, saves quality_model.pkl, then streams)
        python cora_ml_sender.py --retrain  (force retrain)
        python cora_ml_sender.py --port 9000

TRUTHFULNESS
  * The ECG here is SYNTHETIC, so every packet says mode="sim" (never "live").
  * hr / quality / rr_irregularity are model/algorithm outputs -> provenance="ESTIMATED".
  * condition is a rhythm-PATTERN label (normal/tachy/brady/irregular), not a diagnosis; 'none' when unsure.
  * If quality is too low, hr is OMITTED so the viewer shows UNAVAILABLE instead of a guess.
  * Educational only. Not a diagnosis.

To use a real source later: replace SyntheticECG with your sensor reader, set mode="live"
(only if the data really is live), and keep provenance="ESTIMATED" for model outputs.
"""
import argparse, json, os, pickle, socket, time
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.stats import kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

FS = 250            # Hz
WIN = 4 * FS        # 4 s analysis window
MODEL_FILE = "quality_model.pkl"
RHYTHM_FILE = "rhythm_model.pkl"
RHYTHM_LABELS = ["normal", "tachy", "brady", "irregular"]
N_RR = 8                     # beat intervals per rhythm decision
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- synthetic ECG
def ecg_beat(n_samples, fs=FS):
    """One PQRST-like beat (sum of gaussians), length n_samples."""
    t = np.linspace(0, 1, n_samples)
    g = lambda mu, sd, a: a * np.exp(-0.5 * ((t - mu) / sd) ** 2)
    return (g(0.18, 0.025, 0.12) + g(0.37, 0.010, -0.12) + g(0.40, 0.012, 1.0)
            + g(0.43, 0.010, -0.25) + g(0.65, 0.050, 0.30))

def make_ecg(seconds, hr=72.0, irregular=0.0):
    n = int(seconds * FS); x = np.zeros(n); t = 0.0
    while t < seconds:
        rr = 60.0 / hr * (1.0 + irregular * rng.uniform(-0.35, 0.35))
        m = max(int(rr * FS), 20); i = int(t * FS)
        b = ecg_beat(m)[: max(0, min(m, n - i))]
        x[i:i + len(b)] += b
        t += rr
    return x

def add_noise(x, level):
    """level 0 = clean ... 1 = unusable. Mix of realistic artifacts."""
    n = len(x); t = np.arange(n) / FS
    y = x + rng.normal(0, 0.02 + 0.9 * level, n)                              # broadband noise
    y += level * rng.uniform(0.3, 1.5) * np.sin(2 * np.pi * rng.uniform(0.1, 0.4) * t)   # baseline wander
    if rng.random() < 0.5:
        y += level * 0.8 * np.sin(2 * np.pi * 50 * t)                         # mains hum
    for _ in range(int(level * 6)):                                           # motion spikes
        i = rng.integers(0, n - 30); y[i:i + 30] += rng.normal(0, 1.5 * level + 0.2, 30)
    return y

# ---------------------------------------------------------------- features
_b, _a = butter(2, [5 / (FS / 2), 15 / (FS / 2)], btype="band")

def features(w):
    w = np.asarray(w, float)
    f, p = welch(w, FS, nperseg=min(512, len(w)))
    tot = p.sum() + 1e-12
    band = lambda lo, hi: p[(f >= lo) & (f < hi)].sum() / tot
    z = (w - w.mean()) / (w.std() + 1e-9)
    ac = np.correlate(z, z, "full")[len(z) - 1:] / len(z)
    lo, hi = int(0.33 * FS), int(1.5 * FS)                                    # plausible 40-180 bpm lags
    ac_peak = ac[lo:hi].max()
    qrs = filtfilt(_b, _a, w)
    pk, _ = find_peaks(qrs ** 2, distance=int(0.25 * FS), height=np.percentile(qrs ** 2, 90))
    rr = np.diff(pk) / FS
    rr_cv = rr.std() / rr.mean() if len(rr) > 2 else 1.0
    return [band(0, 0.7), band(5, 15), band(15, 40), band(45, 55), band(40, 125),
            kurtosis(w), np.abs(np.diff(w)).mean() / (w.std() + 1e-9),
            ac_peak, len(pk), rr_cv]

# ---------------------------------------------------------------- train
def train():
    print("Training quality classifier on synthetic ECG ...")
    X, y = [], []
    for _ in range(1500):
        hr = rng.uniform(45, 150); irr = rng.choice([0, 0, rng.uniform(0, 0.8)])
        clean = make_ecg(WIN / FS + 1, hr, irr)[:WIN]
        lvl = rng.choice([rng.uniform(0, 0.12), rng.uniform(0.35, 1.0)])      # gap = clear classes
        X.append(features(add_noise(clean, lvl))); y.append(1 if lvl < 0.2 else 0)
    X, y = np.array(X), np.array(y)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=1, stratify=y)
    clf = RandomForestClassifier(n_estimators=150, min_samples_leaf=3, random_state=1).fit(Xtr, ytr)
    print(f"Held-out accuracy (synthetic data only): {clf.score(Xte, yte):.3f}")
    with open(MODEL_FILE, "wb") as fh: pickle.dump(clf, fh)
    return clf

# ---------------------------------------------------------------- rhythm-pattern model
def rr_features(rr):
    rr = np.asarray(rr, float)
    d = np.diff(rr)
    mean = rr.mean()
    return [60.0 / mean, rr.std() * 1000, np.sqrt((d ** 2).mean()) * 1000,
            rr.std() / mean, np.mean(np.abs(d) > 0.05)]          # HR, SDNN(ms), RMSSD(ms), CV, pNN50-like

def synth_rr(label):
    """Synthetic RR sequences. Labels follow common textbook rate cut-offs (<60, 60-100, >100 bpm)
    plus 'irregular' = high beat-to-beat variability. Educational pattern labels, NOT diagnoses."""
    if label == "normal":     hr, v = rng.uniform(62, 98),  rng.uniform(0.00, 0.06)
    elif label == "tachy":    hr, v = rng.uniform(105, 170), rng.uniform(0.00, 0.06)
    elif label == "brady":    hr, v = rng.uniform(38, 56),  rng.uniform(0.00, 0.06)
    else:                     hr, v = rng.uniform(55, 130), rng.uniform(0.18, 0.40)
    rr = 60.0 / hr * (1 + rng.normal(0, v, N_RR))
    return np.clip(rr, 0.25, 2.0)

def train_rhythm():
    print("Training rhythm-pattern classifier on synthetic RR intervals ...")
    X, y = [], []
    for _ in range(3000):
        lab = rng.integers(0, 4)
        X.append(rr_features(synth_rr(RHYTHM_LABELS[lab]))); y.append(lab)
    X, y = np.array(X), np.array(y)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=2, stratify=y)
    clf = RandomForestClassifier(n_estimators=150, min_samples_leaf=3, random_state=2).fit(Xtr, ytr)
    print(f"Held-out accuracy (synthetic data only): {clf.score(Xte, yte):.3f}")
    with open(RHYTHM_FILE, "wb") as fh: pickle.dump(clf, fh)
    return clf

# ---------------------------------------------------------------- stream
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--hr", type=float, default=72.0)
    a = ap.parse_args()

    clf = train() if (a.retrain or not os.path.exists(MODEL_FILE)) else pickle.load(open(MODEL_FILE, "rb"))
    rclf = train_rhythm() if (a.retrain or not os.path.exists(RHYTHM_FILE)) else pickle.load(open(RHYTHM_FILE, "rb"))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest = ("127.0.0.1", a.port)

    # Source: long synthetic ECG with a noisy burst every 20 s (so you can watch quality drop).
    total = 3600
    plan = [(72, 0.03), (125, 0.03), (48, 0.03), (80, 0.45)]               # normal, tachy, brady, irregular
    parts, sec = [], 0
    while sec < total:
        for hr_, irr_ in plan:
            parts.append(make_ecg(40, hr_, irr_)); sec += 40
    clean = np.concatenate(parts)[: total * FS]
    ecg = clean.copy()
    for s_ in range(10, total - 10, 20):
        ecg[s_ * FS:(s_ + 7) * FS] = add_noise(clean[s_ * FS:(s_ + 7) * FS], 0.8)

    chunk = int(0.05 * FS)                    # 50 ms
    pos = WIN; q_s = 1.0; last_beat_t = -1.0; rr_hist = []; votes = []
    t0 = time.time(); nxt = t0
    print(f"Streaming to UDP {dest[1]} as mode=sim, provenance=ESTIMATED. Ctrl+C to stop.")
    try:
        while pos < len(ecg):
            win = ecg[pos - WIN:pos]
            q_raw = float(clf.predict_proba([features(win)])[0][1])
            q_s = 0.7 * q_s + 0.3 * q_raw                                       # smooth
            qrs = filtfilt(_b, _a, win)
            pk, _ = find_peaks(qrs ** 2, distance=int(0.25 * FS), height=np.percentile(qrs ** 2, 92))

            now_t = pos / FS
            beat = False; msg_hr = None; irr = None
            if q_s >= 0.5 and len(pk) >= 3:                                     # only trust HR when signal is good
                rr = np.diff(pk) / FS
                msg_hr = float(np.clip(60.0 / np.median(rr), 20, 250))
                irr = float(np.clip(rr.std() / rr.mean() * 3.0, 0, 1))          # scaled CV, 0..1
            if len(pk):
                pt = now_t - (WIN - pk[-1]) / FS
                if pt > last_beat_t + 0.3 and q_s >= 0.5 and (now_t - pt) < 0.6:
                    if q_raw >= 0.5 and last_beat_t > 0 and 0.25 < pt - last_beat_t < 2.0:
                        rr_hist.append(pt - last_beat_t); rr_hist[:] = rr_hist[-N_RR:]
                    beat = True; last_beat_t = pt

            # Rhythm-pattern label: only with good signal and a full window of beat intervals.
            cond = "none"
            if q_s >= 0.5 and len(rr_hist) >= N_RR:
                votes.append(int(rclf.predict([rr_features(rr_hist)])[0])); votes[:] = votes[-8:]
                if len(votes) >= 4:
                    cond = RHYTHM_LABELS[max(set(votes), key=votes.count)]    # majority vote = stable label
            if q_raw < 0.5:
                rr_hist.clear(); votes.clear()                                # bad signal -> forget, label none
            msg = {"t": round(now_t, 3), "mode": "sim", "r_peak": beat,
                   "quality": round(q_s, 3), "condition": cond, "provenance": "ESTIMATED"}
            if msg_hr is not None:
                msg["hr"] = round(msg_hr, 1); msg["rr_irregularity"] = round(irr, 3)
            sock.sendto(json.dumps(msg).encode(), dest)

            pos += chunk; nxt += 0.05
            time.sleep(max(0.0, nxt - time.time()))
    except KeyboardInterrupt:
        print("sender stopped")

if __name__ == "__main__":
    main()
