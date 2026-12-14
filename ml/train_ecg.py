"""Train a random forest on PhysioNet mitdb, vfdb, and cudb.

Classes are Normal, VT, and VF from expert rhythm annotations.
Windows are 4 seconds at 250 Hz. Records are split before windowing.
Asystole is not a training class.

If the download fails, this script writes no metrics and exits non-zero.
It does not invent a confusion matrix.
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml.annotations import label_window, rhythm_changes, split_records
from ml.features import FS, WINDOW, bandpass, window_features

DATA = os.path.join(ROOT, "data")
MODEL_PATH = os.path.join(ROOT, "ml", "rhythm_forest.pkl")
REPORT_PATH = os.path.join(ROOT, "docs", "results", "ecg_report.json")
LABELS = ["Normal", "VT", "VF"]
DATABASES = ("mitdb", "vfdb", "cudb")


def _retry(fn, attempts=4, delay=2.0):
    import time
    last_exc = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if i + 1 < attempts:
                time.sleep(delay * (i + 1))
    raise last_exc


def _download(name, limit, offline=False):
    import wfdb
    dest = os.path.join(DATA, name)
    os.makedirs(dest, exist_ok=True)
    if offline:
        records = sorted(
            os.path.splitext(f)[0]
            for f in os.listdir(dest)
            if f.endswith(".hea")
        )
        if limit:
            records = records[:limit]
        return dest, records
    records = _retry(lambda: wfdb.get_record_list(name))
    if limit:
        records = records[:limit]
    missing = [
        r for r in records
        if not (os.path.isfile(os.path.join(dest, f"{r}.hea"))
                and os.path.isfile(os.path.join(dest, f"{r}.dat"))
                and os.path.isfile(os.path.join(dest, f"{r}.atr")))
    ]
    for i in range(0, len(missing), 8):
        batch = missing[i:i + 8]
        _retry(lambda b=batch: wfdb.dl_database(name, dl_dir=dest, records=b))
    return dest, records


def _load_record(path_no_ext):
    import wfdb
    rec = wfdb.rdrecord(path_no_ext)
    ann = wfdb.rdann(path_no_ext, "atr")
    sig = rec.p_signal[:, 0]
    fs = float(rec.fs)
    return sig, fs, ann.sample, ann.aux_note, ann.symbol


def _resample(sig, fs, target=FS):
    from scipy.signal import resample_poly
    if abs(fs - target) < 1e-6:
        return sig
    # Rational approximation good enough for 360 -> 250 and 250 -> 250.
    from fractions import Fraction
    frac = Fraction(target / fs).limit_denominator(1000)
    return resample_poly(sig, frac.numerator, frac.denominator)


def windows_for_record(record_id, sig, fs, ann_sample, aux, symbols=None):
    sig250 = _resample(sig, fs, FS)
    scale = FS / float(fs)
    samples = [int(round(s * scale)) for s in ann_sample]
    changes = rhythm_changes(samples, aux, symbols=symbols)
    filtered = bandpass(sig250, fs=FS)
    xs, ys = [], []
    n = len(filtered)
    start = 0
    while start + WINDOW <= n:
        label = label_window(changes, start, start + WINDOW)
        if label in LABELS:
            xs.append(window_features(filtered[start:start + WINDOW], fs=FS))
            ys.append(label)
        start += WINDOW
    return xs, ys


def collect(limit, offline=False):
    grouped = {k: [] for k in DATABASES}
    X, y, groups = [], [], []
    for name in DATABASES:
        dest, records = _download(name, limit, offline=offline)
        for rec in records:
            path = os.path.join(dest, rec)
            try:
                sig, fs, sample, aux, symbols = _load_record(path)
                xs, ys = windows_for_record(f"{name}/{rec}", sig, fs, sample, aux, symbols=symbols)
            except Exception as exc:
                print(f"skip {name}/{rec}: {exc}")
                continue
            if not xs:
                continue
            gid = f"{name}/{rec}"
            X.extend(xs)
            y.extend(ys)
            groups.extend([gid] * len(xs))
            grouped[name].append(rec)
            print(f"{gid}: {len(xs)} windows")
    return np.vstack(X) if X else np.zeros((0, 1)), np.array(y), np.array(groups), grouped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-records", type=int, default=0,
                        help="Download only the first N records of each database. 0 means all.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--offline", action="store_true",
                        help="Use already-downloaded records in data/ without contacting PhysioNet.")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    try:
        X, y, groups, used = collect(args.limit_records, offline=args.offline)
    except Exception as exc:
        report = {"trained": False, "reason": f"download or read failed: {exc}"}
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(report["reason"])
        return 1
    if len(y) < 30 or len(set(y)) < 3:
        report = {
            "trained": False,
            "reason": "Not enough labelled windows in all three classes. No metrics were computed.",
            "windows": int(len(y)),
            "class_counts": {k: int((y == k).sum()) for k in LABELS} if len(y) else {},
        }
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(report["reason"])
        return 1

    record_ids = sorted(set(groups.tolist()))
    train_ids, test_ids = split_records(record_ids, 0.25, args.seed)
    # If a class vanished from one side, try a few seeds and keep the first complete split.
    for extra in range(1, 20):
        tr = np.isin(groups, train_ids)
        te = np.isin(groups, test_ids)
        if len(set(y[tr])) == 3 and len(set(y[te])) == 3:
            break
        train_ids, test_ids = split_records(record_ids, 0.25, args.seed + extra)
    else:
        report = {"trained": False, "reason": "Could not split records so every class is on both sides."}
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(report["reason"])
        return 1

    tr = np.isin(groups, train_ids)
    te = np.isin(groups, test_ids)
    clf = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, class_weight="balanced",
        random_state=args.seed, n_jobs=-1,
    )
    clf.fit(X[tr], y[tr])
    pred = clf.predict(X[te])
    proba = clf.predict_proba(X[te])
    cm = confusion_matrix(y[te], pred, labels=LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        y[te], pred, labels=LABELS, zero_division=0
    )
    accuracy = float(np.mean(pred == y[te])) if len(y[te]) else 0.0
    macro_f1 = float(np.mean(f1))
    report = {
        "trained": True,
        "databases": list(DATABASES),
        "records_used": used,
        "limit_records": args.limit_records,
        "seed": args.seed,
        "fs_hz": FS,
        "window_seconds": WINDOW / FS,
        "bandpass_hz": [0.5, 40],
        "split": "by record id",
        "train_records": train_ids,
        "test_records": test_ids,
        "labels": LABELS,
        "confusion_matrix": cm.tolist(),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.tolist(),
        "note": "Asystole is not in this model. Test records were not used for training.",
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({
            "model": clf,
            "labels": list(clf.classes_),
            "test_records": test_ids,
            "train_records": train_ids,
            "feature_count": int(X.shape[1]),
        }, f)
    print(json.dumps({k: report[k] for k in ("confusion_matrix", "precision", "recall", "f1", "support")}, indent=2))
    _plot(cm)
    return 0


def _plot(cm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Annotation")
    ax.set_title("Held-out records only")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "docs", "results", "ecg_confusion.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
