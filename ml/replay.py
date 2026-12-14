"""Stream windows from held-out test records. Training records are never opened."""

import os
import pickle

import numpy as np

from ml.asystole import is_asystole
from ml.features import FS, WINDOW, bandpass, window_features
from ml.train_ecg import MODEL_PATH, _load_record, _resample

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model(path=MODEL_PATH):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


class TestReplay:
    def __init__(self, bundle):
        self.bundle = bundle
        self.records = list(bundle["test_records"])
        self.model = bundle["model"]
        self.labels = list(bundle["labels"])
        self._windows = []
        self._i = 0
        self._prepare()

    def _prepare(self):
        train = set(self.bundle.get("train_records", []))
        for gid in self.records:
            if gid in train:
                raise RuntimeError(f"refusing to replay training record {gid}")
            name, rec = gid.split("/", 1)
            path = os.path.join(ROOT, "data", name, rec)
            sig, fs, sample, aux, _ = _load_record(path)
            sig250 = bandpass(_resample(sig, fs, FS), fs=FS)
            for start in range(0, len(sig250) - WINDOW + 1, WINDOW):
                self._windows.append(sig250[start:start + WINDOW])
        if not self._windows:
            raise RuntimeError("no test windows on disk")

    def next_window(self):
        w = self._windows[self._i % len(self._windows)]
        self._i += 1
        if is_asystole(w):
            return {
                "rhythm": "asystole",
                "p_normal": 0.0, "p_vt": 0.0, "p_vf": 0.0,
                "confidence": 1.0,
                "rhythm_source": "asystole-rule",
                "anim_bpm": 0.0,
                "window": w,
            }
        feat = window_features(w).reshape(1, -1)
        proba = self.model.predict_proba(feat)[0]
        by = {lab: float(p) for lab, p in zip(self.labels, proba)}
        # Forest classes are Normal / VT / VF only.
        order = [("normal", by.get("Normal", 0.0)), ("vt", by.get("VT", 0.0)), ("vf", by.get("VF", 0.0))]
        rhythm, conf = max(order, key=lambda it: it[1])
        anim = {"normal": 72.0, "vt": 180.0, "vf": 0.0}[rhythm]
        return {
            "rhythm": rhythm,
            "p_normal": by.get("Normal", 0.0),
            "p_vt": by.get("VT", 0.0),
            "p_vf": by.get("VF", 0.0),
            "confidence": conf,
            "rhythm_source": "random-forest",
            "anim_bpm": anim,
            "window": w,
        }
