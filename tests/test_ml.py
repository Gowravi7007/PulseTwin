"""Tests for Stage 5: ECG ML pipeline, record-level splits, asystole rule, and replay guard."""

import numpy as np
import pytest

from ml import annotations, asystole, features, replay, signals, train_ecg


def test_rhythm_mapping_drops_vfl_and_unknown():
    assert annotations.map_rhythm("(N") == "Normal"
    assert annotations.map_rhythm("(NSR\x00") == "Normal"
    assert annotations.map_rhythm("(VT") == "VT"
    assert annotations.map_rhythm("(VF") == "VF"
    assert annotations.map_rhythm("(VFIB") == "VF"
    assert annotations.map_rhythm("(VFL") is None
    assert annotations.map_rhythm("(AFIB") is None


def test_cudb_bracket_symbols_and_transition_drop():
    changes = annotations.rhythm_changes([0, 1000, 3000], ["", "", ""], symbols=["N", "[", "]"])
    assert annotations.label_window(changes, 0, 1000) is None
    assert annotations.label_window(changes, 1000, 2000) == "VF"
    assert annotations.label_window(changes, 2500, 3500) is None


def test_record_split_disjoint():
    ids = [f"db/{i}" for i in range(12)]
    tr, te = annotations.split_records(ids, 0.25, seed=7)
    assert len(tr) + len(te) == len(ids)
    assert set(tr).isdisjoint(set(te))


def test_asystole_rule_on_synthetic_strips():
    assert asystole.is_asystole(signals.synthetic("asystole", seed=1))
    assert not asystole.is_asystole(signals.synthetic("normal", seed=1))
    assert not asystole.is_asystole(signals.synthetic("vt", seed=1))
    assert not asystole.is_asystole(signals.synthetic("vf", seed=1))


def test_window_features_and_bandpass():
    sig = signals.synthetic("normal", seconds=4, fs=features.FS, seed=2)
    assert len(sig) == features.WINDOW
    bp = features.bandpass(sig, fs=features.FS)
    feat = features.window_features(bp, fs=features.FS)
    assert feat.shape == (19,)
    assert np.all(np.isfinite(feat))


def test_windows_for_record_resamples_and_labels():
    fs = 360.0
    sig = np.concatenate([
        signals.synthetic("normal", seconds=4, fs=360, seed=0),
        signals.synthetic("vt", seconds=4, fs=360, seed=1),
        signals.synthetic("vf", seconds=4, fs=360, seed=2),
    ])
    ann_sample = [0, int(4 * fs), int(8 * fs)]
    aux = ["(N", "(VT", "(VF"]
    xs, ys = train_ecg.windows_for_record("test/1", sig, fs, ann_sample, aux)
    assert ys == ["Normal", "VT", "VF"]
    assert len(xs) == 3


def test_replay_refuses_training_record():
    bundle = {
        "model": None,
        "labels": ["Normal", "VT", "VF"],
        "train_records": ["mitdb/100"],
        "test_records": ["mitdb/100"],
    }
    with pytest.raises(RuntimeError, match="refusing to replay training record"):
        replay.TestReplay(bundle)
