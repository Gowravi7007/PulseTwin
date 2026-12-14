"""Tests for Stage 4: CPR rate tracking, faster/good/slower cues, and real-person safety gate."""

import ast
import math
import os
from types import SimpleNamespace

import pytest

from vision import cpr_coach


def _make_pose(horizontal_person=False):
    pts = {i: (0.5, 0.5, 0.1) for i in range(33)}
    if horizontal_person:
        pts[cpr_coach.NOSE] = (0.15, 0.65, 0.95)
        pts[cpr_coach.L_SHOULDER] = (0.28, 0.66, 0.95)
        pts[cpr_coach.R_SHOULDER] = (0.28, 0.62, 0.95)
        pts[cpr_coach.L_HIP] = (0.56, 0.67, 0.95)
        pts[cpr_coach.R_HIP] = (0.56, 0.63, 0.95)
        pts[cpr_coach.L_ANKLE] = (0.86, 0.66, 0.95)
        pts[cpr_coach.R_ANKLE] = (0.86, 0.64, 0.95)
    else:
        # Kneeling rescuer beside a pillow/manikin: ankles hidden, torso upright.
        pts[cpr_coach.NOSE] = (0.35, 0.25, 0.9)
        pts[cpr_coach.L_SHOULDER] = (0.36, 0.40, 0.9)
        pts[cpr_coach.R_SHOULDER] = (0.38, 0.40, 0.9)
        pts[cpr_coach.L_HIP] = (0.34, 0.65, 0.9)
        pts[cpr_coach.R_HIP] = (0.36, 0.65, 0.9)
        pts[cpr_coach.L_WRIST] = (0.55, 0.72, 0.9)
        pts[cpr_coach.R_WRIST] = (0.56, 0.72, 0.9)
    return [SimpleNamespace(x=pts[i][0], y=pts[i][1], visibility=pts[i][2]) for i in range(33)]


def _simulate_rate(target_bpm, seconds=5.0, fps=30.0):
    tracker = cpr_coach.CprRateTracker()
    freq = target_bpm / 60.0
    n = int(seconds * fps)
    bpm, cue = 0.0, ""
    for i in range(n):
        t = i / fps
        y = 0.70 + 0.05 * math.sin(2.0 * math.pi * freq * t)
        bpm, cue = tracker.update(t, y)
    return bpm, cue


def test_cpr_rate_tracking_faster_good_slower():
    bpm_slow, cue_slow = _simulate_rate(80.0)
    assert bpm_slow == pytest.approx(80.0, abs=4.0)
    assert "faster" in cue_slow
    assert "depth" not in cue_slow.lower()

    bpm_good, cue_good = _simulate_rate(110.0)
    assert bpm_good == pytest.approx(110.0, abs=4.0)
    assert "good" in cue_good
    assert "depth not measured" in cue_good

    bpm_fast, cue_fast = _simulate_rate(138.0)
    assert bpm_fast == pytest.approx(138.0, abs=5.0)
    assert "slower" in cue_fast


def test_lying_person_safety_stop():
    assert cpr_coach.is_lying_person(_make_pose(horizontal_person=True))
    assert not cpr_coach.is_lying_person(_make_pose(horizontal_person=False))


def test_demo_cpr_session():
    sess = cpr_coach.CprSession(demo=True, show_window=False)
    sess.start()
    bpm, cue, src, blocked, quit_req = sess.step()
    sess.close()
    assert src == "demo"
    assert not blocked
    assert not quit_req
    assert 100.0 <= bpm <= 120.0
    assert "good" in cue


def test_vision_never_saves_images_or_video():
    vision_dir = os.path.dirname(cpr_coach.__file__)
    forbidden = {"imwrite", "VideoWriter", "imencode"}
    for fname in os.listdir(vision_dir):
        if not fname.endswith(".py"):
            continue
        with open(os.path.join(vision_dir, fname), "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                raise AssertionError(f"Forbidden media export {node.attr} in {fname}")
            if isinstance(node, ast.Name) and node.id in forbidden:
                raise AssertionError(f"Forbidden media export {node.id} in {fname}")
