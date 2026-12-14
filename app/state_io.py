"""Atomic state.json writer. The C++ renderer reads this file about 20 times a second."""

import json
import os

RUNTIME = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime")
STATE_PATH = os.path.join(RUNTIME, "state.json")
COMMAND_PATH = os.path.join(RUNTIME, "command.json")


def default_state(height_cm, demo=True):
    ecg = _sample_ecg("normal")
    return {
        "demo": demo,
        "mode": "idle",
        "height_cm": float(height_cm),
        "shoulder": 0.25,
        "hip": 0.19,
        "torso": 0.30,
        "arm": 0.34,
        "leg": 0.47,
        "body_source": "demo",
        "rhythm": "normal",
        "anim_bpm": 72.0,
        "p_normal": 1.0,
        "p_vt": 0.0,
        "p_vf": 0.0,
        "confidence": 0.0,
        "rhythm_source": "demo-rule",
        "rl_action": "monitor",
        "rl_source": "none",
        "cpr_bpm": -1.0,
        "cpr_cue": "",
        "cpr_source": "none",
        "whtr": -1.0,
        "whtr_lo": -1.0,
        "whtr_hi": -1.0,
        "whtr_band": "",
        "whtr_note": "",
        "whtr_source": "none",
        "status": "Educational simulation. Height was typed, not estimated.",
        "ecg": ecg,
        "lying": False,
        "show_hands": False,
    }


def write_state(state, path=None):
    import time
    path = path or STATE_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.005)


def read_command(path=None):
    path = path or COMMAND_PATH
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _sample_ecg(rhythm, n=200):
    import math
    out = []
    for i in range(n):
        t = i / 50.0
        if rhythm == "asystole":
            y = 0.01 * math.sin(t * 3.0)
        elif rhythm == "vf":
            y = 0.55 * math.sin(t * 31.0) * math.sin(t * 7.3) + 0.25 * math.sin(t * 18.0)
        elif rhythm == "vt":
            u = (t % 0.34) / 0.34
            y = math.exp(-18.0 * (u - 0.25) ** 2) - 0.35 * math.exp(-40.0 * (u - 0.18) ** 2)
        else:
            u = (t % 0.83) / 0.83
            y = (0.12 * math.exp(-80 * (u - 0.18) ** 2)
                 + math.exp(-400 * (u - 0.32) ** 2)
                 - 0.2 * math.exp(-500 * (u - 0.34) ** 2)
                 + 0.28 * math.exp(-40 * (u - 0.55) ** 2))
        out.append(round(y, 4))
    return out
