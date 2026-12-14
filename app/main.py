"""PulseTwin integrated Python controller.

Reads commands from runtime/command.json, runs Vision/ML/RL modules,
launches the C++ OpenGL renderer, and writes runtime/state.json at ~20 Hz.
"""

import argparse
import os
import pickle
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.state_io import COMMAND_PATH, STATE_PATH, default_state, read_command, write_state
from ml import asystole, features, replay, signals
from ml.train_ecg import MODEL_PATH
from rl import q_learning
from vision import cpr_coach

RENDERER_EXE = os.path.join(ROOT, "bin", "Debug", "PulseTwin.exe")
RENDERER_REL = os.path.join(ROOT, "bin", "Release", "PulseTwin.exe")


class PulseController:
    """Stateful orchestrator bridging Vision, ECG ML, RL, and the C++ renderer."""

    def __init__(self, height_cm=170.0, demo=False, state_path=None, command_path=None):
        self.demo_mode = bool(demo)
        self.state_path = state_path or STATE_PATH
        self.command_path = command_path or COMMAND_PATH
        self.state = default_state(height_cm, demo=True)
        self.last_cmd_seq = self._initial_seq()

        self.ecg_bundle = self._load_ecg_bundle()
        self.test_replay = None
        if not self.demo_mode and self.ecg_bundle is not None:
            try:
                self.test_replay = replay.TestReplay(self.ecg_bundle)
            except Exception:
                self.test_replay = None

        self.q_bundle = q_learning.load_q_bundle()
        self.cpr_session = None
        self.arrest_step = 0
        self.last_replay_t = 0.0
        self._refresh_demo_flag()

    def _initial_seq(self):
        cmd = read_command(self.command_path)
        return int(cmd.get("seq", 0)) if isinstance(cmd, dict) else 0

    def _load_ecg_bundle(self):
        if not os.path.isfile(MODEL_PATH):
            return None
        try:
            with open(MODEL_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None

    def _refresh_demo_flag(self):
        rhythm_demo = str(self.state["rhythm_source"]).startswith("demo")
        cpr_demo = self.state["mode"] == "cpr" and self.state["cpr_source"] == "demo"
        self.state["demo"] = bool(self.demo_mode or rhythm_demo or cpr_demo)

    def _apply_rl(self):
        cpr_on = 1 if self.state["mode"] == "cpr" else 0
        act, src = q_learning.recommend_action(
            self.q_bundle,
            self.state["rhythm"],
            self.state["confidence"],
            self.arrest_step,
            cpr_on,
        )
        self.state["rl_action"] = act
        self.state["rl_source"] = src

    def _set_synthetic_rhythm(self, rhythm, seed=0):
        w = signals.synthetic(rhythm, seconds=4, fs=features.FS, seed=seed)
        if rhythm == "asystole" or asystole.is_asystole(w):
            self.state["rhythm"] = "asystole"
            self.state["p_normal"] = 0.0
            self.state["p_vt"] = 0.0
            self.state["p_vf"] = 0.0
            self.state["confidence"] = 1.0
            self.state["rhythm_source"] = "demo-asystole-rule"
            self.state["anim_bpm"] = 0.0
        elif self.ecg_bundle is not None:
            feat = features.window_features(features.bandpass(w, fs=features.FS)).reshape(1, -1)
            proba = self.ecg_bundle["model"].predict_proba(feat)[0]
            by = {lab: float(p) for lab, p in zip(self.ecg_bundle["labels"], proba)}
            self.state["rhythm"] = rhythm
            self.state["p_normal"] = by.get("Normal", 0.0)
            self.state["p_vt"] = by.get("VT", 0.0)
            self.state["p_vf"] = by.get("VF", 0.0)
            self.state["confidence"] = max(by.values()) if by else 0.0
            self.state["rhythm_source"] = "demo-synth+forest"
            self.state["anim_bpm"] = {"normal": 72.0, "vt": 180.0, "vf": 0.0}[rhythm]
        else:
            self.state["rhythm"] = rhythm
            self.state["p_normal"] = 1.0 if rhythm == "normal" else 0.0
            self.state["p_vt"] = 1.0 if rhythm == "vt" else 0.0
            self.state["p_vf"] = 1.0 if rhythm == "vf" else 0.0
            self.state["confidence"] = 1.0
            self.state["rhythm_source"] = "demo-rule"
            self.state["anim_bpm"] = {"normal": 72.0, "vt": 180.0, "vf": 0.0}[rhythm]
        self.state["ecg"] = signals.display_samples(w, 200)
        self._apply_rl()
        self._refresh_demo_flag()

    def _advance_replay_window(self):
        if self.test_replay is None:
            self._set_synthetic_rhythm("vf", seed=self.arrest_step)
            return
        res = self.test_replay.next_window()
        self.state["rhythm"] = res["rhythm"]
        self.state["p_normal"] = res["p_normal"]
        self.state["p_vt"] = res["p_vt"]
        self.state["p_vf"] = res["p_vf"]
        self.state["confidence"] = res["confidence"]
        self.state["rhythm_source"] = f"test-replay:{res['rhythm_source']}"
        self.state["anim_bpm"] = res["anim_bpm"]
        self.state["ecg"] = signals.display_samples(res["window"], 200)
        self._apply_rl()
        self._refresh_demo_flag()

    def _stop_cpr(self):
        if self.cpr_session is not None:
            self.cpr_session.close()
            self.cpr_session = None

    def handle_command(self, cmd_name, input_fn=input, show_windows=True):
        (void_input := input_fn)
        if cmd_name == "arrest":
            self._stop_cpr()
            self.state["mode"] = "arrest"
            self.state["lying"] = True
            self.state["show_hands"] = True
            self.arrest_step = 0
            self.last_replay_t = time.monotonic()
            self._advance_replay_window()
            self.state["status"] = "Simulated arrest pose (lower sternum hand placement). Press C for CPR coach."

        elif cmd_name == "cpr":
            self._stop_cpr()
            self.state["mode"] = "cpr"
            self.state["lying"] = True
            self.state["show_hands"] = True
            self.cpr_session = cpr_coach.CprSession(demo=self.demo_mode, show_window=show_windows)
            self.cpr_session.start()
            self.state["cpr_source"] = self.cpr_session.source
            self.state["status"] = "CPR coach active (pillow/manikin side view only, rate not depth)."

        elif cmd_name == "reset":
            self._stop_cpr()
            self.state["mode"] = "idle"
            self.state["lying"] = False
            self.state["show_hands"] = False
            self.state["cpr_bpm"] = -1.0
            self.state["cpr_cue"] = ""
            self.state["cpr_source"] = "none"
            self._set_synthetic_rhythm("normal")
            self.state["status"] = "Reset to standing baseline."

        elif cmd_name == "rhythm_normal":
            self._set_synthetic_rhythm("normal")
            self.state["status"] = "Simulated Normal sinus rhythm."
        elif cmd_name == "rhythm_vt":
            self._set_synthetic_rhythm("vt")
            self.state["status"] = "Simulated Ventricular Tachycardia (pulseless)."
        elif cmd_name == "rhythm_vf":
            self._set_synthetic_rhythm("vf")
            self.state["status"] = "Simulated Ventricular Fibrillation."
        elif cmd_name == "rhythm_asystole":
            self._set_synthetic_rhythm("asystole")
            self.state["status"] = "Simulated Asystole (flatline rule)."

        self._refresh_demo_flag()
        write_state(self.state, self.state_path)

    def tick(self, input_fn=input, show_windows=True):
        cmd = read_command(self.command_path)
        if isinstance(cmd, dict):
            seq = int(cmd.get("seq", 0))
            if seq != self.last_cmd_seq:
                self.last_cmd_seq = seq
                self.handle_command(cmd.get("cmd", ""), input_fn=input_fn, show_windows=show_windows)

        now = time.monotonic()
        if self.state["mode"] == "arrest" and self.test_replay is not None and (now - self.last_replay_t) >= 4.0:
            self.last_replay_t = now
            self.arrest_step += 1
            self._advance_replay_window()

        if self.cpr_session is not None:
            bpm, cue, src, blocked, quit_req = self.cpr_session.step()
            self.state["cpr_bpm"] = float(bpm)
            self.state["cpr_cue"] = cue
            self.state["cpr_source"] = src
            if blocked:
                self.state["status"] = cue
            if quit_req:
                self._stop_cpr()
                self.state["mode"] = "arrest"

        self._refresh_demo_flag()
        write_state(self.state, self.state_path)


def _find_renderer():
    for p in (RENDERER_EXE, RENDERER_REL):
        if os.path.isfile(p):
            return p
    return None


def main():
    parser = argparse.ArgumentParser(description="PulseTwin integrated educational simulation.")
    parser.add_argument("--demo", action="store_true", help="Run in DEMO DATA mode without camera or PhysioNet.")
    parser.add_argument("--height", type=float, default=None, help="Typed height in cm (skips console prompt).")
    parser.add_argument("--no-renderer", action="store_true", help="Run Python controller only without launching C++ exe.")
    args = parser.parse_args()

    h = float(args.height) if args.height is not None else 170.0

    ctrl = PulseController(height_cm=h, demo=args.demo)
    write_state(ctrl.state, ctrl.state_path)

    proc = None
    if not args.no_renderer:
        exe = _find_renderer()
        if exe is None:
            print("Renderer executable not found in bin/Debug or bin/Release.")
            return 1
        proc = subprocess.Popen([exe], cwd=ROOT)

    print("PulseTwin running (heart-only). Keys in renderer: 1-4 rhythm, C CPR coach, A arrest, R reset, X explode, V view, L labels, Esc quit.")
    try:
        while True:
            if proc is not None and proc.poll() is not None:
                break
            ctrl.tick()
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        ctrl._stop_cpr()
        if proc is not None and proc.poll() is None:
            proc.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
