"""Integration tests for Stage 7: atomic state.json, command dispatch, and end-to-end demo loop."""

import json

from app.main import PulseController
from app.state_io import write_state


def test_controller_handles_all_commands_in_demo_mode(tmp_path):
    sp = str(tmp_path / "state.json")
    cp = str(tmp_path / "command.json")
    ctrl = PulseController(height_cm=172.0, demo=True, state_path=sp, command_path=cp)
    write_state(ctrl.state, sp)

    with open(sp, "r", encoding="utf-8") as f:
        s0 = json.load(f)
    assert s0["demo"] is True
    assert s0["height_cm"] == 172.0
    assert len(s0["ecg"]) == 200

    # Arrest
    ctrl.handle_command("arrest", show_windows=False)
    assert ctrl.state["lying"] is True
    assert ctrl.state["show_hands"] is True
    assert ctrl.state["rl_action"] in ("monitor", "cpr", "shock")

    # CPR
    ctrl.handle_command("cpr", show_windows=False)
    ctrl.tick(show_windows=False)
    assert ctrl.state["mode"] == "cpr"
    assert 100.0 <= ctrl.state["cpr_bpm"] <= 120.0

    # Rhythms 1-4
    for cmd, expected in (
        ("rhythm_normal", "normal"),
        ("rhythm_vt", "vt"),
        ("rhythm_vf", "vf"),
        ("rhythm_asystole", "asystole"),
    ):
        ctrl.handle_command(cmd, show_windows=False)
        assert ctrl.state["rhythm"] == expected

    # Reset
    ctrl.handle_command("reset", show_windows=False)
    assert ctrl.state["lying"] is False
    assert ctrl.state["show_hands"] is False
    assert ctrl.state["rhythm"] == "normal"


def test_controller_command_polling_from_disk(tmp_path):
    sp = str(tmp_path / "state.json")
    cp = str(tmp_path / "command.json")
    ctrl = PulseController(height_cm=170.0, demo=True, state_path=sp, command_path=cp)
    with open(cp, "w", encoding="utf-8") as f:
        json.dump({"cmd": "arrest", "seq": 1}, f)
    ctrl.tick(show_windows=False)
    with open(sp, "r", encoding="utf-8") as f:
        out = json.load(f)
    assert out["mode"] == "arrest"
    assert out["lying"] is True
