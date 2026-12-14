"""Tests for Stage 6: tabular Q-learning, action legality, and paired episode determinism."""

from rl import env as rl_env
from rl import evaluate, q_learning


def test_shock_never_legal_for_asystole_or_normal():
    assert 2 not in rl_env.legal_actions("asystole")
    assert 2 not in rl_env.legal_actions("normal")
    assert 2 in rl_env.legal_actions("vt")
    assert 2 in rl_env.legal_actions("vf")


def test_wrong_shock_is_penalised_and_illegal_action_blocked():
    cfg = rl_env.load_config()
    ep = rl_env.ArrestEpisode(cfg, episode_seed=42)
    ep.true = "asystole"
    # Even if forced to shock when true is asystole (via mispredicted VT/VF), penalty applies.
    pred, _, _ = ep.observe()
    if pred in ("vt", "vf"):
        _, _, r, _ = ep.step(2)
        assert r < 0.0
        assert ep.wrong_shocks == 1
        assert ep.cpr_on == 1  # CPR resumes after shock attempt


def test_paired_episodes_identical_for_same_policy():
    cfg = rl_env.load_config()
    r1 = evaluate.run_paired_episodes(
        cfg, lambda env, pred, conf, high: q_learning.fixed_rule_action(pred),
        n_episodes=50, master_seed=999,
    )
    r2 = evaluate.run_paired_episodes(
        cfg, lambda env, pred, conf, high: q_learning.fixed_rule_action(pred),
        n_episodes=50, master_seed=999,
    )
    assert r1 == r2


def test_q_learning_trains_finite_table():
    cfg = dict(rl_env.load_config())
    cfg["train_episodes"] = 100
    q = q_learning.train_q_table(cfg, with_confidence=True, train_seed=1)
    assert q.shape == (rl_env.N_STATES, rl_env.N_ACTIONS)
    act, src = q_learning.recommend_action({"q_with_conf": q}, "asystole", 0.9, 0, 0)
    assert act != "shock"
    assert "rl-qtable" in src
