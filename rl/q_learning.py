"""Stage 6: Tabular Q-learning for simplified arrest response selection."""

import os
import pickle

import numpy as np

from rl.env import ACTIONS, N_ACTIONS, N_STATES, ArrestEpisode, legal_actions, load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q_PATH = os.path.join(ROOT, "rl", "q_tables.pkl")


def fixed_rule_action(pred_rhythm):
    """Baseline rule: shock any predicted VT/VF; CPR for predicted asystole; monitor normal."""
    if pred_rhythm in ("vt", "vf"):
        return 2
    if pred_rhythm == "asystole":
        return 1
    return 0


def state_index_from_values(pred_rhythm, conf, step_i, cpr_on, with_confidence=True, conf_thresh=0.65):
    r = {"normal": 0, "vt": 1, "vf": 2, "asystole": 3}.get(str(pred_rhythm).lower(), 3)
    tbin = 0 if step_i < 8 else 1 if step_i < 20 else 2 if step_i < 32 else 3
    conf_bit = 1 if (with_confidence and float(conf) >= conf_thresh) else 0
    return ((r * 2 + conf_bit) * 4 + tbin) * 2 + (1 if cpr_on else 0)


def select_greedy_action(q_table, state_idx, pred_rhythm):
    legal = legal_actions(pred_rhythm)
    vals = q_table[state_idx, list(legal)]
    best_pos = int(np.argmax(vals))
    return legal[best_pos]


def train_q_table(config, with_confidence=True, train_seed=1):
    """Train tabular Q-learning on ArrestEpisode using separate training episodes."""
    rng = np.random.default_rng(int(train_seed) * 997 + (11 if with_confidence else 29))
    q = np.zeros((N_STATES, N_ACTIONS), dtype=float)
    n_train = int(config["train_episodes"])
    alpha = float(config["alpha"])
    gamma = float(config["gamma"])
    eps_start = float(config["epsilon_start"])
    eps_end = float(config["epsilon_end"])

    for ep in range(n_train):
        frac = ep / max(1, n_train - 1)
        eps = eps_start + (eps_end - eps_start) * frac
        ep_seed = int(train_seed) * 100000 + ep + 1
        env = ArrestEpisode(config, ep_seed)

        while not env.done:
            pred, _, high = env.observe()
            s = env.state_index(pred, high, with_confidence)
            legal = legal_actions(pred)
            if rng.random() < eps:
                action = legal[int(rng.integers(0, len(legal)))]
            else:
                action = select_greedy_action(q, s, pred)

            _, _, reward, done = env.step(action)
            if done:
                target = reward
            else:
                n_pred, _, n_high = env.observe()
                s_next = env.state_index(n_pred, n_high, with_confidence)
                n_legal = legal_actions(n_pred)
                target = reward + gamma * float(np.max(q[s_next, list(n_legal)]))
            q[s, action] += alpha * (target - q[s, action])

    return q


def save_q_bundle(q_no_conf, q_with_conf, path=None):
    path = path or Q_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"q_no_conf": q_no_conf, "q_with_conf": q_with_conf}, f)


def load_q_bundle(path=None):
    path = path or Q_PATH
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def recommend_action(bundle, pred_rhythm, conf, step_i, cpr_on):
    """Recommend action name and source tag for live PulseTwin integration."""
    pred = str(pred_rhythm).lower()
    if bundle is not None and "q_with_conf" in bundle:
        s = state_index_from_values(pred, conf, step_i, cpr_on, with_confidence=True)
        act_id = select_greedy_action(bundle["q_with_conf"], s, pred)
        return ACTIONS[act_id], "rl-qtable (illustrative config.yaml)"
    act_id = fixed_rule_action(pred)
    return ACTIONS[act_id], "rule-fallback (no q_tables.pkl)"
