"""Simplified arrest episode. Shock is legal only for a predicted VT or VF."""

import numpy as np

RHYTHMS = ("normal", "vt", "vf", "asystole")
ACTIONS = ("monitor", "cpr", "shock")
SHOCKABLE_PRED = ("vt", "vf")


def load_config(path=None):
    import os
    import yaml
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def legal_actions(pred_rhythm):
    if pred_rhythm in SHOCKABLE_PRED:
        return (0, 1, 2)
    return (0, 1)  # never shock a predicted asystole or normal


class ArrestEpisode:
    def __init__(self, config, episode_seed):
        self.cfg = config
        self.seed = int(episode_seed)
        self.rng = np.random.default_rng(self.seed)
        names = list(config["true_rhythm_probs"].keys())
        p = np.array([config["true_rhythm_probs"][n] for n in names], dtype=float)
        p = p / p.sum()
        self.true = names[int(self.rng.choice(len(names), p=p))]
        self.step_i = 0
        self.cpr_on = 0
        self.done = False
        self.survived = False
        self.decayed = 1.0
        self.shocks = 0
        self.wrong_shocks = 0

    def _obs_rng(self):
        return np.random.default_rng(self.seed * 10007 + self.step_i * 17 + 3)

    def observe(self):
        rng = self._obs_rng()
        high = rng.random() < float(self.cfg["high_confidence_probability"])
        acc = self.cfg["observation_accuracy_high" if high else "observation_accuracy_low"]
        if rng.random() < acc:
            pred = self.true
        else:
            others = [r for r in ("vt", "vf", "asystole") if r != self.true]
            pred = others[int(rng.integers(0, len(others)))]
        conf = 0.9 if high else 0.4
        return pred, conf, high

    def state_index(self, pred, high, with_confidence):
        r = {"normal": 0, "vt": 1, "vf": 2, "asystole": 3}[pred]
        # 0-2 min, 2-5, 5-8, 8+ at 15 s steps -> 8, 20, 32, else
        tbin = 0 if self.step_i < 8 else 1 if self.step_i < 20 else 2 if self.step_i < 32 else 3
        conf_bit = 1 if (with_confidence and high) else 0
        return ((r * 2 + conf_bit) * 4 + tbin) * 2 + self.cpr_on

    def step(self, action):
        if self.done:
            raise RuntimeError("episode already finished")
        pred, conf, high = self.observe()
        legal = legal_actions(pred)
        if action not in legal:
            action = 1 if 1 in legal else legal[0]
        reward = float(self.cfg["reward_per_step"])
        shock_rng = np.random.default_rng(self.seed * 10009 + self.step_i * 13 + 9)
        if action == 1:
            self.cpr_on = 1
            if self.true in ("vt", "vf", "asystole"):
                reward += float(self.cfg["reward_cpr_pulseless"])
        elif action == 0:
            self.cpr_on = 0
        elif action == 2:
            self.cpr_on = 1  # resume CPR after a shock attempt
            self.shocks += 1
            rate = float(self.cfg["shock_success"].get(self.true, 0.0))
            if self.true not in ("vt", "vf"):
                self.wrong_shocks += 1
                reward += float(self.cfg["reward_wrong_shock"])
                self.decayed *= (1.0 - float(self.cfg["wrong_shock_extra_decay"]))
            elif shock_rng.random() < rate:
                self.survived = True
                self.done = True
                reward += float(self.cfg["reward_survive"])
                return pred, conf, reward, True
        decay = float(self.cfg["decay_per_step"])
        if self.cpr_on:
            decay *= float(self.cfg["cpr_decay_scale"])
        self.decayed *= (1.0 - decay)
        self.step_i += 1
        if self.step_i >= int(self.cfg["episode_steps"]):
            self.done = True
            end_rng = np.random.default_rng(self.seed * 10011 + 99)
            p = float(self.cfg["base_survival"]) * self.decayed
            p = max(0.0, min(1.0, p))
            if end_rng.random() < p:
                self.survived = True
                reward += float(self.cfg["reward_survive"])
        return pred, conf, reward, self.done


N_STATES = 4 * 2 * 4 * 2  # rhythm, confidence bit, time bin, cpr flag
N_ACTIONS = 3
