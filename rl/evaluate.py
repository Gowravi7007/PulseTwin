"""Paired RL evaluation: fixed rules vs RL (no confidence) vs RL (with confidence)."""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rl.env import ArrestEpisode, load_config
from rl.q_learning import (
    Q_PATH,
    fixed_rule_action,
    save_q_bundle,
    select_greedy_action,
    train_q_table,
)

REPORT_PATH = os.path.join(ROOT, "docs", "results", "rl_report.json")
PLOT_PATH = os.path.join(ROOT, "docs", "results", "rl_comparison.png")


def run_paired_episodes(config, policy_fn, n_episodes=None, master_seed=None):
    n_ep = int(n_episodes if n_episodes is not None else config["n_episodes"])
    base = int(master_seed if master_seed is not None else config["episode_master_seed"])
    survived = 0
    total_reward = 0.0
    total_shocks = 0
    total_wrong_shocks = 0

    for ep in range(n_ep):
        env = ArrestEpisode(config, base + ep)
        ep_reward = 0.0
        while not env.done:
            pred, conf, high = env.observe()
            action = policy_fn(env, pred, conf, high)
            _, _, r, _ = env.step(action)
            ep_reward += r
        if env.survived:
            survived += 1
        total_reward += ep_reward
        total_shocks += env.shocks
        total_wrong_shocks += env.wrong_shocks

    return {
        "survival_rate": survived / float(n_ep),
        "mean_reward": total_reward / float(n_ep),
        "shocks_per_1000": total_shocks * (1000.0 / float(n_ep)),
        "wrong_shocks_per_1000": total_wrong_shocks * (1000.0 / float(n_ep)),
    }


def evaluate_all(config=None):
    cfg = config or load_config()
    seeds = [int(s) for s in cfg["seeds"]]
    n_ep = int(cfg["n_episodes"])

    fixed_res = run_paired_episodes(cfg, lambda env, pred, conf, high: fixed_rule_action(pred))
    no_conf_runs = []
    with_conf_runs = []
    saved_pair = None

    for seed in seeds:
        q_no = train_q_table(cfg, with_confidence=False, train_seed=seed)
        q_yes = train_q_table(cfg, with_confidence=True, train_seed=seed)
        if saved_pair is None:
            saved_pair = (q_no, q_yes)

        r_no = run_paired_episodes(
            cfg,
            lambda env, pred, conf, high, q=q_no: select_greedy_action(
                q, env.state_index(pred, high, False), pred
            ),
        )
        r_yes = run_paired_episodes(
            cfg,
            lambda env, pred, conf, high, q=q_yes: select_greedy_action(
                q, env.state_index(pred, high, True), pred
            ),
        )
        no_conf_runs.append(r_no)
        with_conf_runs.append(r_yes)

    def summarise_runs(runs):
        keys = ("survival_rate", "mean_reward", "shocks_per_1000", "wrong_shocks_per_1000")
        out = {}
        for k in keys:
            vals = [r[k] for r in runs]
            out[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "per_seed": vals,
            }
        return out

    report = {
        "illustrative": bool(cfg.get("illustrative", True)),
        "note": cfg.get("note", "Invented for the simulation. Not a medical prediction."),
        "n_episodes": n_ep,
        "seeds": seeds,
        "episode_master_seed": int(cfg["episode_master_seed"]),
        "fixed_rules": fixed_res,
        "rl_no_confidence": summarise_runs(no_conf_runs),
        "rl_with_confidence": summarise_runs(with_conf_runs),
    }

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    save_q_bundle(saved_pair[0], saved_pair[1], path=Q_PATH)
    _plot(report)
    return report


def _plot(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["Fixed Rules", "RL (no conf)", "RL (with conf)"]
    surv_mean = [
        report["fixed_rules"]["survival_rate"] * 100.0,
        report["rl_no_confidence"]["survival_rate"]["mean"] * 100.0,
        report["rl_with_confidence"]["survival_rate"]["mean"] * 100.0,
    ]
    surv_std = [
        0.0,
        report["rl_no_confidence"]["survival_rate"]["std"] * 100.0,
        report["rl_with_confidence"]["survival_rate"]["std"] * 100.0,
    ]

    rew_mean = [
        report["fixed_rules"]["mean_reward"],
        report["rl_no_confidence"]["mean_reward"]["mean"],
        report["rl_with_confidence"]["mean_reward"]["mean"],
    ]
    rew_std = [
        0.0,
        report["rl_no_confidence"]["mean_reward"]["std"],
        report["rl_with_confidence"]["mean_reward"]["std"],
    ]

    ws_mean = [
        report["fixed_rules"]["wrong_shocks_per_1000"],
        report["rl_no_confidence"]["wrong_shocks_per_1000"]["mean"],
        report["rl_with_confidence"]["wrong_shocks_per_1000"]["mean"],
    ]
    ws_std = [
        0.0,
        report["rl_no_confidence"]["wrong_shocks_per_1000"]["std"],
        report["rl_with_confidence"]["wrong_shocks_per_1000"]["std"],
    ]

    colors = ["#6c7a89", "#d9822b", "#2b7de9"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    panels = [
        (axes[0], surv_mean, surv_std, "Survival Rate (%)", (0, 100)),
        (axes[1], rew_mean, rew_std, "Mean Episode Return", None),
        (axes[2], ws_mean, ws_std, "Wrong Shocks / 1000 Eps", None),
    ]
    for ax, means, stds, ylabel, ylim in panels:
        bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors, edgecolor="#222222", alpha=0.9)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        if ylim:
            ax.set_ylim(*ylim)
        for bar, m, s in zip(bars, means, stds):
            y_pos = m + s + (0.04 * (ax.get_ylim()[1] - ax.get_ylim()[0])) if m >= 0 else m - s - (0.06 * (ax.get_ylim()[1] - ax.get_ylim()[0]))
            va = "bottom" if m >= 0 else "top"
            ax.text(bar.get_x() + bar.get_width() / 2.0, y_pos,
                    f"{m:.2f}", ha="center", va=va, fontsize=9)
        lo_y, hi_y = ax.get_ylim()
        pad = 0.14 * (hi_y - lo_y)
        ax.set_ylim(lo_y - (pad if lo_y < 0 else 0), hi_y + pad)
        ax.tick_params(axis="x", labelsize=8.5)

    fig.suptitle(
        f"Paired Arrest Policy Comparison ({report['n_episodes']} identical episodes, {len(report['seeds'])} training seeds)\n"
        "Illustrative virtual-patient probabilities (rl/config.yaml) — not clinical survival rates",
        fontsize=10.5,
    )
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    rep = evaluate_all()
    print(json.dumps(rep, indent=2))
