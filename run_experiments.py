"""
Run every method x reward-function pair on the stochastic-traffic TSP and collect metrics.

    .venv/bin/python run_experiments.py            # full budgets
    .venv/bin/python run_experiments.py --quick    # smoke test

Outputs (results/ by default): summary.csv, curves_<method>_<reward>.csv,
training_curves.png, cost_comparison.png, config.json
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from rl4co.envs.routing import TSPGenerator
from stochastic_tsp_env import StochasticTSPEnv
from train_loop import evaluate, make_test_set, train_method

BASELINES = ["random", "greedy", "greedy_traffic", "eps_greedy"]  # reward-independent
LEARNED = ["double_q", "dqn", "double_dqn", "reinforce"]

FULL = dict(eps_greedy_eps=0.1, dq_episodes=2000, dq_alpha=0.1, dq_gamma=0.9,
            dqn_batch_episodes=1500, dqn_parallel_envs=256, dqn_warmup=5000,
            reward_scale={"negative": 1.0, "inverse": 0.1},
            rf_epochs=20, rf_train_size=50_000, rf_val_size=2_000, rf_batch_size=512)
QUICK = dict(FULL, dq_episodes=50, dqn_batch_episodes=20, dqn_parallel_envs=64, dqn_warmup=500,
             rf_epochs=1, rf_train_size=2_048, rf_val_size=256, rf_batch_size=256)

COLORS = {"negative": "#2a78d6", "inverse": "#eb6834", "none": "#8a8a85"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--methods", nargs="+", default=BASELINES + LEARNED)
    p.add_argument("--rewards", nargs="+", default=["negative", "inverse"])
    p.add_argument("--num-loc", type=int, default=20)
    p.add_argument("--num-test", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--heterogeneous", action="store_true", help="per-city flip prob in [0.05,0.3]")
    p.add_argument("--out", default="results")
    p.add_argument("--plot-only", action="store_true", help="redraw plots from an existing results dir")
    args = p.parse_args()

    if args.plot_only:
        replot(args.out)
        return

    cfg = QUICK if args.quick else FULL
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    json.dump({**vars(args), **cfg}, open(os.path.join(args.out, "config.json"), "w"), indent=2)

    generator = TSPGenerator(num_loc=args.num_loc)
    test_td = make_test_set(args.num_loc, args.num_test if not args.quick else 128, device=device)
    rows, curves = [], {}
    summary_path = os.path.join(args.out, "summary.csv")

    for method in args.methods:
        rewards = ["none"] if method in BASELINES else args.rewards
        for reward in rewards:
            torch.manual_seed(args.seed)
            env = StochasticTSPEnv(generator, reward_type="negative" if reward == "none" else reward,
                                   heterogeneous_flip=args.heterogeneous, device=device)
            print(f"=== {method} / {reward} ===", flush=True)
            policy, curve, is_rl4co, train_time = train_method(method, env, generator, test_td, cfg, device)
            res = evaluate(env, policy, test_td, is_rl4co=is_rl4co)
            c = res["tour_cost"]
            row = {"method": method, "reward_type": reward,
                   "mean_tour_cost": c.mean().item(), "std_tour_cost": c.std().item(),
                   "median_tour_cost": c.median().item(),
                   "mean_return": res["return"].mean().item() if reward != "none" else float("nan"),
                   "train_time_s": train_time, "eval_time_s": res["eval_time"],
                   "n_test": len(c)}
            rows.append(row)
            print(row, flush=True)
            if curve:
                curves[(method, reward)] = pd.DataFrame(curve)
                curves[(method, reward)].to_csv(os.path.join(args.out, f"curves_{method}_{reward}.csv"), index=False)
            torch.save(c, os.path.join(args.out, f"costs_{method}_{reward}.pt"))
            # write incrementally so a crash keeps earlier results
            _write_summary(rows, summary_path)

    df = _write_summary(rows, summary_path)
    print(df.to_string(index=False))
    plot_costs(df, os.path.join(args.out, "cost_comparison.png"))
    plot_curves(curves, os.path.join(args.out, "training_curves.png"))


def _write_summary(rows, path):
    df = pd.DataFrame(rows)
    ref = df.loc[df.method == "greedy_traffic", "mean_tour_cost"]
    if len(ref):
        df["gap_vs_greedy_traffic_pct"] = 100 * (df.mean_tour_cost / ref.iloc[0] - 1)
    df.to_csv(path, index=False)
    return df


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#c3c2b7")
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors="#55554f", labelsize=9)
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_costs(df, path):
    df = df.copy()
    df["label"] = df.apply(lambda r: r.method if r.reward_type == "none" else f"{r.method} ({r.reward_type})", axis=1)
    df = df.sort_values("mean_tour_cost", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(df) + 1.2))
    ax.barh(df.label, df.mean_tour_cost, xerr=df.std_tour_cost, height=0.6,
            color=[COLORS[r] for r in df.reward_type], error_kw=dict(ecolor="#8a8a85", lw=1, capsize=2),
            edgecolor="white", linewidth=2)
    for y, (v, sd) in enumerate(zip(df.mean_tour_cost, df.std_tour_cost)):
        ax.text(v + sd + 0.08, y, f"{v:.3f}", va="center", ha="left", fontsize=8, color="#1a1a19")
    ax.set_xlim(0, (df.mean_tour_cost + df.std_tour_cost).max() * 1.12)
    _style(ax)
    ax.set_xlabel("Realised tour length under traffic (lower is better), mean ± std", color="#1a1a19")
    ax.set_title("TSP-20 with stochastic traffic: test-set tour length", loc="left", fontsize=11, pad=24)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in ("negative", "inverse", "none")]
    ax.legend(handles, ["negative-distance reward", "inverse-distance reward", "heuristic baseline"],
              frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(curves, path):
    """One panel per method (tour length for value-based methods); REINFORCE gets one panel per
    reward because its logged returns are on different scales (no dual axes)."""
    panels = []
    for m in sorted({m for m, _ in curves if m != "reinforce"}):
        panels.append((m, [r for r in ("negative", "inverse") if (m, r) in curves]))
    for r in ("negative", "inverse"):
        if ("reinforce", r) in curves:
            panels.append(("reinforce", [r]))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.8 * len(panels), 3.4), squeeze=False)
    for ax, (m, rewards) in zip(axes[0], panels):
        for reward in rewards:
            d = curves[(m, reward)]
            if "metric" in d:
                for metric, ls in (("train/reward", "-"), ("val/reward", "--")):
                    dd = d[d.metric == metric]
                    ax.plot(dd.step, dd["return"], color=COLORS[reward], lw=2, ls=ls,
                            label=metric.split("/")[0])
                ax.set_ylabel(f"episode return ({reward} reward)", fontsize=8)
                title = f"reinforce ({reward})"
            else:
                ax.plot(d.step, d.tour_cost, color=COLORS[reward], lw=2, label=f"{reward} reward")
                ax.set_ylabel("mean training tour length", fontsize=8)
                title = m
        _style(ax)
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("epoch" if m == "reinforce" else "training iteration", fontsize=8)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def replot(out):
    import glob
    df = pd.read_csv(os.path.join(out, "summary.csv"))
    curves = {}
    for f in glob.glob(os.path.join(out, "curves_*.csv")):
        stem = os.path.basename(f)[len("curves_"):-4]
        m, r = stem.rsplit("_", 1)
        curves[(m, r)] = pd.read_csv(f)
    plot_costs(df, os.path.join(out, "cost_comparison.png"))
    plot_curves(curves, os.path.join(out, "training_curves.png"))


if __name__ == "__main__":
    main()
