# AI Use Disclosure

All files listed below as "new" were written by an AI coding assistant (Claude Code, model
Claude Opus 5.5) on 2026-11-16, on the `policy` branch, from the team's project plan. The team's
pre-existing files (`custom_env.py`, `custom_policy.py`, `train.py`, `test.py`, `README.md`) were
**not modified** by the assistant.

## Environment / tooling changes
| File | Change |
|---|---|
| `.venv/` | Created with `uv venv .venv --python 3.12` (system Python lacked `ensurepip`). Dependencies installed with `uv pip install rl4co matplotlib pandas tqdm`. |
| `requirements.txt` | Replaced the single unpinned `rl4co` line with pinned versions of the installed key packages (rl4co 0.7.0, torch 2.15.0, tensordict, torchrl, lightning, numpy, pandas, matplotlib, tqdm). |
| `.gitignore` | Kept `.venv/`; added `__pycache__/`, lightning/checkpoint dirs, `results/**/*.pt`, `*.log`, `AI_USE.md`, `CLAUDE.md`. |

## New code
| File | What it contains |
|---|---|
| `stochastic_tsp_env.py` | `StochasticTSPEnv`, a subclass of RL4CO's `TSPEnv`. Reset/step/reward are reimplemented (RL4CO's base logic is copied and marked); adds per-city delay flags, 10% flip of unvisited cities after each action, 50%-chance +10% cost on delayed edges, closing edge, `negative` and `inverse` reward types, per-step rewards, realised `tour_cost`, optional heterogeneous per-city flip probabilities, a dedicated RNG for common-random-number evaluation, and `__main__` sanity checks. |
| `exploration.py` | `epsilon_greedy`, `masked_argmax`, `random_valid`, epsilon schedules, and the ε-greedy-over-nearest-neighbour baseline policy. |
| `baselines.py` | `GreedyPolicy` – nearest-neighbour with or without expected-traffic costs. |
| `double_q.py` | Tabular Double Q-learning (`Q[current, next, delayed(next)]`, one table pair per instance, vectorised over the test set) and its training loop. |
| `dqn.py` | Per-city-feature Q-network, GPU replay buffer, DQN and Double-DQN agents (Huber Bellman loss, target network, grad clipping) and training loop over freshly sampled instances. |
| `reinforce_rl4co.py` | Thin wrapper that trains RL4CO's `REINFORCE` + `AttentionModelPolicy` (rollout baseline) with `RL4COTrainer` – RL4CO code used unchanged – and an evaluation wrapper. |
| `train_loop.py` | Fixed seeded test set, generic `rollout`, `evaluate` (common random numbers for traffic), and `train_method` dispatcher. |
| `run_experiments.py` | CLI that runs all methods × reward functions, writes `results/summary.csv`, learning-curve CSVs and plots. |
| `METRICS.md` | Written from the generated `results/` files. |

## What a human should double-check
- Hyperparameters (γ, α, ε schedules, budgets) were chosen by the assistant, not tuned.
- The inverse reward clamps distances at 0.01 and DQN scales inverse rewards by 0.1 (design choice).
- The AttentionModel policy does not observe traffic flags (RL4CO's TSP embedding is coordinates-only).
