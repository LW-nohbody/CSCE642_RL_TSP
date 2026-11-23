# AI Use Disclosure 

The files listed under "AI-written code" were written or reviewed by an AI coding assistant (Claude Code,
model Claude Opus 5.5) between 2026-11-16 and 2026-11-22.

## AI-written and reviewed code
| File | What it contains |
|---|---|
| `stochastic_tsp_env.py` | `StochasticTSPEnv`, a subclass of RL4CO's `TSPEnv`. The base reset/step logic is copied from RL4CO and marked. Additions: per-city traffic probability `p_i` and delay factor `f_i` (uniform by default, per-city via `traffic_prob_range` / `delay_factor_range`); traffic flags that change for unvisited cities after each action, at rates that keep city i delayed a fraction p_i of the time (10% per step at p_i = 0.5); delayed edges cost ×f_i with probability 0.5; closing edge back to the start; per-step `negative` or `inverse` reward; realised `tour_cost`; `expected_dist` for the greedy baselines; two sanity checks in `__main__`. |
| `baselines.py` | `GreedyPolicy`: nearest neighbour, either plain distance or expected cost with traffic. |
| `exploration.py` | `EpsilonGreedyPolicy`: random unvisited city with probability ε, otherwise traffic-aware nearest neighbour. |
| `double_q.py` | `DoubleQLearning`: tabular Double Q-learning. Two tables Q_A / Q_B keyed by `(current city, visited cities)`, one agent per map. |
| `dqn.py` | `DQN`: The state is a flat 7N vector (coordinates, visited, current city, traffic flag, traffic prob, delay factor − 1). It stores which cities are unvisited so that only those can be chosen, and `options.double` switches on the Double DQN target. |
| `run_policies.py` | Driver script that trains and compares every method on the same seeded test maps. Every method sees the same traffic random numbers on each map. Prints the average tour length. Options: `--reward`, `--per-city`, `--quick`. |