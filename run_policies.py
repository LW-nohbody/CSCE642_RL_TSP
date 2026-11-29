"""
Train and compare the policies on StochasticTSPEnv.

Usage:
  .venv/bin/python run_policies.py                       # per-city traffic, negative reward
  .venv/bin/python run_policies.py --reward inverse --seed 1
  .venv/bin/python run_policies.py --quick               # a few episodes, just to check it runs
  .venv/bin/python run_policies.py --validate --seed 0   # tuning on validation maps
Results are appended to results.csv (per-map tour lengths) and results_curves.csv (training curves).
"""

import argparse
import os
import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from lightning.pytorch.loggers import CSVLogger

from rl4co.envs.routing import TSPGenerator
from rl4co.models import AttentionModelPolicy, REINFORCE
from rl4co.utils import RL4COTrainer
from stochastic_tsp_env import StochasticTSPEnv
from baselines import GreedyPolicy
from exploration import EpsilonGreedyPolicy
from double_q import DoubleQLearning
from dqn import DQN

NUM_LOC = 20
TEST_MAPS = 1000  # every method is tested on these maps
DQ_MAPS = 100  # Double Q needs one agent per map, so it uses only the first 100 test maps
VALIDATION_MAPS = 10  # used for tuning (--validate)
REINFORCE_DATA = 50_000  # REINFORCE training maps per epoch
TEST_SEED = 1234  # fixes the test maps (and their traffic prob / delay factor)
VALIDATION_SEED = 999


def run_tour(env, instance, choose_city, seed):
    """Run one tour on the map `instance` (locs, traffic_prob, delay_factor), choosing cities with
    choose_city(td). Returns the tour length.
    The seed fixes the traffic random numbers, so every method sees the same traffic on a test map.
    fork_rng restores torch's random state afterwards, so evaluation does not change the training randomness."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        td = env.reset(instance.unsqueeze(0))
        td.set("action", torch.tensor([0]))  # start at city 0
        td = env.step(td)["next"]
        while not td["done"].all():
            td.set("action", torch.tensor([int(choose_city(td))]))
            td = env.step(td)["next"]
    return td["tour_cost"].item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reward", choices=["negative", "inverse"], default="negative")
    parser.add_argument("--seed", type=int, default=0, help="training seed")
    parser.add_argument("--validate", action="store_true", help="use the validation maps (for tuning)")
    parser.add_argument("--dq-episodes", type=int, default=1500, help="Double Q episodes per map")
    parser.add_argument("--dqn-episodes", type=int, default=10000)
    parser.add_argument("--reinforce-epochs", type=int, default=20)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    n_maps, dq_maps, reinforce_data = TEST_MAPS, DQ_MAPS, REINFORCE_DATA
    map_seed, out = TEST_SEED, "results"
    if args.validate:
        n_maps, dq_maps, map_seed, out = VALIDATION_MAPS, VALIDATION_MAPS, VALIDATION_SEED, "results_validation"
    if args.quick:
        n_maps, dq_maps, reinforce_data, out = 2, 2, 1_000, "results_quick"
        args.dq_episodes, args.dqn_episodes, args.reinforce_epochs = 50, 20, 1

    torch.set_num_threads(1)  # many torch threads is what is making small DQN updates much slower
    generator = TSPGenerator(num_loc=NUM_LOC)
    # per-city traffic: traffic prob p_i ~ U[0.05, 0.95] and delay factor f_i ~ U[1.1, 2.0], fixed per map
    env = StochasticTSPEnv(generator, reward_type=args.reward, traffic_prob_range=(0.05, 0.95), delay_factor_range=(1.1, 2.0))
    # test maps with their traffic prob and delay factor drawn once, then reused by every method
    torch.manual_seed(map_seed)
    test_maps = env.reset(generator(batch_size=[n_maps])).select("locs", "traffic_prob", "delay_factor")
    eval_seed = 10_000 * map_seed  # tour on map i uses seed eval_seed + i: same traffic for every method

    results = {}
    curves = []  # (method, map, episode, training tour length)

    # ---- baselines ----
    greedy, traffic_greedy, eps_greedy = GreedyPolicy(False), GreedyPolicy(True), EpsilonGreedyPolicy(0.1)
    baselines = {
        "random": lambda td: torch.multinomial(td["action_mask"].float(), 1),
        "greedy": greedy,
        "greedy_traffic": traffic_greedy,
        "eps_greedy": eps_greedy,
    }
    for name, policy in baselines.items():
        results[name] = [run_tour(env, instance, policy, eval_seed + i) for i, instance in enumerate(test_maps)]

    # ---- Double Q: one agent per test map ----
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    results["double_q"] = []
    for i, instance in enumerate(test_maps[:dq_maps]):
        agent = DoubleQLearning(env, instance, SimpleNamespace(alpha=0.1, gamma=0.9, epsilon=1.0))
        for ep in range(args.dq_episodes):
            agent.options.epsilon = max(0.05, 1 - ep / (0.7 * args.dq_episodes))  # linear decay to 0.05
            agent.train_episode()
            curves.append(("double_q", i, ep, agent.td["tour_cost"].item()))
        policy = agent.create_greedy_policy()
        results["double_q"].append(run_tour(env, instance, lambda td: policy(agent.get_state(td)), eval_seed + i))
        print(f"double_q map {i}: {results['double_q'][-1]:.3f}")

    # ---- DQN and Double DQN: training on random maps, test on the test maps ----
    for name, double in [("dqn", False), ("double_dqn", True)]:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        options = SimpleNamespace(layers=[256, 256], alpha=1e-3, gamma=0.99, epsilon=1.0, batch_size=64,
                                  replay_memory_size=50000, update_target_estimator_every=500, double=double)
        agent = DQN(env, generator, options)
        for ep in range(args.dqn_episodes):
            agent.options.epsilon = max(0.05, 1 - ep / (0.8 * args.dqn_episodes))
            agent.train_episode()
            curves.append((name, -1, ep, agent.td["tour_cost"].item()))
            if (ep + 1) % 1000 == 0:
                print(f"{name} episode {ep + 1}: train tour length {agent.td['tour_cost'].item():.3f}")
        policy = agent.create_greedy_policy()
        results[name] = [run_tour(env, instance, lambda td: policy(*agent.get_state(td)), eval_seed + i)
                         for i, instance in enumerate(test_maps)]

    # ---- REINFORCE (from RL4CO): attention model trained on random maps ----
    # The stock RL4CO model only sees city coordinates, not the traffic flags.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    policy = AttentionModelPolicy(env_name=env.name, num_encoder_layers=3)
    model = REINFORCE(env, policy, baseline="rollout", batch_size=512, train_data_size=reinforce_data,
                      val_data_size=1_000, optimizer_kwargs={"lr": 1e-4})
    logger = CSVLogger("logs", name=f"{out}_reinforce_{args.reward}_seed{args.seed}")
    RL4COTrainer(max_epochs=args.reinforce_epochs, accelerator="auto", devices=1, logger=logger,
                 enable_checkpointing=False).fit(model)  # per-epoch rewards go to logs/.../metrics.csv
    # Greedy tours for all test maps at once, then replay each one with the same traffic as the other methods
    policy = model.policy.cpu().eval()
    with torch.no_grad():
        td = env.reset(test_maps.clone())
        tours = policy(td, env, phase="test", decode_type="greedy", return_actions=True)["actions"]
    results["reinforce"] = []
    for i, (instance, tour) in enumerate(zip(test_maps, tours)):
        tour = torch.roll(tour, -int((tour == 0).nonzero()))  # same cycle, starting at city 0
        results["reinforce"].append(run_tour(env, instance, lambda td: tour[td["i"].item()], eval_seed + i))

    print(f"\nreward={args.reward}, seed={args.seed}, {n_maps} maps")
    print(f"{'method':16s}{'mean tour length':>18s}")
    for name, costs in results.items():
        print(f"{name:16s}{np.mean(costs):18.3f}")

    # append this run's results to the CSV files (header only when the file is new)
    settings = dict(reward=args.reward, seed=args.seed)
    rows = [dict(method=name, map=i, tour_length=c, **settings) for name, costs in results.items() for i, c in enumerate(costs)]
    pd.DataFrame(rows).to_csv(f"{out}.csv", mode="a", index=False, header=not os.path.exists(f"{out}.csv"))
    curves = pd.DataFrame(curves, columns=["method", "map", "episode", "train_tour_length"]).assign(**settings)
    curves.to_csv(f"{out}_curves.csv", mode="a", index=False, header=not os.path.exists(f"{out}_curves.csv"))
    print(f"saved {out}.csv and {out}_curves.csv")


if __name__ == "__main__":
    main()
