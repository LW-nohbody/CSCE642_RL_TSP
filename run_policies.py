"""
Train and compare the policies on StochasticTSPEnv.

Usage:
  .venv/bin/python run_policies.py                       # uniform traffic, negative reward
  .venv/bin/python run_policies.py --reward inverse --per-city
  .venv/bin/python run_policies.py --quick               # a few episodes, just to check it runs
"""

import argparse
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

from rl4co.envs.routing import TSPGenerator
from rl4co.models import AttentionModelPolicy, REINFORCE
from rl4co.utils import RL4COTrainer
from stochastic_tsp_env import StochasticTSPEnv
from baselines import GreedyPolicy
from exploration import EpsilonGreedyPolicy
from double_q import DoubleQLearning
from dqn import DQN


def run_tour(env, locs, choose_city, seed):
    """Run one tour on the map `locs` [N, 2], choosing cities with choose_city(td). Returns the tour length.
    The seed fixes the traffic random numbers, so every method sees the same traffic on a test map."""
    torch.manual_seed(seed)
    td = env.reset(TensorDict({"locs": locs.unsqueeze(0)}, batch_size=[1]))
    td.set("action", torch.tensor([0]))  # start at city 0
    td = env.step(td)["next"]
    while not td["done"].all():
        td.set("action", torch.tensor([int(choose_city(td))]))
        td = env.step(td)["next"]
    return td["tour_cost"].item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reward", choices=["negative", "inverse"], default="negative")
    parser.add_argument("--per-city", action="store_true", help="per-city traffic prob ~ U[0.05, 0.95]")
    parser.add_argument("--num-loc", type=int, default=20)
    parser.add_argument("--test-maps", type=int, default=10)
    parser.add_argument("--dq-episodes", type=int, default=1500, help="Double Q episodes per map")
    parser.add_argument("--dqn-episodes", type=int, default=10000)
    parser.add_argument("--reinforce-epochs", type=int, default=20)
    parser.add_argument("--reinforce-data", type=int, default=50_000, help="REINFORCE training maps per epoch")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.test_maps, args.dq_episodes, args.dqn_episodes = 2, 50, 20
        args.reinforce_epochs, args.reinforce_data = 1, 1_000

    torch.set_num_threads(1)  # many torch threads is what is making small DQN updates much slower
    torch.manual_seed(0)
    np.random.seed(0)
    generator = TSPGenerator(num_loc=args.num_loc)
    traffic = dict(traffic_prob_range=(0.05, 0.95)) if args.per_city else {}
    env = StochasticTSPEnv(generator, reward_type=args.reward, **traffic)
    test_maps = generator(batch_size=[args.test_maps])["locs"]
    results = {}

    # ---- baselines ----
    greedy, traffic_greedy, eps_greedy = GreedyPolicy(False), GreedyPolicy(True), EpsilonGreedyPolicy(0.1)
    baselines = {
        "random": lambda td: torch.multinomial(td["action_mask"].float(), 1),
        "greedy": greedy,
        "greedy_traffic": traffic_greedy,
        "eps_greedy": eps_greedy,
    }
    for name, policy in baselines.items():
        results[name] = [run_tour(env, locs, policy, seed=i) for i, locs in enumerate(test_maps)]

    # ---- Double Q: one agent per test map ----
    results["double_q"] = []
    for i, locs in enumerate(test_maps):
        agent = DoubleQLearning(env, locs, SimpleNamespace(alpha=0.1, gamma=0.9, epsilon=1.0))
        for ep in range(args.dq_episodes):
            agent.options.epsilon = max(0.05, 1 - ep / (0.7 * args.dq_episodes))  # linear decay to 0.05
            agent.train_episode()
        policy = agent.create_greedy_policy()
        results["double_q"].append(run_tour(env, locs, lambda td: policy(agent.get_state(td)), seed=i))
        print(f"double_q map {i}: {results['double_q'][-1]:.3f}")

    # ---- DQN and Double DQN: training on random maps, test on the test maps ----
    for name, double in [("dqn", False), ("double_dqn", True)]:
        options = SimpleNamespace(layers=[256, 256], alpha=1e-3, gamma=0.99, epsilon=1.0, batch_size=64,
                                  replay_memory_size=50000, update_target_estimator_every=500, double=double)
        agent = DQN(env, generator, options)
        for ep in range(args.dqn_episodes):
            agent.options.epsilon = max(0.05, 1 - ep / (0.8 * args.dqn_episodes))
            agent.train_episode()
            if (ep + 1) % 1000 == 0:
                print(f"{name} episode {ep + 1}: train tour length {agent.td['tour_cost'].item():.3f}")
        policy = agent.create_greedy_policy()
        results[name] = [run_tour(env, locs, lambda td: policy(*agent.get_state(td)), seed=i)
                         for i, locs in enumerate(test_maps)]

    # ---- REINFORCE (from RL4CO): attention model trained on random maps ----
    # The stock RL4CO model only sees city coordinates, not the traffic flags.
    policy = AttentionModelPolicy(env_name=env.name, num_encoder_layers=3)
    model = REINFORCE(env, policy, baseline="rollout", batch_size=512, train_data_size=args.reinforce_data,
                      val_data_size=1_000, optimizer_kwargs={"lr": 1e-4})
    RL4COTrainer(max_epochs=args.reinforce_epochs, accelerator="auto", devices=1, logger=False,
                 enable_checkpointing=False).fit(model)
    # Greedy tours for all test maps at once, then replay each one with the same traffic as the other methods
    policy = model.policy.cpu().eval()
    with torch.no_grad():
        td = env.reset(TensorDict({"locs": test_maps}, batch_size=[args.test_maps]))
        tours = policy(td, env, phase="test", decode_type="greedy", return_actions=True)["actions"]
    results["reinforce"] = []
    for i, (locs, tour) in enumerate(zip(test_maps, tours)):
        tour = torch.roll(tour, -int((tour == 0).nonzero()))  # same cycle, starting at city 0
        results["reinforce"].append(run_tour(env, locs, lambda td: tour[td["i"].item()], seed=i))

    print(f"\nreward={args.reward}, per-city traffic={args.per_city}, {args.test_maps} test maps")
    print(f"{'method':16s}{'mean tour length':>18s}")
    for name, costs in results.items():
        print(f"{name:16s}{np.mean(costs):18.3f}")


if __name__ == "__main__":
    main()
