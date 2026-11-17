"""
Shared rollout / evaluation / training dispatch for all methods.

Every policy is a callable `policy(td) -> action [B]` (greedy baselines, epsilon-greedy,
tabular Double Q, DQN/DDQN), except the RL4CO attention policy which decodes whole tours
itself (RL4COPolicyWrapper).
"""

import time

import torch
from tensordict import TensorDict

from rl4co.envs.routing import TSPGenerator


def make_test_set(num_loc=20, num_instances=1000, seed=1234, device="cuda"):
    torch.manual_seed(seed)
    return TSPGenerator(num_loc=num_loc)(batch_size=[num_instances]).to(device)


@torch.no_grad()
def rollout(env, policy, td, start_node=0):
    """Run one episode for every instance in td (already reset). Returns final td, actions."""
    B = td.batch_size[0]
    actions = []
    if start_node is not None:
        a = torch.full((B,), start_node, dtype=torch.long, device=td.device)
        td.set("action", a)
        td = env.step(td)["next"]
        actions.append(a)
    while not td["done"].all():
        a = policy(td)
        td.set("action", a)
        td = env.step(td)["next"]
        actions.append(a)
    return td, torch.stack(actions, -1)


@torch.no_grad()
def evaluate(env, policy, test_td, eval_seed=999, is_rl4co=False, start_node=0):
    """Evaluate on a fixed test set with common random numbers for traffic.
    Returns dict of tensors: tour_cost [B], return [B]."""
    device = test_td.device
    env.set_rng(eval_seed, device)
    td = env.reset(TensorDict({"locs": test_td["locs"].clone()}, batch_size=test_td.batch_size, device=device))
    t0 = time.time()
    if is_rl4co:
        actions, cost, ret = policy.rollout(env, td)
    else:
        td, actions = rollout(env, policy, td, start_node)
        env.check_solution_validity(td, actions)
        cost, ret = td["tour_cost"], td["ep_return"]
    env.set_rng(None)
    return {"tour_cost": cost.float().cpu(), "return": ret.float().cpu(), "eval_time": time.time() - t0}


def train_method(method, env, generator, test_td, cfg, device="cuda"):
    """Train `method` and return (policy, curve, is_rl4co, train_time)."""
    from baselines import GreedyPolicy
    from double_q import train_double_q
    from dqn import train_dqn
    from exploration import EpsilonGreedyHeuristicPolicy

    t0 = time.time()
    curve, is_rl4co = [], False
    if method == "greedy":
        policy = GreedyPolicy(traffic_aware=False)
    elif method == "greedy_traffic":
        policy = GreedyPolicy(traffic_aware=True)
    elif method == "eps_greedy":
        policy = EpsilonGreedyHeuristicPolicy(eps=cfg["eps_greedy_eps"])
    elif method == "random":
        from exploration import random_valid
        policy = lambda td: random_valid(td["action_mask"])
    elif method == "double_q":
        # tabular: learned per test instance (as in the tabular TSP literature)
        policy, curve = train_double_q(env, test_td, episodes=cfg["dq_episodes"],
                                       alpha=cfg["dq_alpha"], gamma=cfg["dq_gamma"])
    elif method in ("dqn", "double_dqn"):
        policy, curve = train_dqn(env, generator, double=(method == "double_dqn"),
                                  batch_episodes=cfg["dqn_batch_episodes"],
                                  parallel_envs=cfg["dqn_parallel_envs"],
                                  warmup=cfg["dqn_warmup"],
                                  reward_scale=cfg["reward_scale"][env.reward_type],
                                  device=device)
    elif method == "reinforce":
        from reinforce_rl4co import RL4COPolicyWrapper, train_reinforce
        pol, curve = train_reinforce(env, epochs=cfg["rf_epochs"], train_data_size=cfg["rf_train_size"],
                                     val_data_size=cfg["rf_val_size"], batch_size=cfg["rf_batch_size"],
                                     name=f"reinforce_{env.reward_type}", device=device)
        policy, is_rl4co = RL4COPolicyWrapper(pol), True
    else:
        raise ValueError(method)
    return policy, curve, is_rl4co, time.time() - t0
