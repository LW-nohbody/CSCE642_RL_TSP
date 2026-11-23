"""Epsilon-greedy baseline over the traffic-aware nearest-neighbour heuristic."""

import torch

from stochastic_tsp_env import StochasticTSPEnv


class EpsilonGreedyPolicy:
    """With probability epsilon pick a random unvisited city, otherwise the unvisited city with
    the smallest expected travel cost. Works on a batch of instances at once."""

    def __init__(self, epsilon=0.1, delay_prob=0.5):
        self.epsilon = epsilon
        self.delay_prob = delay_prob

    def __call__(self, td):
        unvisited = td["action_mask"]  # [B, N] True = not visited yet

        cost = StochasticTSPEnv.expected_dist(td, self.delay_prob, traffic_aware=True)
        cost[~unvisited] = float("inf")
        greedy_city = torch.argmin(cost, dim=1)

        random_city = torch.multinomial(unvisited.float(), 1).squeeze(1)
        explore = torch.rand(len(greedy_city), device=cost.device) < self.epsilon
        return torch.where(explore, random_city, greedy_city)
