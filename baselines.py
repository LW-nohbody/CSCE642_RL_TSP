"""Greedy (nearest-neighbour) baselines for the stochastic-traffic TSP."""

import torch

from stochastic_tsp_env import StochasticTSPEnv


class GreedyPolicy:
    """Choose the closest unvisited city.

    traffic_aware=False: plain Euclidean distance (ignores traffic entirely).
    traffic_aware=True : expected cost using the city's current delay flag, the chance the flag
                         flips before arrival, its traffic probability and its delay factor
                         (see StochasticTSPEnv.expected_dist).
    """

    def __init__(self, traffic_aware: bool = False, delay_prob=0.5):
        self.traffic_aware = traffic_aware
        self.delay_prob = delay_prob

    def __call__(self, td):
        cost = StochasticTSPEnv.expected_dist(td, self.delay_prob, self.traffic_aware)
        cost[~td["action_mask"]] = float("inf")  # visited cities can't be chosen
        return torch.argmin(cost, dim=1)
