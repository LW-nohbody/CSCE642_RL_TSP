"""Greedy (nearest-neighbour) baselines for the stochastic-traffic TSP."""

from exploration import masked_argmax
from stochastic_tsp_env import StochasticTSPEnv


class GreedyPolicy:
    """Choose the closest unvisited city.

    traffic_aware=False: plain Euclidean distance (ignores delay flags).
    traffic_aware=True : expected distance d * (1 + delay_prob * (delay_factor - 1) * delayed).
    """

    def __init__(self, traffic_aware: bool = False, delay_prob=0.5, delay_factor=1.1):
        self.traffic_aware = traffic_aware
        self.delay_prob = delay_prob if traffic_aware else 0.0
        self.delay_factor = delay_factor

    def __call__(self, td):
        d = StochasticTSPEnv.expected_dist(td, self.delay_prob, self.delay_factor)
        return masked_argmax(-d, td["action_mask"])
