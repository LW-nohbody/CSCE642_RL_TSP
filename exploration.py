"""Epsilon-greedy action selection over masked action values (shared by Double Q and DQN)."""

import torch


def masked_argmax(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """argmax over valid actions. values/mask: [B, N] -> [B]"""
    return values.masked_fill(~mask, float("-inf")).argmax(-1)


def random_valid(mask: torch.Tensor) -> torch.Tensor:
    """Uniformly random valid action. mask: [B, N] -> [B]"""
    return torch.multinomial(mask.float(), 1).squeeze(-1)


def epsilon_greedy(values: torch.Tensor, mask: torch.Tensor, eps: float) -> torch.Tensor:
    """With prob eps pick a random unvisited city, otherwise the masked argmax of `values`."""
    greedy = masked_argmax(values, mask)
    if eps <= 0:
        return greedy
    rand = random_valid(mask)
    explore = torch.rand(values.shape[0], device=values.device) < eps
    return torch.where(explore, rand, greedy)


def linear_epsilon(step: int, total: int, eps_start=1.0, eps_end=0.05, frac=0.8) -> float:
    """Linear decay from eps_start to eps_end over the first `frac` of training."""
    t = min(1.0, step / max(1, frac * total))
    return eps_start + t * (eps_end - eps_start)


def exp_epsilon(step: int, eps_start=1.0, eps_end=0.05, decay=0.999) -> float:
    return max(eps_end, eps_start * decay**step)


class EpsilonGreedyHeuristicPolicy:
    """Baseline: epsilon-greedy over the (traffic-aware) nearest-neighbour heuristic.
    Values are the negative expected distances; with prob eps a random city is chosen."""

    def __init__(self, eps: float = 0.1, delay_prob=0.5, delay_factor=1.1):
        self.eps = eps
        self.delay_prob, self.delay_factor = delay_prob, delay_factor

    def __call__(self, td):
        from stochastic_tsp_env import StochasticTSPEnv

        values = -StochasticTSPEnv.expected_dist(td, self.delay_prob, self.delay_factor)
        return epsilon_greedy(values, td["action_mask"], self.eps)
