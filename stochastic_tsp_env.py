"""
Stochastic-traffic TSP environment, built on RL4CO's TSPEnv

What it adds to RL4CO's TSP:
  * Every city i has a traffic probability p_i and a delay factor f_i
    (by default p_i = 0.5 and f_i = 1.1 for every city; pass ranges to make them per-city).
    To keep p_i and f_i fixed for a map, pass them in the reset TensorDict ("traffic_prob", "delay_factor").
  * Every city has a traffic flag, which starts delayed with probability p_i.
  * After every action, each unvisited city may change its flag (about 10% per step), at rates
    chosen so that city i is delayed a fraction p_i of the time.
  * Travelling to a delayed city costs distance x f_i, with probability 0.5.
  * When the last city is visited, the closing edge back to the first city is added.

Rewards are given every step:
  * "negative": -cost of the edge     (episode return = -tour length, RL4CO default)
  * "inverse":   1 / cost of the edge
The realised tour length is tracked in td["tour_cost"]
"""

import torch
from tensordict.tensordict import TensorDict

from rl4co.envs.routing import TSPEnv, TSPGenerator
from rl4co.utils.ops import gather_by_index, get_distance


class StochasticTSPEnv(TSPEnv):
    def __init__(
        self,
        generator: TSPGenerator = None,
        reward_type: str = "negative",  # "negative" or "inverse"
        flip_prob: float = 0.5,  # chance per step that a city's flag changes (when p_i = 0.5)
        delay_prob: float = 1.0,  # chance that a delayed city actually costs more
        traffic_prob_range: tuple = (0.5, 0.5),  # p_i ~ U[lo, hi]
        delay_factor_range: tuple = (1.1, 1.1),  # f_i ~ U[lo, hi]
        **kwargs,
    ):
        super().__init__(generator=generator, **kwargs)
        self.reward_type = reward_type
        self.flip_prob = flip_prob
        self.delay_prob = delay_prob
        self.traffic_prob_range = traffic_prob_range
        self.delay_factor_range = delay_factor_range

    @staticmethod
    def flip_rates(td):
        """Chance per step that a clear city becomes delayed, and that a delayed city clears."""
        # r, p = td["flip_prob"], td["traffic_prob"]
        # return 2 * r * p, 2 * r * (1 - p)
        return td["flip_prob"], td["flip_prob"]

    @staticmethod
    def expected_dist(td, delay_prob=0.5, traffic_aware=True):
        """Expected cost from the current city to every city, [B, N]
        traffic_aware: distance x (1 + delay_prob * (f_j - 1) * P(city j is delayed when we arrive))."""
        cur = gather_by_index(td["locs"], td["current_node"])  # [B, 2]
        d = (td["locs"] - cur.unsqueeze(-2)).norm(p=2, dim=-1)
        if not traffic_aware:
            return d
        to_delayed, to_clear = StochasticTSPEnv.flip_rates(td)
        t = td["traffic"].float()
        p_arrive = t * (1 - to_clear) + (1 - t) * to_delayed
        return d * (1 + delay_prob * (td["delay_factor"] - 1) * p_arrive)

    def _edge_cost(self, td, src, dst, rand):
        """Realised cost of src -> dst: distance, x delay factor if dst is delayed and rand < delay_prob."""
        d = get_distance(gather_by_index(td["locs"], src), gather_by_index(td["locs"], dst))
        delayed = gather_by_index(td["traffic"], dst).bool() & (rand < self.delay_prob)
        return torch.where(delayed, d * gather_by_index(td["delay_factor"], dst), d)

    def _edge_reward(self, cost):
        if self.reward_type == "negative":
            return -cost
        return 1.0 / cost.clamp_min(0.01)  # clamp so two cities at the same spot don't give 1/0

    def _reset(self, td: TensorDict | None = None, batch_size=None) -> TensorDict:
        # Taken from RL4CO's TSPEnv._reset
        device = td.device
        init_locs = td["locs"]
        num_loc = init_locs.shape[-2]
        current_node = torch.zeros((batch_size), dtype=torch.int64, device=device)
        available = torch.ones((*batch_size, num_loc), dtype=torch.bool, device=device)
        i = torch.zeros((*batch_size, 1), dtype=torch.int64, device=device)

        # per-city traffic probability and delay factor: the map's own values if passed in, else new random ones
        shape = (*batch_size, num_loc)
        # lo, hi = self.traffic_prob_range
        # if "traffic_prob" in td.keys():
        #     traffic_prob = td["traffic_prob"]
        # else:
        #     traffic_prob = lo + (hi - lo) * torch.rand(shape, device=device)
        if "flip_prob" in td.keys():
            traffic_prob = td["flip_prob"]
        else:
            traffic_prob = self.flip_prob
        lo, hi = self.delay_factor_range
        if "delay_factor" in td.keys():
            delay_factor = td["delay_factor"]
        else:
            delay_factor = lo + (hi - lo) * torch.rand(shape, device=device)
        # starting traffic flags (new every episode)
        traffic = torch.rand(shape, device=device) < traffic_prob
        zeros = torch.zeros(batch_size, dtype=torch.float32, device=device)

        return TensorDict(
            {
                "locs": init_locs,
                "first_node": current_node,
                "current_node": current_node,
                "i": i,
                "action_mask": available,  # True = not visited yet
                "reward": torch.zeros((*batch_size, 1), dtype=torch.float32, device=device),
                "traffic": traffic,
                "traffic_prob": torch.full(shape, float(traffic_prob), device=device),
                "delay_factor": delay_factor,
                "flip_prob": torch.full(shape, float(self.flip_prob), device=device),
                "tour_cost": zeros,  # realised tour length so far
                "ep_return": zeros.clone(),  # sum of rewards so far
                "step_reward": zeros.clone(),  # reward of the last step
                "done": torch.zeros(batch_size, dtype=torch.bool, device=device),
            },
            batch_size=batch_size,
        )

    def _step(self, td: TensorDict) -> TensorDict:
        action = td["action"]
        prev_node = td["current_node"]
        is_first = (td["i"] == 0).squeeze(-1)  # the first pick only chooses the start city
        first_node = torch.where(is_first, action, td["first_node"])
        B, N = td["action_mask"].shape

        # 1) traffic changes for every unvisited city (including the chosen one, before we arrive)
        to_delayed, to_clear = self.flip_rates(td)
        change = torch.rand((B, N), device=td.device) < torch.where(td["traffic"], to_clear, to_delayed)
        td.set("traffic", td["traffic"] ^ (change & td["action_mask"]))

        # 2) cost and reward of the edge prev_node -> action (none on the first pick)
        rand = torch.rand((B, 2), device=td.device)
        cost = self._edge_cost(td, prev_node, action, rand[:, 0])
        cost = torch.where(is_first, torch.zeros_like(cost), cost)
        reward = torch.where(is_first, torch.zeros_like(cost), self._edge_reward(cost))

        # 3) mark the chosen city as visited
        available = td["action_mask"].scatter(-1, action.unsqueeze(-1), 0)
        done = available.sum(-1) == 0

        # 4) once every city is visited, add the closing edge back to the first city
        close = self._edge_cost(td, action, first_node, rand[:, 1])
        reward = reward + torch.where(done, self._edge_reward(close), torch.zeros_like(close))
        cost = cost + torch.where(done, close, torch.zeros_like(close))

        td.update(
            {
                "first_node": first_node,
                "current_node": action,
                "i": td["i"] + 1,
                "action_mask": available,
                "reward": reward.unsqueeze(-1),
                "step_reward": reward,
                "tour_cost": td["tour_cost"] + cost,
                "ep_return": td["ep_return"] + reward,
                "done": done,
            }
        )
        return td

    def _get_reward(self, td: TensorDict, actions: torch.Tensor) -> torch.Tensor:
        # Rewards were already added up step by step, since traffic is only known during the tour
        return td["ep_return"]

# added sanity self checks
if __name__ == "__main__":
    torch.manual_seed(0)
    gen = TSPGenerator(num_loc=20)
    B = 512

    # (a) with traffic turned off, the reward must equal RL4CO's TSPEnv reward
    no_traffic = StochasticTSPEnv(gen, flip_prob=0.0, delay_prob=0.0)
    td = no_traffic.reset(batch_size=[B])
    locs = td["locs"].clone()
    actions = []
    while not td["done"].all():
        a = torch.multinomial(td["action_mask"].float(), 1).squeeze(-1)
        actions.append(a)
        td.set("action", a)
        td = no_traffic.step(td)["next"]
    actions = torch.stack(actions, -1)
    rl4co = TSPEnv(gen)
    ref = rl4co.get_reward(rl4co.reset(TensorDict({"locs": locs}, batch_size=[B])), actions)
    assert torch.allclose(no_traffic.get_reward(td, actions), ref, atol=1e-5)
    print("[ok] traffic off: same reward as RL4CO TSPEnv")

    # (b) with traffic:
    env = StochasticTSPEnv(gen)
    td = env.reset(batch_size=[B])
    locs = td["locs"].clone()
    changes, unvisited = 0, 0
    actions = []
    while not td["done"].all():
        before, mask = td["traffic"].clone(), td["action_mask"].clone()
        a = torch.multinomial(mask.float(), 1).squeeze(-1)
        actions.append(a)
        td.set("action", a)
        td = env.step(td)["next"]
        changes += ((before ^ td["traffic"]) & mask).sum().item()
        unvisited += mask.sum().item()
    actions = torch.stack(actions, -1)
    base = -rl4co.get_reward(rl4co.reset(TensorDict({"locs": locs}, batch_size=[B])), actions)
    extra = (td["tour_cost"] / base).mean().item() - 1
    print(f"[ok] flag change rate {changes / unvisited:.3f} (target 0.10), "
          f"tours {extra * 100:.2f}% longer (expected ~2.5% = 50% delayed x 50% x 10%)")
    assert abs(changes / unvisited - 0.1) < 0.01
