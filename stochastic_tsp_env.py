"""
Stochastic-traffic TSP environment.

Built on top of RL4CO's TSPEnv (https://github.com/ai4co/rl4co). Only the reset/step/reward
logic is overridden; generator, specs, solution-validity check and rendering are reused
from RL4CO unchanged.

Dynamics (from the project plan):
  * Every city carries a binary "delay" (traffic) flag, initialised Bernoulli(init_delay_prob).
  * After an action is chosen, every city that has not yet been visited -- including the city
    that was just chosen -- flips its delay flag with probability flip_prob (10% by default;
    may be a per-city value to model "big cities" with more traffic).
  * The realised cost of travelling cur -> next is the Euclidean distance, multiplied by
    delay_factor (1.1) with probability delay_prob (0.5) if `next` is delayed.
  * When the last city is visited, the closing edge back to the first city is added using the
    same rule (the first city's delay flag is frozen once visited).

Rewards (constructor arg `reward_type`):
  * "negative": per step -cost(edge)  -> episode return = -(realised tour length)  (RL4CO default)
  * "inverse":  per step 1/cost(edge) -> episode return = sum of inverse edge lengths
                (inverse-distance reward from "Reinforcement learning for the traveling salesman
                problem: Performance comparison of three algorithms")
Both are emitted per step (for Q-learning) and summed in get_reward() (for RL4CO's REINFORCE).
The realised tour length is always tracked in td["tour_cost"] so all methods share one metric.
"""

import torch
from tensordict.tensordict import TensorDict

from rl4co.envs.routing import TSPEnv, TSPGenerator
from rl4co.utils.ops import gather_by_index, get_distance

INV_EPS = 1e-2  # clamp for 1/d so that coincident cities do not blow up the inverse reward


class StochasticTSPEnv(TSPEnv):
    name = "tsp"  # keep "tsp" so RL4CO's AttentionModelPolicy picks the TSP embeddings

    def __init__(
        self,
        generator: TSPGenerator = None,
        generator_params: dict = {},
        reward_type: str = "negative",
        flip_prob: float = 0.1,
        heterogeneous_flip: bool = False,
        flip_range: tuple = (0.05, 0.3),
        delay_prob: float = 0.5,
        delay_factor: float = 1.1,
        init_delay_prob: float = 0.5,
        **kwargs,
    ):
        super().__init__(generator=generator, generator_params=generator_params, **kwargs)
        assert reward_type in ("negative", "inverse"), reward_type
        self.reward_type = reward_type
        self.flip_prob = flip_prob
        self.heterogeneous_flip = heterogeneous_flip
        self.flip_range = flip_range
        self.delay_prob = delay_prob
        self.delay_factor = delay_factor
        self.init_delay_prob = init_delay_prob
        self.traffic_rng = None  # optional torch.Generator for common-random-number evaluation
        self.last_tour_cost = None

    # ------------------------------------------------------------------ utils
    def set_rng(self, seed: int | None, device="cpu"):
        """Use a dedicated RNG for traffic so evaluation is reproducible and identical across
        policies (the traffic draws do not depend on the actions taken)."""
        if seed is None:
            self.traffic_rng = None
        else:
            self.traffic_rng = torch.Generator(device=device)
            self.traffic_rng.manual_seed(seed)

    def _rand(self, shape, device):
        if self.traffic_rng is not None and self.traffic_rng.device.type == torch.device(device).type:
            return torch.rand(shape, device=device, generator=self.traffic_rng)
        return torch.rand(shape, device=device)

    def _edge_cost(self, td, src, dst, rand_delay):
        """Realised cost src->dst using dst's delay flag. src/dst: [B]."""
        d = get_distance(gather_by_index(td["locs"], src), gather_by_index(td["locs"], dst))
        delayed = gather_by_index(td["traffic"], dst).bool()
        hit = delayed & (rand_delay < self.delay_prob)
        return torch.where(hit, d * self.delay_factor, d)

    def _edge_reward(self, cost):
        if self.reward_type == "negative":
            return -cost
        return 1.0 / cost.clamp_min(INV_EPS)

    @staticmethod
    def expected_dist(td, delay_prob=0.5, delay_factor=1.1):
        """Expected cost from the current node to every node given current delay flags. [B, N]"""
        cur = gather_by_index(td["locs"], td["current_node"])  # [B, 2]
        d = (td["locs"] - cur.unsqueeze(-2)).norm(p=2, dim=-1)
        return d * (1 + delay_prob * (delay_factor - 1) * td["traffic"].float())

    # ------------------------------------------------------------------ RL4CO API
    def _reset(self, td: TensorDict | None = None, batch_size=None) -> TensorDict:
        # Base reset logic taken from RL4CO's TSPEnv._reset
        device = td.device
        init_locs = td["locs"]
        num_loc = init_locs.shape[-2]
        current_node = torch.zeros((batch_size), dtype=torch.int64, device=device)
        available = torch.ones((*batch_size, num_loc), dtype=torch.bool, device=device)
        i = torch.zeros((*batch_size, 1), dtype=torch.int64, device=device)

        # Our additions: traffic flags, per-city flip probabilities, cost/return accumulators
        traffic = self._rand((*batch_size, num_loc), device) < self.init_delay_prob
        if self.heterogeneous_flip:
            lo, hi = self.flip_range
            flip = lo + (hi - lo) * self._rand((*batch_size, num_loc), device)
        else:
            flip = torch.full((*batch_size, num_loc), float(self.flip_prob), device=device)

        return TensorDict(
            {
                "locs": init_locs,
                "first_node": current_node,
                "current_node": current_node,
                "i": i,
                "action_mask": available,
                "reward": torch.zeros((*batch_size, 1), dtype=torch.float32, device=device),
                "traffic": traffic,
                "flip_prob": flip,
                "tour_cost": torch.zeros((*batch_size,), dtype=torch.float32, device=device),
                "ep_return": torch.zeros((*batch_size,), dtype=torch.float32, device=device),
                "step_reward": torch.zeros((*batch_size,), dtype=torch.float32, device=device),
                "done": torch.zeros((*batch_size,), dtype=torch.bool, device=device),
            },
            batch_size=batch_size,
        )

    def _step(self, td: TensorDict) -> TensorDict:
        device = td.device
        action = td["action"]
        is_first = (td["i"] == 0).squeeze(-1)
        prev_node = td["current_node"]
        first_node = torch.where(is_first, action, td["first_node"])
        B = action.shape[0]
        N = td["locs"].shape[-2]

        # 1) traffic flips for all unvisited cities (incl. the chosen one, before arrival)
        flips = (self._rand((B, N), device) < td["flip_prob"]) & td["action_mask"]
        traffic = td["traffic"] ^ flips
        td.set("traffic", traffic)

        # 2) realised cost of the edge prev -> action (no edge on the very first pick)
        rand_delay = self._rand((B, 2), device)
        cost = self._edge_cost(td, prev_node, action, rand_delay[:, 0])
        cost = torch.where(is_first, torch.zeros_like(cost), cost)
        r = torch.where(is_first, torch.zeros_like(cost), self._edge_reward(cost))

        # 3) mark visited (RL4CO logic)
        available = td["action_mask"].scatter(-1, action.unsqueeze(-1), 0)
        done = available.sum(-1) == 0

        # 4) closing edge back to the start once all cities are visited
        close = self._edge_cost(td, action, first_node, rand_delay[:, 1])
        close = torch.where(done, close, torch.zeros_like(close))
        r = r + torch.where(done, self._edge_reward(close), torch.zeros_like(close))
        cost = cost + close

        td.update(
            {
                "first_node": first_node,
                "current_node": action,
                "i": td["i"] + 1,
                "action_mask": available,
                "reward": r.unsqueeze(-1),
                "step_reward": r,
                "tour_cost": td["tour_cost"] + cost,
                "ep_return": td["ep_return"] + r,
                "done": done,
            }
        )
        return td

    def _get_reward(self, td: TensorDict, actions: torch.Tensor) -> torch.Tensor:
        # The episode return was accumulated step by step because traffic is only known online.
        self.last_tour_cost = td["tour_cost"].detach().clone()
        return td["ep_return"]


# ---------------------------------------------------------------------- sanity checks
def _sanity_checks():
    torch.manual_seed(0)
    gen = TSPGenerator(num_loc=20)
    B = 512

    # (a) with traffic disabled, the negative reward must equal RL4CO's TSPEnv reward
    det = StochasticTSPEnv(gen, reward_type="negative", flip_prob=0.0, delay_prob=0.0)
    ref = TSPEnv(gen)
    td = det.reset(batch_size=[B])
    locs = td["locs"].clone()
    acts = []
    while not td["done"].all():
        a = torch.multinomial(td["action_mask"].float(), 1).squeeze(-1)
        acts.append(a)
        td.set("action", a)
        td = det.step(td)["next"]
    actions = torch.stack(acts, -1)
    r_ours = det.get_reward(td, actions)
    r_ref = ref.get_reward(ref.reset(TensorDict({"locs": locs}, batch_size=[B])), actions)
    assert torch.allclose(r_ours, r_ref, atol=1e-5), (r_ours - r_ref).abs().max()
    print(f"[ok] deterministic config matches RL4CO TSPEnv (max abs diff "
          f"{(r_ours - r_ref).abs().max():.2e})")

    # (b) stochastic: flip rate and cost inflation
    env = StochasticTSPEnv(gen, reward_type="negative")
    td = env.reset(batch_size=[B])
    locs = td["locs"].clone()
    flips, n_unvisited = 0, 0
    acts = []
    while not td["done"].all():
        prev_tr, mask = td["traffic"].clone(), td["action_mask"].clone()
        a = torch.multinomial(td["action_mask"].float(), 1).squeeze(-1)
        acts.append(a)
        td.set("action", a)
        td = env.step(td)["next"]
        flips += ((prev_tr ^ td["traffic"]) & mask).sum().item()
        n_unvisited += mask.sum().item()
    actions = torch.stack(acts, -1)
    env.check_solution_validity(td, actions)
    base = -ref.get_reward(ref.reset(TensorDict({"locs": locs}, batch_size=[B])), actions)
    infl = (td["tour_cost"] / base).mean().item() - 1
    print(f"[ok] valid tours; empirical flip rate {flips / n_unvisited:.3f} (target 0.10); "
          f"mean cost inflation {infl * 100:.2f}% (expected ~2.5%: 50% delayed x 50% x 10%)")
    assert abs(flips / n_unvisited - 0.1) < 0.01

    # (c) inverse reward runs and is positive
    inv = StochasticTSPEnv(gen, reward_type="inverse")
    td = inv.reset(batch_size=[8])
    while not td["done"].all():
        td.set("action", torch.multinomial(td["action_mask"].float(), 1).squeeze(-1))
        td = inv.step(td)["next"]
    assert (td["ep_return"] > 0).all()
    print("[ok] inverse reward positive:", td["ep_return"][:4].tolist())


if __name__ == "__main__":
    _sanity_checks()
