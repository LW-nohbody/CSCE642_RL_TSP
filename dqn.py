"""
DQN and Double DQN for the stochastic-traffic TSP.

The Q-network scores every city from per-city features plus a pooled graph context, so a single
network generalises across random TSP instances (unlike the per-instance tabular Double Q).
Loss: Huber (smooth-L1) Bellman error. double=True uses the Double-DQN target
    y = r + gamma * Q_target(s', argmax_a' Q_online(s', a'))
double=False uses the vanilla DQN target y = r + gamma * max_a' Q_target(s', a').
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from exploration import epsilon_greedy, linear_epsilon, masked_argmax
from rl4co.utils.ops import gather_by_index

NUM_FEATS = 10


def node_features(td) -> torch.Tensor:
    """[B, N, F]: x, y, visited, is_current, is_first, delayed, dist_to_current,
    dist_to_first, flip_prob, progress."""
    locs = td["locs"]
    B, N, _ = locs.shape
    ar = torch.arange(N, device=locs.device).unsqueeze(0)
    cur, first = td["current_node"], td["first_node"]
    cur_loc = gather_by_index(locs, cur).unsqueeze(1)
    first_loc = gather_by_index(locs, first).unsqueeze(1)
    progress = (td["i"].float() / N).expand(B, N)
    return torch.stack(
        [
            locs[..., 0], locs[..., 1],
            (~td["action_mask"]).float(),
            (ar == cur.unsqueeze(-1)).float(),
            (ar == first.unsqueeze(-1)).float(),
            td["traffic"].float(),
            (locs - cur_loc).norm(dim=-1),
            (locs - first_loc).norm(dim=-1),
            td["flip_prob"].float(),
            progress,
        ],
        dim=-1,
    )


class QNetwork(nn.Module):
    def __init__(self, in_dim=NUM_FEATS, hidden=128):
        super().__init__()
        self.node = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.ctx = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        h = self.node(feats)  # [B, N, H]
        is_cur = feats[..., 3:4]
        h_cur = (h * is_cur).sum(1)
        g = self.ctx(torch.cat([h.mean(1), h_cur], -1))  # [B, H]
        g = g.unsqueeze(1).expand_as(h)
        return self.head(torch.cat([h, g, h * g], -1)).squeeze(-1)  # [B, N]


class ReplayBuffer:
    def __init__(self, capacity, num_loc, device):
        self.cap, self.ptr, self.size = capacity, 0, 0
        z = lambda *s, dt=torch.float32: torch.zeros(capacity, *s, dtype=dt, device=device)
        self.s, self.s2 = z(num_loc, NUM_FEATS), z(num_loc, NUM_FEATS)
        self.m2 = z(num_loc, dt=torch.bool)
        self.a, self.r = z(dt=torch.long), z()
        self.d = z(dt=torch.bool)

    def add(self, s, a, r, s2, m2, d):
        n = s.shape[0]
        idx = (torch.arange(n, device=s.device) + self.ptr) % self.cap
        self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.m2[idx], self.d[idx] = s, a, r, s2, m2, d
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)

    def sample(self, n):
        idx = torch.randint(0, self.size, (n,), device=self.s.device)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.m2[idx], self.d[idx]


class DQNAgent:
    def __init__(self, double=True, gamma=0.99, lr=1e-4, hidden=128, target_update=500,
                 reward_scale=1.0, device="cpu"):
        self.q = QNetwork(hidden=hidden).to(device)
        self.q_target = copy.deepcopy(self.q)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.double, self.gamma = double, gamma
        self.target_update, self.reward_scale = target_update, reward_scale
        self.updates = 0

    @torch.no_grad()
    def act(self, td, eps=0.0):
        return epsilon_greedy(self.q(node_features(td)), td["action_mask"], eps)

    def __call__(self, td):
        return self.act(td, 0.0)

    def learn(self, buf: ReplayBuffer, batch_size=512):
        s, a, r, s2, m2, d = buf.sample(batch_size)
        q_sa = self.q(s).gather(-1, a.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            safe = m2 | d.unsqueeze(-1)
            q_t = self.q_target(s2)
            if self.double:
                a_star = masked_argmax(self.q(s2), safe)
                boot = q_t.gather(-1, a_star.unsqueeze(-1)).squeeze(-1)
            else:
                boot = q_t.masked_fill(~safe, float("-inf")).max(-1).values
            y = r * self.reward_scale + self.gamma * torch.where(d, torch.zeros_like(boot), boot)
        loss = F.smooth_l1_loss(q_sa, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 1.0)
        self.opt.step()
        self.updates += 1
        if self.updates % self.target_update == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        return loss.item()


def train_dqn(env, generator, double=True, batch_episodes=1500, parallel_envs=256,
              buffer_size=100_000, batch_size=512, warmup=5_000, gamma=0.99, lr=1e-4,
              reward_scale=1.0, eps_start=1.0, eps_end=0.05, log_every=10, start_node=0,
              device="cuda"):
    """Train a (Double-)DQN on freshly sampled instances; `parallel_envs` episodes run in lockstep."""
    N = generator.num_loc
    agent = DQNAgent(double, gamma, lr, reward_scale=reward_scale, device=device)
    buf = ReplayBuffer(buffer_size, N, device)
    curve = []
    for it in range(batch_episodes):
        eps = linear_epsilon(it, batch_episodes, eps_start, eps_end)
        td = env.reset(generator(batch_size=[parallel_envs]).to(device))
        td.set("action", torch.full((parallel_envs,), start_node, dtype=torch.long, device=device))
        td = env.step(td)["next"]
        losses = []
        while not td["done"].all():
            s = node_features(td)
            a = agent.act(td, eps)
            td.set("action", a)
            td = env.step(td)["next"]
            buf.add(s, a, td["step_reward"], node_features(td), td["action_mask"].clone(), td["done"].clone())
            if buf.size >= warmup:
                losses.append(agent.learn(buf, batch_size))
        if it % log_every == 0 or it == batch_episodes - 1:
            curve.append({"step": it, "episodes": (it + 1) * parallel_envs, "eps": eps,
                          "tour_cost": td["tour_cost"].mean().item(),
                          "return": td["ep_return"].mean().item(),
                          "loss": sum(losses) / len(losses) if losses else float("nan")})
    return agent, curve
