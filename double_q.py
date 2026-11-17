"""
Tabular Double Q-learning (van Hasselt, 2010) for the stochastic-traffic TSP.

Following the tabular formulation of "RL for the TSP: performance comparison of three
algorithms", one Q-table pair is learned *per map instance*. The state is aliased to
(current city, traffic flag of the candidate city), i.e.
    Q[current, next, delayed(next)]
so the table has N x N x 2 entries. The visited set is handled by action masking.
All instances of a test set are learned in parallel (independent tables, vectorised).
"""

import torch

from exploration import epsilon_greedy, linear_epsilon, masked_argmax


class TabularDoubleQ:
    def __init__(self, num_instances, num_loc, alpha=0.1, gamma=0.9, device="cpu"):
        self.I, self.N = num_instances, num_loc
        self.alpha, self.gamma = alpha, gamma
        # Q[0] = Q_A, Q[1] = Q_B ; shape [2, I, N, N, 2]
        self.Q = torch.zeros(2, num_instances, num_loc, num_loc, 2, device=device)
        self.idx = torch.arange(num_instances, device=device)

    def _row(self, Q, cur, traffic):
        """Q(s, .) for every instance: [I, N] using current node and per-candidate delay flag."""
        rows = Q[self.idx, cur]  # [I, N, 2]
        return rows.gather(-1, traffic.long().unsqueeze(-1)).squeeze(-1)

    def values(self, td):
        return self._row(self.Q[0], td["current_node"], td["traffic"]) + self._row(
            self.Q[1], td["current_node"], td["traffic"]
        )

    def act(self, td, eps=0.0):
        return epsilon_greedy(self.values(td), td["action_mask"], eps)

    def __call__(self, td):  # greedy policy for evaluation
        return self.act(td, 0.0)

    def update(self, cur, action, tr_a, reward, next_td):
        """Double-Q update for the transition (cur, action[delay=tr_a]) -> next_td."""
        u = (torch.rand(self.I, device=cur.device) < 0.5).long()  # which table to update
        o = 1 - u
        QU, QO = self.Q[u, self.idx], self.Q[o, self.idx]  # [I, N, N, 2] (copies)
        done = next_td["done"]
        nxt_cur, nxt_tr, nxt_mask = next_td["current_node"], next_td["traffic"], next_td["action_mask"]

        rows_u = QU[self.idx, nxt_cur].gather(-1, nxt_tr.long().unsqueeze(-1)).squeeze(-1)
        rows_o = QO[self.idx, nxt_cur].gather(-1, nxt_tr.long().unsqueeze(-1)).squeeze(-1)
        safe_mask = nxt_mask | done.unsqueeze(-1)  # avoid all-False rows at terminal
        a_star = masked_argmax(rows_u, safe_mask)
        boot = rows_o.gather(-1, a_star.unsqueeze(-1)).squeeze(-1)
        target = reward + self.gamma * torch.where(done, torch.zeros_like(boot), boot)

        old = self.Q[u, self.idx, cur, action, tr_a.long()]
        self.Q[u, self.idx, cur, action, tr_a.long()] = old + self.alpha * (target - old)


def train_double_q(env, test_td, episodes=2000, alpha=0.1, gamma=0.9, eps_start=1.0,
                   eps_end=0.05, log_every=20, start_node=0):
    """Learn one Double-Q table pair per instance in `test_td` (locs only)."""
    from tensordict import TensorDict

    I, N = test_td["locs"].shape[0], test_td["locs"].shape[1]
    device = test_td["locs"].device
    agent = TabularDoubleQ(I, N, alpha, gamma, device)
    curve = []
    for ep in range(episodes):
        eps = linear_epsilon(ep, episodes, eps_start, eps_end)
        td = env.reset(TensorDict({"locs": test_td["locs"]}, batch_size=[I], device=device))
        td.set("action", torch.full((I,), start_node, dtype=torch.long, device=device))
        td = env.step(td)["next"]
        while not td["done"].all():
            cur = td["current_node"].clone()
            a = agent.act(td, eps)
            tr_a = td["traffic"].gather(-1, a.unsqueeze(-1)).squeeze(-1)
            td.set("action", a)
            td = env.step(td)["next"]
            agent.update(cur, a, tr_a, td["step_reward"], td)
        if ep % log_every == 0 or ep == episodes - 1:
            curve.append({"step": ep, "eps": eps,
                          "tour_cost": td["tour_cost"].mean().item(),
                          "return": td["ep_return"].mean().item()})
    return agent, curve
