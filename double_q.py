"""
Tabular Double Q-learning for the (stochastic-traffic) TSP.

  * the environment is RL4CO StochasticTSPEnv
  * two tables Q_A / Q_B with the Double Q-learning update
  * only unvisited cities can be chosen
State = (current city, visited cities). One agent learns one fixed map.
"""

from collections import defaultdict

import numpy as np
import torch
from tensordict import TensorDict


class DoubleQLearning:
    def __init__(self, env, locs, options):
        self.env = env
        self.locs = locs.cpu()  # [N, 2] the one map this agent learns
        self.options = options  # alpha, gamma, epsilon
        self.n = locs.shape[0]
        self.Q_A = defaultdict(lambda: np.zeros(self.n))
        self.Q_B = defaultdict(lambda: np.zeros(self.n))

    # ---- RL4CO environment ----
    def reset(self):
        self.td = self.env.reset(TensorDict({"locs": self.locs.unsqueeze(0)}, batch_size=[1]))
        return self.step(0)[0]  # every tour starts at city 0

    def step(self, action):
        self.td.set("action", torch.tensor([action]))
        self.td = self.env.step(self.td)["next"]
        return self.get_state(self.td), self.td["step_reward"].item(), self.td["done"].item()

    def get_state(self, td, b=0):
        """(current city, visited cities) of instance b of an RL4CO TensorDict."""
        current = int(td["current_node"][b])
        visited = tuple(int(v) for v in ~td["action_mask"][b])
        return (current, visited)

    def train_episode(self):
        state = self.reset()
        for _ in range(self.n):
            action = np.random.choice(self.n, p=self.epsilon_greedy(state))
            next_state, reward, done = self.step(action)

            # Double Q: update one table randomly using the other table's value
            if np.random.rand() < 0.5:
                Q_update, Q_other = self.Q_A, self.Q_B
            else:
                Q_update, Q_other = self.Q_B, self.Q_A
            if done:
                target = reward
            else:
                unvisited = np.flatnonzero(np.logical_not(next_state[1]))
                best_next = unvisited[np.argmax(Q_update[next_state][unvisited])]
                target = reward + self.options.gamma * Q_other[next_state][best_next]
            Q_update[state][action] += self.options.alpha * (target - Q_update[state][action])

            if done:
                break
            state = next_state

    def create_greedy_policy(self):
        def policy_fn(state):
            unvisited = np.flatnonzero(np.logical_not(state[1]))
            q = self.Q_A[state] + self.Q_B[state]
            return unvisited[np.argmax(q[unvisited])]

        return policy_fn

    def epsilon_greedy(self, state):
        """Probability of each action: epsilon spread over the unvisited cities, the rest on the best one."""
        unvisited = np.flatnonzero(np.logical_not(state[1]))
        probs = np.zeros(self.n)
        probs[unvisited] = self.options.epsilon / len(unvisited)
        q = self.Q_A[state] + self.Q_B[state]
        best = unvisited[np.argmax(q[unvisited])]
        probs[best] += 1 - self.options.epsilon
        return probs