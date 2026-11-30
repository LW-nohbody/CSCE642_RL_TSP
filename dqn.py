"""
DQN / Double DQN for the (stochastic-traffic) TSP.

  * only unvisited cities can be chosen, so the replay memory also stores which cities are
    unvisited in the next state
  * options.double = True uses Double DQN
State = [x, y of every city, visited, current city (one-hot), delayed, traffic prob, delay factor - 1].
"""

import random
from collections import deque
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW


class QFunction(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_sizes):
        super().__init__()
        sizes = [obs_dim] + hidden_sizes + [act_dim]
        self.layers = nn.ModuleList()
        for i in range(len(sizes) - 1):
            self.layers.append(nn.Linear(sizes[i], sizes[i + 1]))

    def forward(self, obs):
        x = torch.cat([obs], dim=-1)
        for i in range(len(self.layers) - 1):
            x = F.relu(self.layers[i](x))
        return self.layers[-1](x).squeeze(dim=-1)


class DQN:
    def __init__(self, env, generator, options):
        self.env = env
        self.generator = generator
        self.options = options  # layers, alpha, gamma, epsilon, batch_size, replay_memory_size,
        # update_target_estimator_every, double
        self.n = generator.num_loc
        # Create Q-network
        self.model = QFunction(8 * self.n, self.n, self.options.layers)
        # Create target Q-network
        self.target_model = deepcopy(self.model)
        # Set up the optimizer
        self.optimizer = AdamW(self.model.parameters(), lr=self.options.alpha, amsgrad=True)
        # Define the loss function
        self.loss_fn = nn.MSELoss()

        # Freeze target network parameters
        for p in self.target_model.parameters():
            p.requires_grad = False

        # Replay buffer
        self.replay_memory = deque(maxlen=options.replay_memory_size)

        # Number of training steps so far
        self.n_steps = 0

    # ---- RL4CO environment ----
    def reset(self):
        self.td = self.env.reset(self.generator(batch_size=[1]))
        return self.step(0)[:2]  # every tour starts at city 0

    def step(self, action):
        self.td.set("action", torch.tensor([action]))
        self.td = self.env.step(self.td)["next"]
        next_state, unvisited = self.get_state(self.td)
        return next_state, unvisited, self.td["step_reward"].item(), self.td["done"].item()

    def get_state(self, td, b=0):
        """State vector and unvisited-city mask of instance b of an RL4CO TensorDict."""
        state = torch.cat(
            [
                td["locs"][b].flatten(),
                (~td["action_mask"][b]).float(),
                F.one_hot(td["current_node"][b], self.n).float(),
                td["traffic"][b].float(),
                td["traffic_prob"][b].float(),
                td["delay_factor"][b].float() - 1,,
                self.env.expected_dist(td)[b]
            ]
        )
        return state.cpu().numpy(), td["action_mask"][b].cpu().numpy().copy()

    def update_target_model(self):
        # Copy weights from model to target_model
        self.target_model.load_state_dict(self.model.state_dict())

    def epsilon_greedy(self, state, unvisited):
        """Probability of each action: epsilon spread over the unvisited cities, the rest on the best one."""
        cities = np.flatnonzero(unvisited)
        arr = np.zeros(self.n)
        arr[cities] = self.options.epsilon / len(cities)
        q = self.model(torch.as_tensor(state)).detach().numpy()
        best = cities[np.argmax(q[cities])]
        arr[best] += 1 - self.options.epsilon
        return arr

    def compute_target_values(self, next_states, next_unvisited, rewards, dones):
        """
        Computes the target q values (only unvisited cities count in the max).
        """
        q = self.target_model(next_states)
        q[~next_unvisited] = float("-inf")
        if self.options.double:
            # Double DQN: the online model picks the action, the target model scores it
            q_online = self.model(next_states)
            q_online[~next_unvisited] = float("-inf")
            best = torch.argmax(q_online, dim=1)
            qmax = q.gather(1, best.unsqueeze(1)).squeeze(1)
        else:
            qmax = torch.max(q, dim=1)[0]
        qmax[dones == 1] = 0  # no cities left after the last step
        return rewards + self.options.gamma * qmax * (1 - dones)

    def replay(self):
        """
        TD learning for q values on past transitions.
        """
        if len(self.replay_memory) > self.options.batch_size:
            minibatch = random.sample(self.replay_memory, self.options.batch_size)
            minibatch = [
                np.array([transition[i] for transition in minibatch]) for i in range(6)
            ]
            states, actions, rewards, next_states, next_unvisited, dones = minibatch
            # Convert numpy arrays to torch tensors
            states = torch.as_tensor(states, dtype=torch.float32)
            actions = torch.as_tensor(actions, dtype=torch.float32)
            rewards = torch.as_tensor(rewards, dtype=torch.float32)
            next_states = torch.as_tensor(next_states, dtype=torch.float32)
            next_unvisited = torch.as_tensor(next_unvisited, dtype=torch.bool)
            dones = torch.as_tensor(dones, dtype=torch.float32)

            # Current Q-values
            current_q = self.model(states)
            # Q-values for actions in the replay memory
            current_q = torch.gather(current_q, dim=1, index=actions.unsqueeze(1).long()).squeeze(-1)

            with torch.no_grad():
                target_q = self.compute_target_values(next_states, next_unvisited, rewards, dones)

            # Calculate loss
            loss_q = self.loss_fn(current_q, target_q)

            # Optimize the Q-network
            self.optimizer.zero_grad()
            loss_q.backward()
            torch.nn.utils.clip_grad_value_(self.model.parameters(), 100)
            self.optimizer.step()

    def memorize(self, state, action, reward, next_state, next_unvisited, done):
        self.replay_memory.append((state, action, reward, next_state, next_unvisited, done))

    def train_episode(self):
        state, unvisited = self.reset()
        for _ in range(self.n):
            action = np.random.choice(self.n, p=self.epsilon_greedy(state, unvisited))
            next_state, next_unvisited, reward, done = self.step(action)
            self.memorize(state, action, reward, next_state, next_unvisited, done)
            self.replay()
            self.n_steps += 1
            if self.n_steps % self.options.update_target_estimator_every == 0:
                self.update_target_model()
            if done:
                break
            state, unvisited = next_state, next_unvisited

    def create_greedy_policy(self):
        def policy_fn(state, unvisited):
            q_values = self.model(torch.as_tensor(state, dtype=torch.float32)).detach().numpy()
            cities = np.flatnonzero(unvisited)
            return cities[np.argmax(q_values[cities])]

        return policy_fn

    def __str__(self):
        return "Double DQN" if self.options.double else "DQN"
