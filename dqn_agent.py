import random
import numpy as np
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim


class DQN(nn.Module):
    def __init__(self, state_dim=6, action_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=50_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buffer.append((s, a, r, s2, done))

    def sample(self, batch_size=64):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s2, done = map(np.array, zip(*batch))
        return s, a, r, s2, done

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(self, state_dim=6, action_dim=3, lr=5e-4, gamma=0.99):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.online_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

        self.buffer = ReplayBuffer(50_000)

        # exploration
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay_steps = 80_000
        self.total_steps = 0

        # training stability
        self.learn_step = 0
        self.target_update_freq = 1_000
        self.grad_clip = 1.0

    def _current_epsilon(self):
        frac = min(1.0, self.total_steps / float(self.epsilon_decay_steps))
        return self.epsilon_min + (1.0 - self.epsilon_min) * (1.0 - frac)

    def act(self, state, greedy=False):
        """
        greedy=True: always pick argmax action (used for play/demo)
        greedy=False: epsilon-greedy (used for training)
        """
        if greedy:
            eps = 0.0
        else:
            eps = self._current_epsilon()
            self.epsilon = eps

        if (not greedy) and (random.random() < eps):
            return random.randint(0, self.action_dim - 1)

        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.online_net(state_t)
        return int(torch.argmax(q_values, dim=1).item())

    def remember(self, s, a, r, s2, done):
        self.buffer.push(s, a, r, s2, done)

    def train_step(self, batch_size=64):
        if len(self.buffer) < batch_size:
            return None

        self.total_steps += 1

        s, a, r, s2, done = self.buffer.sample(batch_size)

        s = torch.tensor(s, dtype=torch.float32, device=self.device)
        a = torch.tensor(a, dtype=torch.long, device=self.device)
        r = torch.tensor(r, dtype=torch.float32, device=self.device)
        s2 = torch.tensor(s2, dtype=torch.float32, device=self.device)
        done = torch.tensor(done, dtype=torch.float32, device=self.device)

        q = self.online_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        # Double DQN target
        with torch.no_grad():
            next_actions = self.online_net(s2).argmax(dim=1)
            q_next = self.target_net(s2).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            y = r + self.gamma * (1.0 - done) * q_next

        loss = self.loss_fn(q, y)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip)
        self.optimizer.step()

        self.learn_step += 1
        if self.learn_step % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return float(loss.item())

    def save(self, path="models/dqn_model.pt"):
        torch.save(self.online_net.state_dict(), path)

    def load(self, path="models/dqn_model.pt"):
        self.online_net.load_state_dict(torch.load(path, map_location=self.device))
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
