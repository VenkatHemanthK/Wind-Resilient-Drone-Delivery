"""
Project: Autonomous Drone Delivery in Windy Conditions (Reinforcement Learning

Overview:
- 2D drone delivery environment with stochastic wind.
- Agent aims to reach the goal zone with gentle landing and minimal fuel use.
- Trained using Double DQN with experience replay and target network updates.
- Includes training loop, evaluation, plotting, and optional video recording.

Dependencies:
- Python 3.9+
- gymnasium
- numpy
- torch
- matplotlib

"""

import argparse
import os
import random
from collections import deque, namedtuple
from dataclasses import dataclass
from typing import Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt

# ----------------------------
# Drone Delivery Environment
# ----------------------------
class DroneEnv(gym.Env):
    """
    2D world where a drone delivers a package under stochastic wind.
    State: [x, y, vx, vy, fuel, goal_x, goal_y, speed]
    Action: 0=no thrust, 1=up, 2=down, 3=left, 4=right
    """
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, render_mode: Optional[str] = None, seed: Optional[int] = None):
        super().__init__()
        self.render_mode = render_mode
        self.np_random, _ = gym.utils.seeding.np_random(seed)

        # Simulation parameters
        self.dt = 0.05
        self.world_size = np.array([1.0, 1.0])
        self.gravity = np.array([0.0, -0.6])
        self.thrust_acc = 1.2
        self.max_speed = 2.5
        self.ground_y = 0.02
        self.goal_radius = 0.06
        self.landing_speed_threshold = 0.2
        self.max_steps = 600

        # Wind parameters (Ornstein-Uhlenbeck process)
        self.ou_theta = 0.5
        self.ou_mu = np.array([0.0, 0.0])
        self.ou_sigma = 0.05  # reduced for easier learning initially
        self.wind = np.zeros(2, dtype=np.float32)

        # Fuel
        self.fuel_cost = 0.01

        # Observation and action space
        low = np.array([0, 0, -self.max_speed, -self.max_speed, 0, 0, 0, 0], dtype=np.float32)
        high = np.array([1, 1, self.max_speed, self.max_speed, 1, 1, 1, self.max_speed], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = spaces.Discrete(5)

        # Reward tuning
        self.alpha = 0.5  # distance penalty
        self.beta = 0.3   # fuel penalty
        self.step_penalty = 0.005
        self.R_success = 350.0
        self.R_crash = -150.0

        # Internal state
        self.state = None
        self.goal = None
        self.steps = 0

    # Ornstein-Uhlenbeck wind update
    def _ou_step(self, x: np.ndarray) -> np.ndarray:
        noise = self.np_random.standard_normal(2) * self.ou_sigma * np.sqrt(self.dt)
        return x + self.ou_theta * (self.ou_mu - x) * self.dt + noise

    # Construct observation
    def _get_obs(self) -> np.ndarray:
        x, y, vx, vy, fuel = self._xyvf
        gx, gy = self.goal
        speed = float(np.linalg.norm([vx, vy]))
        return np.array([x, y, vx, vy, fuel, gx, gy, speed], dtype=np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)
        self.steps = 0

        # Random initial position near top center
        x = 0.5 + float(self.np_random.uniform(-0.2, 0.2))  # wider range
        y = 0.85 + float(self.np_random.uniform(-0.1, 0.05))
        vx, vy = float(self.np_random.uniform(-0.1, 0.1)), float(self.np_random.uniform(-0.1, 0.0))
        fuel = 1.0
        self._xyvf = np.array([x, y, vx, vy, fuel], dtype=np.float32)

        # Goal near bottom center
        gx = 0.5 + float(self.np_random.uniform(-0.1, 0.1))
        gy = self.ground_y
        self.goal = np.array([gx, gy], dtype=np.float32)

        self.wind = np.zeros(2, dtype=np.float32)
        obs = self._get_obs()
        info = {}
        return obs, info

    # Step the environment
    def step(self, action: int):
        assert self.action_space.contains(action)
        self.steps += 1

        x, y, vx, vy, fuel = self._xyvf
        pos = np.array([x, y], dtype=np.float32)
        vel = np.array([vx, vy], dtype=np.float32)

        # Update wind
        self.wind = self._ou_step(self.wind).astype(np.float32)

        # Map actions to thrust
        thrust = np.zeros(2, dtype=np.float32)
        if action == 1 and fuel > 0: thrust += np.array([0.0, 1.0]) * self.thrust_acc
        if action == 2 and fuel > 0: thrust += np.array([0.0, -1.0]) * self.thrust_acc
        if action == 3 and fuel > 0: thrust += np.array([-1.0, 0.0]) * self.thrust_acc
        if action == 4 and fuel > 0: thrust += np.array([1.0, 0.0]) * self.thrust_acc

        fuel_used = 0.0
        if action != 0 and fuel > 0:
            fuel_used = min(self.fuel_cost, fuel)
            fuel -= fuel_used

        # Physics update
        acc = self.gravity + thrust + self.wind
        vel += acc * self.dt
        speed = float(np.linalg.norm(vel))
        if speed > self.max_speed:
            vel = vel / speed * self.max_speed
        pos += vel * self.dt

        # Clamp horizontal bounds
        pos[0] = float(np.clip(pos[0], 0.0, self.world_size[0]))

        # Termination
        terminated, truncated, gentle = False, False, False
        crash = False

        if pos[0] <= 0.0 or pos[0] >= self.world_size[0]:
            terminated = True
            crash = True
        if pos[1] <= self.ground_y:
            if np.linalg.norm(vel) <= self.landing_speed_threshold and np.linalg.norm(pos - self.goal) <= self.goal_radius:
                terminated = True
                gentle = True
            else:
                terminated = True
                crash = True
        if self.steps >= self.max_steps:
            truncated = True

        # Reward shaping
        dist = float(np.linalg.norm(pos - self.goal))
        reward = - self.alpha * dist - self.step_penalty - self.beta * fuel_used
        if gentle: reward += self.R_success
        if crash: reward += self.R_crash

        self._xyvf = np.array([pos[0], pos[1], vel[0], vel[1], fuel], dtype=np.float32)
        obs = self._get_obs()
        info = {"distance": dist, "wind": self.wind.copy(), "fuel_used": fuel_used}
        return obs, reward, terminated, truncated, info

    # Simple RGB rendering
    def render(self):
        w, h = 256, 256
        frame = np.ones((h, w, 3), dtype=np.uint8) * 255
        # Ground
        gy = int(self.ground_y * h)
        frame[0:gy, :, :] = 200
        # Goal circle
        gx, gyw = self.goal
        cx, cy = int(gx * w), int(gyw * h)
        r = int(self.goal_radius * w)
        yy, xx = np.ogrid[:h, :w]
        mask = (xx - cx)**2 + (yy - cy)**2 <= r**2
        frame[mask] = np.array([180, 255, 180], dtype=np.uint8)
        # Drone square
        x, y, *_ = self._xyvf
        dx, dy = int(x*w), int(y*h)
        s = 4
        frame[max(0, dy-s):min(h, dy+s), max(0, dx-s):min(w, dx+s)] = np.array([50, 50, 255], dtype=np.uint8)
        return frame

# ----------------------------
# Replay Buffer
# ----------------------------
Transition = namedtuple("Transition", ["state", "action", "reward", "next_state", "done"])

class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
    def push(self, *args):
        self.buffer.append(Transition(*args))
    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))
    def __len__(self):
        return len(self.buffer)

# ----------------------------
# Double DQN Network
# ----------------------------
class QNet(nn.Module):
    def __init__(self, state_size: int, action_size: int, hidden=(128,128)):
        super().__init__()
        self.fc1 = nn.Linear(state_size, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.fc3 = nn.Linear(hidden[1], action_size)
        nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity='relu')
        nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity='relu')
        nn.init.uniform_(self.fc3.weight, -1e-3, 1e-3)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

@dataclass
class DQNConfig:
    gamma: float = 0.99
    lr: float = 5e-4
    batch_size: int = 128
    buffer_size: int = 100_000
    train_freq: int = 4
    tau: float = 1e-3
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 400_000  # longer decay
    grad_clip: float = 1.0
    device: str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

# ----------------------------
# DQN Agent
# ----------------------------
class DQNAgent:
    def __init__(self, state_size: int, action_size: int, cfg: DQNConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.q = QNet(state_size, action_size).to(self.device)
        self.target = QNet(state_size, action_size).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.optim = optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size)
        self.action_size = action_size
        self.total_steps = 0
        self.eps = cfg.eps_start

    # Choose action
    def act(self, state: np.ndarray) -> int:
        self.eps = max(self.cfg.eps_end, self.cfg.eps_start - (self.cfg.eps_start - self.cfg.eps_end) * (self.total_steps / self.cfg.eps_decay_steps))
        if random.random() < self.eps:
            return random.randrange(self.action_size)
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            qvals = self.q(s)
            return int(torch.argmax(qvals, dim=1).item())
        
    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        if greedy:
            with torch.no_grad():
                s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                qvals = self.q(s)
                return int(torch.argmax(qvals, dim=1).item())
        # Normal epsilon-greedy
        self.eps = max(self.cfg.eps_end, self.cfg.eps_start - (self.cfg.eps_start - self.cfg.eps_end) * (self.total_steps / self.cfg.eps_decay_steps))
        if random.random() < self.eps:
            return random.randrange(self.action_size)
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            qvals = self.q(s)
            return int(torch.argmax(qvals, dim=1).item())

    def push(self, *args): self.buffer.push(*args)

    def soft_update(self):
        with torch.no_grad():
            for p, tp in zip(self.q.parameters(), self.target.parameters()):
                tp.data.mul_(1.0 - self.cfg.tau).add_(self.cfg.tau * p.data)

    # Training step
    def learn(self):
        if len(self.buffer) < self.cfg.batch_size or self.total_steps % self.cfg.train_freq != 0:
            return None
        batch = self.buffer.sample(self.cfg.batch_size)
        s = torch.tensor(np.array(batch.state), dtype=torch.float32, device=self.device)
        a = torch.tensor(batch.action, dtype=torch.int64, device=self.device).unsqueeze(1)
        r = torch.tensor(batch.reward, dtype=torch.float32, device=self.device).unsqueeze(1)
        ns = torch.tensor(np.array(batch.next_state), dtype=torch.float32, device=self.device)
        d = torch.tensor(batch.done, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_sa = self.q(s).gather(1, a)
        with torch.no_grad():
            a_star = torch.argmax(self.q(ns), dim=1, keepdim=True)
            q_next = self.target(ns).gather(1, a_star)
            target = r + (1.0 - d) * self.cfg.gamma * q_next

        loss = F.smooth_l1_loss(q_sa, target)
        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg.grad_clip)
        self.optim.step()
        self.soft_update()
        return float(loss.item())

# ----------------------------
# Training loop
# ----------------------------
def train(run_steps: int = 1_000_000, eval_every: int = 20_000, checkpoint: str = "checkpoints/dqn_drone.pt"):
    os.makedirs("checkpoints", exist_ok=True)

    env = DroneEnv(render_mode="rgb_array")
    env = gym.wrappers.TimeLimit(env, max_episode_steps=env.max_steps)

    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    cfg = DQNConfig()
    agent = DQNAgent(state_size, action_size, cfg)
    agent.eps = 0.0 

    rewards, losses = [], []
    s, _ = env.reset()
    ep_ret = 0.0

    for step in range(1, run_steps + 1):
        a = agent.act(s)
        ns, r, terminated, truncated, _ = env.step(a)
        done = terminated or truncated
        agent.push(s, a, r, ns, float(done))
        agent.total_steps += 1
        loss = agent.learn()
        if loss is not None: losses.append(loss)

        ep_ret += r
        s = ns

        if done:
            rewards.append(ep_ret)
            s, _ = env.reset()
            ep_ret = 0.0

        if step % eval_every == 0:
            avg = np.mean(rewards[-100:]) if rewards else 0.0
            print(f"Step {step:7d} | Episodes: {len(rewards):4d} | Recent-100 Avg Reward: {avg:7.2f} | Eps: {agent.eps:.3f}")
            torch.save({'q': agent.q.state_dict(), 'target': agent.target.state_dict(),
                        'optim': agent.optim.state_dict(), 'steps': agent.total_steps}, checkpoint)

    env.close()

    # Plot
    if rewards:
        plt.figure(figsize=(12,4))
        plt.plot(rewards); plt.xlabel("Episode"); plt.ylabel("Return"); plt.title("Episode Returns")
        plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig("training_returns.png")
        print("Saved plot: training_returns.png")
    if losses:
        plt.figure(figsize=(12,4))
        plt.plot(losses); plt.xlabel("Training Step"); plt.ylabel("Loss"); plt.title("Training Loss")
        plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig("training_loss.png")
        print("Saved plot: training_loss.png")

    print(f"Training finished. Checkpoint saved to {checkpoint}")

# ----------------------------
# Evaluation
# ----------------------------
def evaluate(episodes: int = 50, checkpoint: str = "checkpoints/dqn_drone.pt", record: bool = False):
    env = DroneEnv(render_mode="rgb_array")
    env = gym.wrappers.TimeLimit(env, max_episode_steps=env.max_steps)
    
    # Optional: record evaluation video
    if record:
        env = gym.wrappers.RecordVideo(env, video_folder="videos", name_prefix="drone_eval")
        os.makedirs("videos", exist_ok=True)

    # Reduce wind stochasticity for evaluation
    env.ou_sigma = 0.05

    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    cfg = DQNConfig()
    agent = DQNAgent(state_size, action_size, cfg)

    # Load checkpoint
    if os.path.exists(checkpoint):
        data = torch.load(checkpoint, map_location=agent.device)
        agent.q.load_state_dict(data['q'])
        agent.target.load_state_dict(data['target'])
        print(f"Loaded checkpoint from {checkpoint}")
    else:
        print(f"Warning: checkpoint not found at {checkpoint}")

    # Fully greedy policy
    agent.eps = 0.0

    returns = []
    for ep in range(episodes):
        s, _ = env.reset(seed=ep)
        done = False
        ep_ret = 0.0
        while not done:
            # Choose greedy action
            a = agent.act(s, greedy=True)
            s, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            ep_ret += r
        returns.append(ep_ret)
        print(f"Episode {ep+1}/{episodes} Return: {ep_ret:.2f}")

    env.close()
    print(f"Average Return over {episodes} episodes: {np.mean(returns):.2f}")



# ----------------------------
# Command line interface
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Drone Delivery RL")
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--steps', type=int, default=1_000_000)
    parser.add_argument('--eval-every', type=int, default=20_000)
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--checkpoint', type=str, default='checkpoints/dqn_drone.pt')
    args = parser.parse_args()

    if args.train: train(run_steps=args.steps, eval_every=args.eval_every, checkpoint=args.checkpoint)
    if args.eval: evaluate(episodes=args.episodes, checkpoint=args.checkpoint, record=args.record)
    if not args.train and not args.eval: print("Use --train or --eval")

if __name__ == "__main__":
    main()
