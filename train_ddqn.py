import argparse
from collections import deque
import json
import os
import random
import time

import cv2
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ==========================================
# 1. Environment & Preprocessing
# ==========================================
DISCRETE_ACTIONS = [
    np.array([0.0, 0.0, 0.0], dtype=np.float32),    # 0: Coast
    np.array([-0.25, 0.4, 0.0], dtype=np.float32),  # 1: Gentle Left + Gas
    np.array([0.25, 0.4, 0.0], dtype=np.float32),   # 2: Gentle Right + Gas
    np.array([-0.75, 0.0, 0.0], dtype=np.float32),  # 3: Sharp Left
    np.array([0.75, 0.0, 0.0], dtype=np.float32),   # 4: Sharp Right
    np.array([0.0, 0.7, 0.0], dtype=np.float32),    # 5: Straight Gas
    np.array([0.0, 0.0, 0.6], dtype=np.float32),    # 6: Brake
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preprocess_frame(obs: np.ndarray) -> np.ndarray:
    """Convert 96x96x3 RGB frame to 84x84 uint8 grayscale."""
    gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    return resized.astype(np.uint8)


class CarRacingDiscreteWrapper(gym.Wrapper):
    """Wraps CarRacing-v3 with zoom-in skip, discrete actions, frame_skip=4, and 4-frame stacking."""

    def __init__(self, env: gym.Env, frame_skip: int = 4, stack_size: int = 4, zoom_skip: int = 45):
        super().__init__(env)
        self.frame_skip = frame_skip
        self.stack_size = stack_size
        self.zoom_skip = zoom_skip
        self.action_space = gym.spaces.Discrete(len(DISCRETE_ACTIONS))
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(stack_size, 84, 84), dtype=np.uint8
        )
        self.frames = deque(maxlen=stack_size)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Skip initial overhead camera zoom-in animation
        no_op = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        for _ in range(self.zoom_skip):
            obs, _, terminated, truncated, info = self.env.step(no_op)
            if terminated or truncated:
                break

        frame = preprocess_frame(obs)
        self.frames.clear()
        for _ in range(self.stack_size):
            self.frames.append(frame)
        return np.stack(self.frames, axis=0), info

    def step(self, action_idx: int):
        continuous_action = DISCRETE_ACTIONS[action_idx]
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        for _ in range(self.frame_skip):
            obs, reward, terminated, truncated, info = self.env.step(continuous_action)
            total_reward += float(reward)
            if terminated or truncated:
                break

        frame = preprocess_frame(obs)
        self.frames.append(frame)
        return np.stack(self.frames, axis=0), total_reward, terminated, truncated, info


def make_env(render_mode=None):
    base_env = gym.make(
        "CarRacing-v3",
        continuous=True,
        domain_randomize=False,
        render_mode=render_mode,
    )
    return CarRacingDiscreteWrapper(base_env, frame_skip=4, stack_size=4, zoom_skip=45)


# ==========================================
# 2. Q-Network & Replay Buffer
# ==========================================
class QNetwork(nn.Module):
    """Nature-style CNN for 4x84x84 stacked grayscale frames."""

    def __init__(self, num_actions: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float() / 255.0
        return self.fc(self.conv(x))


class ReplayBuffer:
    def __init__(self, capacity: int = 20000, obs_shape=(4, 84, 84)):
        self.capacity = capacity
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done):
        self.obs[self.ptr] = obs
        self.next_obs[self.ptr] = next_obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device):
        idxs = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idxs]).to(device, non_blocking=True),
            torch.from_numpy(self.actions[idxs]).to(device, non_blocking=True),
            torch.from_numpy(self.rewards[idxs]).to(device, non_blocking=True),
            torch.from_numpy(self.next_obs[idxs]).to(device, non_blocking=True),
            torch.from_numpy(self.dones[idxs]).to(device, non_blocking=True),
        )


# ==========================================
# 3. Evaluation & Training Loop (Double DQN)
# ==========================================
VAL_SEEDS = list(range(20000, 20010))   # 10 fixed validation tracks
TEST_SEEDS = list(range(30000, 30020))  # 20 held-out test tracks


@torch.no_grad()
def evaluate_policy(online_net: QNetwork, seeds: list[int], device: torch.device):
    online_net.eval()
    eval_env = make_env(render_mode=None)
    returns = []
    q_max_values = []

    for seed in seeds:
        obs, _ = eval_env.reset(seed=seed)
        done = False
        ep_return = 0.0
        while not done:
            obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
            q_vals = online_net(obs_t)
            q_max_values.append(float(q_vals.max().item()))
            action = int(q_vals.argmax(dim=1).item())
            obs, reward, terminated, truncated, _ = eval_env.step(action)
            ep_return += reward
            done = terminated or truncated
        returns.append(ep_return)

    eval_env.close()
    online_net.train()
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_max_q": float(np.mean(q_max_values)),
        "returns": returns,
    }


def train(run_seed: int, total_decisions: int = 50000, out_dir: str = "results"):
    algo = "ddqn"
    os.makedirs(out_dir, exist_ok=True)
    set_seed(run_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DDQN] Training on {device} | Run Seed: {run_seed} | Budget: {total_decisions}", flush=True)

    gamma = 0.99
    lr = 1e-4
    batch_size = 64
    train_freq = 4
    warmup_decisions = 1500
    target_update_freq = 2000
    if total_decisions <= 60000:
        eval_interval = 5000
    elif total_decisions <= 120000:
        eval_interval = 10000
    else:
        eval_interval = 25000

    eps_start = 1.0
    eps_end = 0.05
    eps_decay_steps = int(total_decisions * 0.6)

    env = make_env(render_mode=None)
    num_actions = env.action_space.n

    online_net = QNetwork(num_actions).to(device)
    target_net = QNetwork(num_actions).to(device)
    target_net.load_state_dict(online_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(online_net.parameters(), lr=lr)
    loss_fn = nn.SmoothL1Loss()
    buffer = ReplayBuffer(capacity=20000, obs_shape=(4, 84, 84))

    obs, _ = env.reset(seed=run_seed)
    ep_num = 0
    best_val_return = -float("inf")
    eval_history = []
    start_time = time.time()

    for decision in range(1, total_decisions + 1):
        frac = min(1.0, decision / eps_decay_steps)
        eps = eps_start + frac * (eps_end - eps_start)

        if random.random() < eps:
            action = random.randrange(num_actions)
        else:
            with torch.no_grad():
                obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                action = int(online_net(obs_t).argmax(dim=1).item())

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        scaled_reward = float(np.clip(reward, -10.0, 5.0))
        buffer.add(obs, action, scaled_reward, next_obs, terminated)
        obs = next_obs

        if done:
            ep_num += 1
            obs, _ = env.reset(seed=run_seed + ep_num)

        # Double DQN update: online_net selects action, target_net evaluates it
        if decision > warmup_decisions and decision % train_freq == 0:
            b_obs, b_act, b_rew, b_next_obs, b_done = buffer.sample(batch_size, device)
            q_values = online_net(b_obs).gather(1, b_act.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                best_next_actions = online_net(b_next_obs).argmax(dim=1, keepdim=True)
                next_q = target_net(b_next_obs).gather(1, best_next_actions).squeeze(1)
                targets = b_rew + gamma * (1.0 - b_done) * next_q

            loss = loss_fn(q_values, targets)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(online_net.parameters(), 10.0)
            optimizer.step()

        if decision % target_update_freq == 0:
            target_net.load_state_dict(online_net.state_dict())

        if decision % 2500 == 0:
            elapsed = time.time() - start_time
            rate = decision / elapsed
            eta_min = (total_decisions - decision) / rate / 60.0
            print(
                f"[DDQN] {decision}/{total_decisions} "
                f"({100 * decision / total_decisions:.1f}%) | "
                f"Eps: {eps:.3f} | {rate:.1f} dec/s | ETA: {eta_min:.1f} min",
                flush=True,
            )

        if decision % eval_interval == 0:
            val_metrics = evaluate_policy(online_net, VAL_SEEDS, device)
            elapsed_min = (time.time() - start_time) / 60.0
            entry = {
                "decisions": decision,
                "val_mean_return": val_metrics["mean_return"],
                "val_std_return": val_metrics["std_return"],
                "val_mean_max_q": val_metrics["mean_max_q"],
                "elapsed_min": round(elapsed_min, 2),
            }
            eval_history.append(entry)
            print(
                f"[DDQN] Step {decision}/{total_decisions} | "
                f"Val Return: {val_metrics['mean_return']:.1f} +/- {val_metrics['std_return']:.1f} | "
                f"Mean Max-Q: {val_metrics['mean_max_q']:.2f} | Time: {elapsed_min:.1f}m",
                flush=True,
            )

            with open(os.path.join(out_dir, f"{algo}_seed{run_seed}_eval.json"), "w") as f:
                json.dump(eval_history, f, indent=2)

            if val_metrics["mean_return"] > best_val_return:
                best_val_return = val_metrics["mean_return"]
                torch.save(
                    online_net.state_dict(),
                    os.path.join(out_dir, f"{algo}_seed{run_seed}_best.pt"),
                )

    env.close()

    best_ckpt = os.path.join(out_dir, f"{algo}_seed{run_seed}_best.pt")
    online_net.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    test_metrics = evaluate_policy(online_net, TEST_SEEDS, device)
    total_min = (time.time() - start_time) / 60.0
    test_metrics["total_train_min"] = round(total_min, 2)
    with open(os.path.join(out_dir, f"{algo}_seed{run_seed}_test.json"), "w") as f:
        json.dump(test_metrics, f, indent=2)

    print(
        f"\n[DDQN FINAL TEST (20 tracks)] "
        f"Mean Return: {test_metrics['mean_return']:.2f} +/- {test_metrics['std_return']:.2f} | "
        f"Mean Max-Q: {test_metrics['mean_max_q']:.2f} | Total Time: {total_min:.1f}m\n",
        flush=True,
    )


# ==========================================
# 4. Video Recording
# ==========================================
@torch.no_grad()
def record_video(ckpt_path: str, track_seed: int, run_seed: int, out_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_env = gym.make("CarRacing-v3", continuous=True, domain_randomize=False, render_mode="rgb_array")
    env = CarRacingDiscreteWrapper(raw_env, frame_skip=4, stack_size=4, zoom_skip=45)

    net = QNetwork(env.action_space.n).to(device)
    net.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    net.eval()

    obs, _ = env.reset(seed=track_seed)
    frames = []
    done = False
    total_reward = 0.0

    while not done:
        rgb_frame = raw_env.render().copy()
        label = f"DDQN | Run Seed: {run_seed} | Track Seed: {track_seed} | Return: {total_reward:.1f}"
        cv2.putText(
            rgb_frame,
            label,
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        frames.append(rgb_frame)

        obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
        action = int(net(obs_t).argmax(dim=1).item())
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        done = terminated or truncated

    env.close()

    h, w, _ = frames[0].shape
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"Saved {out_path} | Track Seed: {track_seed} | Final Return: {total_reward:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "video"], required=True)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--decisions", type=int, default=50000)
    parser.add_argument("--ckpt", type=str, default="results/ddqn_seed1337_best.pt")
    parser.add_argument("--track_seed", type=int, default=30000)
    args = parser.parse_args()

    if args.mode == "train":
        train(args.seed, args.decisions)
    elif args.mode == "video":
        record_video(
            args.ckpt,
            args.track_seed,
            args.seed,
            f"ddqn_seed{args.seed}_track{args.track_seed}.mp4",
        )