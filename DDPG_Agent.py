import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import copy
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple

from environment import OrderExecutionEnv, EnvConfig


class Actor(nn.Module):
    def __init__(self, state_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.ln1 = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 64)
        self.ln2 = nn.LayerNorm(64)
        self.fc3 = nn.Linear(64, 32)
        self.ln3 = nn.LayerNorm(32)
        self.out = nn.Linear(32, 1)
        self._init_weights()

    def _init_weights(self):
        for layer in [self.fc1, self.fc2, self.fc3]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        # Small output weights prevent large initial actions
        nn.init.uniform_(self.out.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.out.bias)

    def forward(self, state):
        x = torch.relu(self.ln1(self.fc1(state)))
        x = torch.relu(self.ln2(self.fc2(x)))
        x = torch.relu(self.ln3(self.fc3(x)))
        return torch.sigmoid(self.out(x))


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 1):
        super().__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, 128)
        self.ln1 = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 64)
        self.ln2 = nn.LayerNorm(64)
        self.fc3 = nn.Linear(64, 32)
        self.ln3 = nn.LayerNorm(32)
        self.out = nn.Linear(32, 1)
        self._init_weights()

    def _init_weights(self):
        for layer in [self.fc1, self.fc2, self.fc3]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.uniform_(self.out.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.out.bias)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        x = torch.relu(self.ln1(self.fc1(x)))
        x = torch.relu(self.ln2(self.fc2(x)))
        x = torch.relu(self.ln3(self.fc3(x)))
        return self.out(x)


class OUNoise:
    def __init__(self, size=1, mu=0.0, theta=0.15, sigma=0.2):
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.size = size
        self.state = np.full(size, mu)

    def reset(self):
        self.state = np.full(self.size, self.mu)

    def sample(self):
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.size)
        self.state += dx
        return self.state.copy()


class ReplayBuffer:
    def __init__(self, capacity=100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states = np.array([t[0] for t in batch])
        actions = np.array([t[1] for t in batch]).reshape(-1, 1)
        rewards = np.array([t[2] for t in batch]).reshape(-1, 1)
        next_states = np.array([t[3] for t in batch])
        dones = np.array([t[4] for t in batch], dtype=np.float32).reshape(-1, 1)
        return (
            torch.FloatTensor(states),
            torch.FloatTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(next_states),
            torch.FloatTensor(dones),
        )

    def __len__(self):
        return len(self.buffer)


@dataclass
class DDPGConfig:
    actor_lr: float = 3e-5
    critic_lr: float = 1e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_capacity: int = 100_000
    min_buffer_size: int = 1_000
    tau: float = 0.005
    ou_sigma: float = 0.3
    ou_theta: float = 0.15
    noise_decay: float = 0.9995
    noise_min: float = 0.02
    n_episodes: int = 5_000
    max_grad_norm: float = 1.0
    reward_scale: float = 50.0         # Divide rewards by this
    actor_update_freq: int = 2         # Update actor every N critic updates


class DDPGAgent:
    def __init__(self, state_dim, n_actions, config=None, device=None):
        self.config = config or DDPGConfig()
        self.state_dim = state_dim
        self.n_actions = n_actions

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.actor = Actor(state_dim).to(self.device)
        self.critic = Critic(state_dim).to(self.device)
        self.target_actor = copy.deepcopy(self.actor).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        self.target_actor.eval()
        self.target_critic.eval()

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.config.actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.config.critic_lr)

        self.replay_buffer = ReplayBuffer(self.config.buffer_capacity)
        self.noise = OUNoise(size=1, theta=self.config.ou_theta, sigma=self.config.ou_sigma)
        self.current_noise_sigma = self.config.ou_sigma

        self.total_steps = 0
        self.episode_count = 0
        self.update_count = 0

    def select_action(self, state, training=True):
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action = self.actor(state_tensor).cpu().numpy()[0, 0]

        if np.isnan(action):
            action = 0.5

        if training:
            noise_val = self.noise.sample()[0]
            action = action + noise_val
        
        return float(np.clip(action, 0.0, 1.0))

    def continuous_to_discrete(self, continuous_action):
        discrete = int(np.round(continuous_action * (self.n_actions - 1)))
        return int(np.clip(discrete, 0, self.n_actions - 1))

    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)

    def update(self):
        if len(self.replay_buffer) < self.config.min_buffer_size:
            return 0.0, 0.0

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.config.batch_size
        )
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Scale rewards to prevent Q-value explosion
        rewards = rewards / self.config.reward_scale

        with torch.no_grad():
            next_actions = self.target_actor(next_states)
            target_q = self.target_critic(next_states, next_actions)
            td_target = rewards + self.config.gamma * target_q * (1 - dones)

        current_q = self.critic(states, actions)
        critic_loss = nn.functional.mse_loss(current_q, td_target)

        if not (torch.isnan(critic_loss) or torch.isinf(critic_loss)):
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm)
            self.critic_optimizer.step()
            c_loss = critic_loss.item()
        else:
            c_loss = 0.0

        a_loss = 0.0
        self.update_count += 1
        if self.update_count % self.config.actor_update_freq == 0:
            predicted_actions = self.actor(states)
            actor_loss = -self.critic(states, predicted_actions).mean()

            if not (torch.isnan(actor_loss) or torch.isinf(actor_loss)):
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
                self.actor_optimizer.step()
                a_loss = actor_loss.item()

            self._soft_update(self.actor, self.target_actor)
            self._soft_update(self.critic, self.target_critic)

        return c_loss, a_loss

    def _soft_update(self, online, target):
        tau = self.config.tau
        for op, tp in zip(online.parameters(), target.parameters()):
            tp.data.copy_(tau * op.data + (1 - tau) * tp.data)

    def decay_noise(self):
        self.current_noise_sigma = max(
            self.current_noise_sigma * self.config.noise_decay,
            self.config.noise_min,
        )
        self.noise.sigma = self.current_noise_sigma

    def get_action(self, step, remaining_shares, obs):
        continuous = self.select_action(obs, training=False)
        return self.continuous_to_discrete(continuous)

    def save(self, filepath):
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_actor": self.target_actor.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "config": self.config,
            "episode_count": self.episode_count,
            "total_steps": self.total_steps,
            "noise_sigma": self.current_noise_sigma,
        }, filepath)
        print(f"DDPG model saved to {filepath}")

    def load(self, filepath):
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.target_actor.load_state_dict(checkpoint["target_actor"])
        self.target_critic.load_state_dict(checkpoint["target_critic"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        self.episode_count = checkpoint["episode_count"]
        self.total_steps = checkpoint["total_steps"]
        self.current_noise_sigma = checkpoint["noise_sigma"]
        print(f"DDPG model loaded from {filepath}")

@dataclass
class DDPGTrainingLog:
    episode_rewards: List[float]
    episode_shortfalls: List[float]
    episode_lengths: List[int]
    critic_losses: List[float]
    actor_losses: List[float]
    noise_sigmas: List[float]


def train_ddpg(env, agent, config=None):
    if config is None:
        config = agent.config

    log = DDPGTrainingLog([], [], [], [], [], [])
    recent_rewards = deque(maxlen=100)
    recent_shortfalls = deque(maxlen=100)
    recent_critic = deque(maxlen=100)
    recent_actor = deque(maxlen=100)

    print(f"\nTraining DDPG for {config.n_episodes} episodes...")
    print(f"  Device: {agent.device}")
    print(f"  State dim: {agent.state_dim}, Continuous action -> {agent.n_actions} discrete")
    print(f"  Actor LR: {config.actor_lr}, Critic LR: {config.critic_lr}")
    print(f"  Tau: {config.tau}, Reward scale: {config.reward_scale}")
    print(f"  Actor update freq: every {config.actor_update_freq} critic updates")
    print(f"  OU noise: {config.ou_sigma} -> {config.noise_min} (decay={config.noise_decay})")
    print()

    for episode in range(config.n_episodes):
        obs, _ = env.reset()
        agent.noise.reset()
        ep_reward = 0.0
        ep_c_loss = 0.0
        ep_a_loss = 0.0
        ep_steps = 0
        n_updates = 0
        done = False

        while not done:
            continuous = agent.select_action(obs, training=True)
            discrete = agent.continuous_to_discrete(continuous)
            next_obs, reward, terminated, truncated, info = env.step(discrete)
            done = terminated or truncated

            agent.store_transition(obs, continuous, reward, next_obs, done)
            c_loss, a_loss = agent.update()
            if c_loss > 0:
                recent_critic.append(c_loss)
                n_updates += 1
            if a_loss != 0:
                recent_actor.append(abs(a_loss))

            agent.total_steps += 1
            obs = next_obs
            ep_reward += reward
            ep_c_loss += c_loss
            ep_a_loss += abs(a_loss)
            ep_steps += 1

        agent.episode_count += 1
        agent.decay_noise()

        shortfall = env.get_total_shortfall_bps()
        log.episode_rewards.append(ep_reward)
        log.episode_shortfalls.append(shortfall)
        log.episode_lengths.append(ep_steps)
        log.critic_losses.append(ep_c_loss / max(n_updates, 1))
        log.actor_losses.append(ep_a_loss / max(n_updates, 1))
        log.noise_sigmas.append(agent.current_noise_sigma)

        recent_rewards.append(ep_reward)
        recent_shortfalls.append(shortfall)

        if (episode + 1) % 250 == 0 or episode == 0:
            avg_r = np.mean(recent_rewards)
            avg_s = np.mean(recent_shortfalls)
            avg_c = np.mean(recent_critic) if recent_critic else 0.0
            avg_a = np.mean(recent_actor) if recent_actor else 0.0
            print(f"  Episode {episode+1:>5d}/{config.n_episodes} | "
                  f"Reward: {avg_r:>7.2f} | Shortfall: {avg_s:>7.2f} bps | "
                  f"C_Loss: {avg_c:>8.4f} | A_Loss: {avg_a:>8.4f} | "
                  f"Noise: {agent.current_noise_sigma:>.4f} | "
                  f"Steps: {agent.total_steps:>7d}")

    print(f"\nTraining complete. Total steps: {agent.total_steps:,}")
    return log


def plot_ddpg_training(log, save_path="ddpg_training_curves.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    def smooth(data, w=50):
        if len(data) < w: return data
        return np.convolve(data, np.ones(w)/w, mode="valid")

    ax = axes[0, 0]
    ax.plot(log.episode_rewards, alpha=0.2, color="tab:blue")
    ax.plot(smooth(log.episode_rewards), color="tab:blue", linewidth=2)
    ax.set_title("DDPG Training Reward"); ax.set_xlabel("Episode"); ax.set_ylabel("Reward (bps)")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(log.episode_shortfalls, alpha=0.2, color="tab:red")
    ax.plot(smooth(log.episode_shortfalls), color="tab:red", linewidth=2)
    ax.set_title("Shortfall"); ax.set_xlabel("Episode"); ax.set_ylabel("bps")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    ax.plot(log.noise_sigmas, color="tab:purple", linewidth=2)
    ax.set_title("Noise Sigma"); ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    valid_c = [l for l in log.critic_losses if 0 < l < 1e6]
    if valid_c:
        ax.plot(valid_c, alpha=0.2, color="tab:green")
        ax.plot(smooth(valid_c), color="tab:green", linewidth=2)
    ax.set_title("Critic Loss"); ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    valid_a = [l for l in log.actor_losses if 0 < l < 1e6]
    if valid_a:
        ax.plot(valid_a, alpha=0.2, color="tab:orange")
        ax.plot(smooth(valid_a), color="tab:orange", linewidth=2)
    ax.set_title("Actor Loss"); ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    ax.plot(log.episode_lengths, alpha=0.2, color="tab:cyan")
    ax.plot(smooth(log.episode_lengths), color="tab:cyan", linewidth=2)
    ax.set_title("Episode Length"); ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("=" * 60)
    print("DDPG TRAINING FOR OPTIMAL ORDER EXECUTION")
    print("=" * 60)

    env = OrderExecutionEnv()
    print(f"\nEnvironment: state={env.obs_dim}, actions={env.n_actions}, shares={env.total_shares:,}")

    ddpg_config = DDPGConfig(
        actor_lr=3e-5,
        critic_lr=1e-4,
        gamma=0.99,
        batch_size=64,
        buffer_capacity=100_000,
        min_buffer_size=1_000,
        tau=0.005,
        ou_sigma=0.3,
        ou_theta=0.15,
        noise_decay=0.9995,
        noise_min=0.02,
        n_episodes=5_000,
        max_grad_norm=1.0,
        reward_scale=50.0,
        actor_update_freq=2,
    )

    agent = DDPGAgent(env.obs_dim, env.n_actions, ddpg_config)
    log = train_ddpg(env, agent)
    agent.save("ddpg_order_execution.pt")
    plot_ddpg_training(log)

    print("\n" + "=" * 60)
    print("EVALUATION: DDPG vs DQN vs BASELINES")
    print("=" * 60)

    from baseline import (
        TWAPStrategy, VWAPStrategy, AlmgrenChrissStrategy,
        evaluate_strategy, print_comparison_table,
    )
    from DQN_Agent import DQNAgent, DQNConfig

    dqn_agent = DQNAgent(env.obs_dim, env.n_actions, DQNConfig())
    try:
        dqn_agent.load("dqn_order_execution.pt")
        dqn_agent.epsilon = 0.0
        have_dqn = True
    except:
        print("  DQN model not found — skipping")
        have_dqn = False

    twap = TWAPStrategy(env.total_shares, env.n_steps, env.n_actions)
    vwap = VWAPStrategy(env.total_shares, env.n_steps, env.n_actions)
    ac = AlmgrenChrissStrategy(
        env.total_shares, env.n_steps, env.n_actions,
        sigma=env.config.price_config.sigma,
        eta=env.config.impact_config.temp_impact_coeff,
        gamma=env.config.impact_config.perm_impact_coeff,
        lambda_risk=1e-2,
    )

    n_eval = 1000
    print(f"\nEvaluating {n_eval} episodes each...")

    strategies = [(twap, "TWAP"), (vwap, "VWAP"), (ac, "Almgren-Chriss")]
    if have_dqn:
        strategies.append((dqn_agent, "DQN"))
    strategies.append((agent, "DDPG"))

    results = []
    for strategy, name in strategies:
        result = evaluate_strategy(env, strategy, name, n_episodes=n_eval, seed_offset=50000)
        results.append(result)
        print(f"  {name}: done")

    print_comparison_table(results)

    print(f"\nRisk-adjusted shortfall (mean + 0.5 * std):")
    for r in results:
        ra = r.mean_shortfall + 0.5 * r.std_shortfall
        print(f"  {r.name:<20s} {ra:>8.2f} bps")

    # ── Comparison plot ──
    colors = ["tab:blue", "tab:orange", "tab:green"]
    if have_dqn:
        colors.append("tab:red")
    colors.append("tab:purple")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    names = [r.name for r in results]

    ax = axes[0]
    bp = ax.boxplot([r.shortfalls_bps for r in results], labels=names, patch_artist=True,
                    medianprops=dict(color="black", linewidth=2))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color); patch.set_alpha(0.6)
    ax.set_ylabel("Shortfall (bps)"); ax.set_title("Distribution"); ax.grid(True, alpha=0.3, axis="y")

    ax = axes[1]
    means = [r.mean_shortfall for r in results]
    stds = [r.std_shortfall for r in results]
    bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors, alpha=0.7, edgecolor="black")
    ax.set_ylabel("Mean Shortfall (bps)"); ax.set_title("Mean +/- Std"); ax.grid(True, alpha=0.3, axis="y")
    for bar, m in zip(bars, means):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f"{m:.1f}", ha="center", fontsize=9, fontweight="bold")

    ax = axes[2]
    ra = [r.mean_shortfall + 0.5*r.std_shortfall for r in results]
    bars = ax.bar(names, ra, color=colors, alpha=0.7, edgecolor="black")
    ax.set_ylabel("Risk-Adjusted (bps)"); ax.set_title("Mean + 0.5*Std"); ax.grid(True, alpha=0.3, axis="y")
    for bar, v in zip(bars, ra):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig("ddpg_vs_all.png", dpi=150)
    print("Saved ddpg_vs_all.png")

    fig2, axes2 = plt.subplots(2, 3, figsize=(16, 8))
    trace_agents = [(agent, "DDPG", "tab:purple")]
    if have_dqn:
        trace_agents.append((dqn_agent, "DQN", "tab:red"))

    for row, (ag, name, color) in enumerate(trace_agents):
        obs, _ = env.reset(seed=99999)
        invs, mids, acts = [env.remaining_shares], [env.current_mid_price], []
        done, step = False, 0
        while not done:
            a = ag.get_action(step, env.remaining_shares, obs)
            obs, _, term, trunc, _ = env.step(a)
            invs.append(env.remaining_shares); mids.append(env.current_mid_price); acts.append(a)
            step += 1; done = term or trunc

        axes2[row,0].plot(invs, lw=2, color=color); axes2[row,0].set_title(f"{name}: Inventory"); axes2[row,0].grid(True, alpha=0.3)
        axes2[row,1].plot(mids, lw=2, color=color); axes2[row,1].axhline(env.arrival_price, color="black", ls="--", lw=0.8)
        axes2[row,1].set_title(f"{name}: Mid-Price"); axes2[row,1].grid(True, alpha=0.3)
        axes2[row,2].bar(range(len(acts)), acts, color=color, alpha=0.7); axes2[row,2].set_title(f"{name}: Actions"); axes2[row,2].grid(True, alpha=0.3)

    for ax in axes2[1]: ax.set_xlabel("Time Step")
    plt.tight_layout()
    plt.savefig("ddpg_vs_dqn_traces.png", dpi=150)
    print("Saved ddpg_vs_dqn_traces.png")
    print("\nDDPG complete.")