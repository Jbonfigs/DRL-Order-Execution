import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple
from environment import OrderExecutionEnv, EnvConfig

class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, action_dim),
        )
        
    def forward(self, x:torch.Tensor) -> torch.tensor:
        return self.network(x)
    
class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        batch = random.sample(self.buffer, batch_size)
        states = np.array([t[0] for t in batch])
        actions = np.array([t[1] for t in batch])
        rewards = np.array([t[2] for t in batch])
        next_states = np.array([t[3] for t in batch])
        dones = np.array([t[4] for t in batch], dtype=np.float32)
        
        return (
            torch.FloatTensor(states),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(next_states),
            torch.FloatTensor(dones),
        )
        
    def __len__(self) -> int:
        return len(self.buffer)
    
@dataclass
class DQNConfig:
    lr: float = 1e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_capacity: int = 100_000
    min_buffer_size: int = 1_000
    target_update_freq: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay_episodes: int = 3_000
    n_episodes: int = 5_000
    max_grad_norm: float = 10.0
    
class DQNAgent:
    def __init__(self, state_dim: int, action_dim: int, config: DQNConfig = None, 
                 device: str = None):
        self.config = config or DQNConfig()
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        self.q_network = QNetwork(state_dim, action_dim).to(self.device)
        
        self.target_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.config.lr)
        self.replay_buffer = ReplayBuffer(self.config.buffer_capacity)
        
        self.total_steps = 0
        self.episode_count = 0
        self.epsilon = self.config.epsilon_start
        
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax(dim=1).item()
        
    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def update(self) -> float:
        if len(self.replay_buffer) < self.config.min_buffer_size:
            return 0.0
        
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.config.batch_size
        )
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        with torch.no_grad():
            next_q_values = self.target_network(next_states)
            max_next_q = next_q_values.max(dim=1)[0]
            td_targets = rewards + self.config.gamma * max_next_q * (1-dones)
            
        current_q = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        loss = nn.functional.mse_loss(current_q, td_targets)
        
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), self.config.max_grad_norm)
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())
        
    def decay_epsilon(self):
        decay_progress = min(self.episode_count / self.config.epsilon_decay_episodes, 1.0)
        self.epsilon = self.config.epsilon_start + decay_progress * (self.config.epsilon_end - self.config.epsilon_start)
        
    def get_action(self, step: int, remaining_shares: int, obs: np.ndarray) -> int:
        return self.select_action(obs, training=False)
    
    def save(self, filepath: str):
        torch.save({
            "q_network": self.q_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": self.config,
            "episode_count": self.episode_count,
            "total_steps": self.total_steps,
            "epsilon": self.epsilon,
        }, filepath)
        print(f"Model saved to {filepath}")
        
    def load(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.q_network.load_state_dict(checkpoint["q_network"])
        self.target_network.load_state_dict(checkpoint["target_network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.episode_count = checkpoint["episode_count"]
        self.total_steps = checkpoint["total_steps"]
        self.epsilon = checkpoint["epsilon"]
        print(f"Model loaded from {filepath}")
        

@dataclass
class TrainingLog:
    episode_rewards: List[float]
    episode_shortfalls: List[float]
    episode_lengths: List[int]
    losses: List[float]
    epsilons: List[float]
    
def train_dqn(env: OrderExecutionEnv, agent: DQNAgent,
              config: DQNConfig = None) -> TrainingLog:
    if config is None:
        config = agent.config
        
    log = TrainingLog(
        episode_rewards=[],
        episode_shortfalls=[],
        episode_lengths=[],
        losses=[],
        epsilons=[],
    )            
    
    recent_rewards = deque(maxlen=100)
    recent_shortfalls = deque(maxlen=100)
    recent_losses = deque(maxlen=100)
    
    print(f"\nTraining DQN for {config.n_episodes} episodes...")
    print(f"  Device: {agent.device}")
    print(f"  State dim: {agent.state_dim}, Action dim: {agent.action_dim}")
    print(f"  Epsilon: {config.epsilon_start} → {config.epsilon_end} over {config.epsilon_decay_episodes} episodes")
    print(f"  Buffer: {config.buffer_capacity:,} capacity, train after {config.min_buffer_size:,}")
    print(f"  Target network update: every {config.target_update_freq:,} steps")
    print()    
    
    for episode in range(config.n_episodes):
        obs, _ = env.reset()
        episode_reward = 0.0
        episode_loss = 0.0
        episode_steps = 0
        done = False
        
        while not done:
            action = agent.select_action(obs, training=True)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            agent.store_transition(obs, action, reward, next_obs, done)
            
            loss = agent.update()
            if loss > 0:
                recent_losses.append(loss)
                
            agent.total_steps += 1
            if agent.total_steps % config.target_update_freq == 0:
                agent.update_target_network()
                
            obs = next_obs
            episode_reward += reward
            episode_loss += loss
            episode_steps += 1
            
        agent.episode_count += 1
        agent.decay_epsilon()
        
        shortfall = env.get_total_shortfall_bps()
        
        log.episode_rewards.append(episode_reward)
        log.episode_shortfalls.append(shortfall)
        log.episode_lengths.append(episode_steps)
        log.losses.append(episode_loss / max(episode_steps, 1))
        log.epsilons.append(agent.epsilon)
        
        recent_rewards.append(episode_reward)
        recent_shortfalls.append(shortfall)
        
        if (episode + 1) % 250 == 0 or episode == 0:
            avg_reward = np.mean(recent_rewards)
            avg_shortfall = np.mean(recent_shortfalls)
            avg_loss = np.mean(recent_losses) if recent_losses else 0.0
            print(f"  Episode {episode+1:>5d}/{config.n_episodes} | "
                  f"Reward: {avg_reward:>7.2f} | "
                  f"Shortfall: {avg_shortfall:>7.2f} bps | "
                  f"Loss: {avg_loss:>8.4f} | "
                  f"Epsilon: {agent.epsilon:>.3f} | "
                  f"Buffer: {len(agent.replay_buffer):>6d} | "
                  f"Steps: {agent.total_steps:>7d}")
    
    print(f"\nTraining complete. Total steps: {agent.total_steps:,}")
    return log        

def plot_training(log: TrainingLog, save_path: str = "training_curves.png"):
    """Generate training curve plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Smoothing helper
    def smooth(data, window=50):
        if len(data) < window:
            return data
        return np.convolve(data, np.ones(window)/window, mode="valid")
    
    # Plot 1: Episode reward
    ax = axes[0, 0]
    ax.plot(log.episode_rewards, alpha=0.2, color="tab:blue")
    ax.plot(smooth(log.episode_rewards), color="tab:blue", linewidth=2, label="Smoothed (50)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Reward (bps)")
    ax.set_title("Training Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Implementation shortfall
    ax = axes[0, 1]
    ax.plot(log.episode_shortfalls, alpha=0.2, color="tab:red")
    ax.plot(smooth(log.episode_shortfalls), color="tab:red", linewidth=2, label="Smoothed (50)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Shortfall (bps)")
    ax.set_title("Implementation Shortfall")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Loss
    ax = axes[1, 0]
    losses = [l for l in log.losses if l > 0]
    if losses:
        ax.plot(losses, alpha=0.2, color="tab:green")
        ax.plot(smooth(losses), color="tab:green", linewidth=2, label="Smoothed (50)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Average TD Loss")
    ax.set_title("Training Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Epsilon
    ax = axes[1, 1]
    ax.plot(log.epsilons, color="tab:purple", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.set_title("Exploration Rate")
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    
    print("=" * 60)
    print("DQN TRAINING FOR OPTIMAL ORDER EXECUTION")
    print("=" * 60)
    
    # Create environment with project defaults
    env = OrderExecutionEnv()
    
    print(f"\nEnvironment:")
    print(f"  State dim:  {env.obs_dim}")
    print(f"  Action dim: {env.n_actions}")
    print(f"  Shares:     {env.total_shares:,}")
    print(f"  Steps:      {env.n_steps}")
    
    # Create agent
    dqn_config = DQNConfig(
        lr=1e-4,
        gamma=0.99,
        batch_size=64,
        buffer_capacity=100_000,
        min_buffer_size=1_000,
        target_update_freq=1_000,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay_episodes=3_000,
        n_episodes=5_000,
        max_grad_norm=10.0,
    )
    
    agent = DQNAgent(
        state_dim=env.obs_dim,
        action_dim=env.n_actions,
        config=dqn_config,
    )
    
    # Train
    log = train_dqn(env, agent)
    
    # Save model
    agent.save("dqn_order_execution.pt")
    
    # Plot training curves
    plot_training(log)
    
    # ── Evaluate trained agent against baselines ──
    print("\n" + "=" * 60)
    print("EVALUATION: DQN vs BASELINES")
    print("=" * 60)
    
    from baseline import (
        TWAPStrategy, VWAPStrategy, AlmgrenChrissStrategy,
        evaluate_strategy, print_comparison_table,
    )
    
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
    
    results = []
    for strategy, name in [(twap, "TWAP"), (vwap, "VWAP"),
                           (ac, "Almgren-Chriss"), (agent, "DQN")]:
        result = evaluate_strategy(env, strategy, name, n_episodes=n_eval, seed_offset=50000)
        results.append(result)
        print(f"  {name}: done")
    
    print_comparison_table(results)
    
    print(f"\nRisk-adjusted shortfall (mean + 0.5 * std):")
    for r in results:
        ra = r.mean_shortfall + 0.5 * r.std_shortfall
        print(f"  {r.name:<20s} {ra:>8.2f} bps")
    
    # ── Final comparison plot ──
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # Box plots
    ax = axes[0]
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    box_data = [r.shortfalls_bps for r in results]
    box_labels = [r.name for r in results]
    bp = ax.boxplot(box_data, labels=box_labels, patch_artist=True,
                    medianprops=dict(color="black", linewidth=2))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel("Implementation Shortfall (bps)")
    ax.set_title("Shortfall Distribution")
    ax.grid(True, alpha=0.3, axis="y")
    
    # Mean + std bar chart
    ax = axes[1]
    names = [r.name for r in results]
    means = [r.mean_shortfall for r in results]
    stds = [r.std_shortfall for r in results]
    bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors, alpha=0.7, edgecolor="black")
    ax.set_ylabel("Mean Shortfall (bps)")
    ax.set_title("Mean ± Std Shortfall")
    ax.grid(True, alpha=0.3, axis="y")
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{mean:.1f}", ha="center", fontsize=9, fontweight="bold")
    
    # Risk-adjusted comparison
    ax = axes[2]
    ra_values = [r.mean_shortfall + 0.5 * r.std_shortfall for r in results]
    bars = ax.bar(names, ra_values, color=colors, alpha=0.7, edgecolor="black")
    ax.set_ylabel("Risk-Adjusted Shortfall (bps)")
    ax.set_title("Mean + 0.5 × Std")
    ax.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, ra_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}", ha="center", fontsize=9, fontweight="bold")
    
    plt.tight_layout()
    plt.savefig("dqn_vs_baselines.png", dpi=150)
    print("Saved dqn_vs_baselines.png")
    
    # ── Show a single episode execution trace ──
    print("\nGenerating execution trace...")
    
    obs, _ = env.reset(seed=99999)
    inventories = [env.remaining_shares]
    mid_prices = [env.current_mid_price]
    actions_taken = []
    
    done = False
    step = 0
    while not done:
        action = agent.select_action(obs, training=False)
        obs, reward, terminated, truncated, info = env.step(action)
        inventories.append(env.remaining_shares)
        mid_prices.append(env.current_mid_price)
        actions_taken.append(action)
        step += 1
        done = terminated or truncated
    
    fig2, axes2 = plt.subplots(1, 3, figsize=(16, 4.5))
    
    axes2[0].plot(inventories, linewidth=2, color="tab:red")
    axes2[0].set_xlabel("Time Step")
    axes2[0].set_ylabel("Remaining Shares")
    axes2[0].set_title("DQN Execution: Inventory")
    axes2[0].grid(True, alpha=0.3)
    
    axes2[1].plot(mid_prices, linewidth=2, color="tab:green")
    axes2[1].axhline(env.arrival_price, color="black", linestyle="--", linewidth=0.8,
                     label=f"Arrival: ${env.arrival_price:.2f}")
    axes2[1].set_xlabel("Time Step")
    axes2[1].set_ylabel("Mid Price ($)")
    axes2[1].set_title("DQN Execution: Mid-Price")
    axes2[1].legend()
    axes2[1].grid(True, alpha=0.3)
    
    axes2[2].bar(range(len(actions_taken)), actions_taken, color="tab:red", alpha=0.7)
    axes2[2].set_xlabel("Time Step")
    axes2[2].set_ylabel(f"Action (0=wait, {env.n_actions-1}=execute all)")
    axes2[2].set_title("DQN Execution: Actions")
    axes2[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("dqn_execution_trace.png", dpi=150)
    print("Saved dqn_execution_trace.png")
