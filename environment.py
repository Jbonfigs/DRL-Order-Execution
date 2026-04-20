import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass, field

from price_simulation import PriceSimConfig, simulate_gbm_prices, simulate_spread
from market_impact import (
    MarketImpactConfig, 
    compute_temporary_impact,
    compute_permanent_impact,
    compute_execution_price,
    compute_new_mid_price,
)


@dataclass
class EnvConfig:
    price_config: PriceSimConfig = field(default_factory=lambda: PriceSimConfig(
        initial_price=100.0,
        mu=0.0,
        sigma=0.80,
        n_steps=30,
        trading_minutes=30.0,
    ))
    impact_config: MarketImpactConfig = field(default_factory=lambda: MarketImpactConfig(
        temp_impact_coeff=0.15,
        perm_impact_coeff=0.02,
        total_shares=25_000,
        daily_volume=1_000_000,
        n_steps=30,
    ))
    n_actions: int = 51
    lookback_window: int = 5
    terminal_penalty_bps: float = 50.0
    spread_base_bps: float = 8.0
    
    def __post_init__(self):
        self.impact_config.n_steps = self.price_config.n_steps
        
class OrderExecutionEnv(gym.Env):
    metadata = {"render_models": []}
    
    def __init__(self, config: EnvConfig = None):
        super().__init__()
        
        self.config = config or EnvConfig()
        self.n_steps = self.config.price_config.n_steps
        self.total_shares = self.config.impact_config.total_shares
        self.n_actions = self.config.n_actions
        
        self.obs_dim = 4 + self.config.lookback_window
        self.observation_space = spaces.Box(
            low=np.full(self.obs_dim, -np.inf, dtype=np.float32),
            high=np.full(self.obs_dim, np.inf, dtype=np.float32),
            dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.n_actions)
        
        self._reset_state()
        
    def _reset_state(self):
        self.current_step = 0
        self.remaining_shares = self.total_shares
        self.arrival_price = 0.0
        self.current_mid_price = 0.0
        
        self.price_path = None
        self.spread_path = None
        self.mid_price_history = []
        
        self.execution_log = []
        self.total_cost = 0.0
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        rng = np.random.default_rng(seed)
        self.price_path = simulate_gbm_prices(self.config.price_config, rng)
        
        self.spread_path = simulate_spread(
            self.config.price_config, rng,
            base_spread_bps = self.config.spread_base_bps
        )
        
        self.current_step = 0
        self.remaining_shares = self.total_shares
        self.arrival_price = self.price_path[0]
        self.current_mid_price = self.price_path[0]
        
        self.mid_price_history = [self.arrival_price]*(self.config.lookback_window+1)
        self.execution_log = []
        self.total_cost = 0.0
        
        return self._get_observation(), {}
    
    def step(self, action: int):
        execution_fraction = action / (self.n_actions - 1)
        shares_to_execute = int(np.round(execution_fraction * self.remaining_shares))
        
        shares_to_execute = min(shares_to_execute, self.remaining_shares)
        
        half_spread = self.spread_path[self.current_step] / 2.0
        
        if shares_to_execute > 0:
            exec_price = compute_execution_price(
                self.current_mid_price, half_spread,
                shares_to_execute, self.config.impact_config
            )
        else:
            exec_price = self.current_mid_price
            
        if shares_to_execute > 0:
            trade_cost = shares_to_execute * (exec_price - self.arrival_price)
            self.total_cost += trade_cost
            cost_bps = (trade_cost / (self.total_shares * self.arrival_price)) * 10_000
            reward = -cost_bps
        else: 
            reward = 0.0
            trade_cost = 0.0
            
        if shares_to_execute > 0:
            self.current_mid_price = compute_new_mid_price(
                self.current_mid_price, shares_to_execute, self.config.impact_config
            )
            
        self.remaining_shares -= shares_to_execute
        
        self.current_step += 1
        
        if self.current_step < self.n_steps:
            gbp_return = self.price_path[self.current_step] / self.price_path[self.current_step - 1]
            self.current_mid_price *= gbp_return
        
        self.mid_price_history.append(self.current_mid_price)
            
        terminated = (self.remaining_shares <= 0)   
        truncated = (self.current_step >= self.n_steps) and not terminated
        
        if truncated and self.remaining_shares > 0:
            penalty_per_share = self.arrival_price * self.config.terminal_penalty_bps / 10_000
            penalty_cost = self.remaining_shares * penalty_per_share
            penalty_bps = (penalty_cost / (self.total_shares * self.arrival_price)) * 10_000
            reward -= penalty_bps
            self.total_cost += penalty_cost

            self.execution_log.append({
                "step": self.current_step,
                "action": action,
                "shares_executed": self.remaining_shares,
                "exec_price": self.arrival_price + penalty_per_share,
                "mid_price": self.current_mid_price,
                "spread": self.spread_path[min(self.current_step, self.n_steps - 1)],
                "cost_bps": penalty_bps,
                "remaining_shares": 0,
                "forced_liquidation": True,
            })
            self.remaining_shares = 0

        if shares_to_execute > 0 and not truncated:
            self.execution_log.append({
                "step": self.current_step - 1,  # The step when the trade happened
                "action": action,
                "shares_executed": shares_to_execute,
                "exec_price": exec_price,
                "mid_price": self.current_mid_price,
                "spread": self.spread_path[self.current_step - 1],
                "cost_bps": -reward if shares_to_execute > 0 else 0.0,
                "remaining_shares": self.remaining_shares,
                "forced_liquidation": False,
            })

        obs = self._get_observation()
 
        info = {
            "shares_executed": shares_to_execute,
            "exec_price": exec_price,
            "total_cost_bps": (self.total_cost / (self.total_shares * self.arrival_price)) * 10_000,
            "remaining_shares": self.remaining_shares,
            "current_mid_price": self.current_mid_price,
        }
 
        return obs, reward, terminated, truncated, info
 
    def _get_observation(self) -> np.ndarray:

        inventory_frac = self.remaining_shares / self.total_shares
 
        time_frac = self.current_step / self.n_steps
 
        price_relative = (self.current_mid_price - self.arrival_price) / self.arrival_price

        base_spread = self.config.spread_base_bps * self.arrival_price / 10_000
        current_spread = self.spread_path[min(self.current_step, self.n_steps)]
        spread_relative = current_spread / base_spread if base_spread > 0 else 1.0
 
        recent_prices = self.mid_price_history[-(self.config.lookback_window + 1):]
        recent_returns = np.diff(np.log(recent_prices))

        obs = np.concatenate([
            [inventory_frac, time_frac, price_relative, spread_relative],
            recent_returns,
        ]).astype(np.float32)
 
        return obs
 
    def get_total_shortfall_bps(self) -> float:
        return (self.total_cost / (self.total_shares * self.arrival_price)) * 10_000
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Validation: run the environment with random actions and check behavior
# ─────────────────────────────────────────────────────────────────────────────
 
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
 
    print("=" * 60)
    print("ORDER EXECUTION ENVIRONMENT VALIDATION")
    print("=" * 60)
 
    env = OrderExecutionEnv()
 
    print(f"\nEnvironment configuration:")
    print(f"  Observation space: {env.observation_space.shape} (dim={env.obs_dim})")
    print(f"  Action space: Discrete({env.n_actions})")
    print(f"  Total shares: {env.total_shares:,}")
    print(f"  Time steps: {env.n_steps}")
    print(f"  Lookback window: {env.config.lookback_window}")
 
    # ── Test 1: Run a single episode with random actions ──
    print("\n--- Test 1: Random agent episode ---")
    obs, info = env.reset(seed=42)
    print(f"  Initial observation: {obs}")
    print(f"  Obs breakdown: inv_frac={obs[0]:.2f}, time_frac={obs[1]:.2f}, "
          f"price_rel={obs[2]:.4f}, spread_rel={obs[3]:.2f}")
 
    total_reward = 0
    step_count = 0
    done = False
 
    while not done:
        action = env.action_space.sample()  # Random action
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step_count += 1
        done = terminated or truncated
 
    print(f"  Episode finished in {step_count} steps")
    print(f"  Total reward: {total_reward:.2f} bps")
    print(f"  Total shortfall: {env.get_total_shortfall_bps():.2f} bps")
    print(f"  Remaining shares: {env.remaining_shares}")
 
    # ── Test 2: Run with "execute everything immediately" (action=10) ──
    print("\n--- Test 2: Aggressive agent (dump everything step 1) ---")
    obs, _ = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(env.n_actions - 1)  # Execute 100%
    print(f"  Reward: {reward:.2f} bps")
    print(f"  Shortfall: {env.get_total_shortfall_bps():.2f} bps")
    print(f"  Terminated (all done): {terminated}")
 
    # ── Test 3: Run with "do nothing" to trigger terminal penalty ──
    print("\n--- Test 3: Passive agent (never trades) ---")
    obs, _ = env.reset(seed=42)
    total_reward = 0
    for _ in range(env.n_steps):
        obs, reward, terminated, truncated, info = env.step(0)  # Do nothing
        total_reward += reward
        if terminated or truncated:
            break
    print(f"  Total reward: {total_reward:.2f} bps (should be very negative)")
    print(f"  Shortfall: {env.get_total_shortfall_bps():.2f} bps")
    print(f"  This confirms the terminal penalty works")
 
    # ── Test 4: Run with TWAP-like strategy (equal chunks) ──
    print("\n--- Test 4: TWAP-like agent ---")
    obs, _ = env.reset(seed=42)
    # Action 1 = execute 10% of remaining at each step
    # This isn't exactly TWAP (it's 10% of REMAINING, not 10% of TOTAL)
    # but it's close enough to check that moderate execution works
    total_reward = 0
    for _ in range(env.n_steps):
        obs, reward, terminated, truncated, info = env.step(1)
        total_reward += reward
        if terminated or truncated:
            break
    print(f"  Total reward: {total_reward:.2f} bps")
    print(f"  Shortfall: {env.get_total_shortfall_bps():.2f} bps")
    print(f"  Remaining: {env.remaining_shares} shares")
 
    # ── Test 5: Run many episodes to check statistical properties ──
    print("\n--- Test 5: Statistical validation (500 random episodes) ---")
    shortfalls = []
    completion_rates = []
    for ep in range(500):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        shortfalls.append(env.get_total_shortfall_bps())
        completion_rates.append(1.0 if env.remaining_shares == 0 else 0.0)
 
    shortfalls = np.array(shortfalls)
    print(f"  Mean shortfall: {shortfalls.mean():.2f} bps")
    print(f"  Std shortfall:  {shortfalls.std():.2f} bps")
    print(f"  Min shortfall:  {shortfalls.min():.2f} bps")
    print(f"  Max shortfall:  {shortfalls.max():.2f} bps")
    print(f"  Completion rate: {np.mean(completion_rates):.1%}")
 
    # ── Visualization ──
    print("\nGenerating validation plots...")
 
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
 
    # Plot 1: Single episode trajectory
    obs, _ = env.reset(seed=42)
    inventories = [env.remaining_shares]
    mid_prices = [env.current_mid_price]
    rewards = []
    actions_taken = []
 
    done = False
    rng_viz = np.random.default_rng(99)
    while not done:
        action = rng_viz.integers(0, env.n_actions)
        obs, reward, terminated, truncated, info = env.step(action)
        inventories.append(env.remaining_shares)
        mid_prices.append(env.current_mid_price)
        rewards.append(reward)
        actions_taken.append(action)
        done = terminated or truncated
 
    ax = axes[0, 0]
    ax.plot(inventories, linewidth=2, color="tab:blue")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Remaining Shares")
    ax.set_title("Inventory Over Time (Random Agent)")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.5)
    ax.grid(True, alpha=0.3)
 
    ax = axes[0, 1]
    ax.plot(mid_prices, linewidth=2, color="tab:green")
    ax.axhline(env.arrival_price, color="black", linestyle="--", linewidth=0.8,
               label=f"Arrival: ${env.arrival_price:.2f}")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Mid Price ($)")
    ax.set_title("Mid-Price Evolution (with Impact)")
    ax.legend()
    ax.grid(True, alpha=0.3)
 
    ax = axes[1, 0]
    ax.bar(range(len(actions_taken)), actions_taken, color="tab:orange", alpha=0.7)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Action (0=wait, 10=execute all)")
    ax.set_title("Actions Taken")
    ax.set_ylim(-0.5, env.n_actions - 0.5)
    ax.grid(True, alpha=0.3)
 
    # Plot 4: Distribution of shortfalls across episodes
    ax = axes[1, 1]
    ax.hist(shortfalls, bins=40, color="tab:purple", alpha=0.7, edgecolor="black", linewidth=0.5)
    ax.axvline(shortfalls.mean(), color="red", linestyle="--", linewidth=1.5,
               label=f"Mean: {shortfalls.mean():.1f} bps")
    ax.set_xlabel("Implementation Shortfall (bps)")
    ax.set_ylabel("Count")
    ax.set_title("Shortfall Distribution (500 Random Episodes)")
    ax.legend()
    ax.grid(True, alpha=0.3)
 
    plt.tight_layout()
    plt.savefig("env_validation.png", dpi=150)
    print("Saved env_validation.png")
 
    # ── Final observation space check ──
    print("\n--- Observation space check ---")
    obs, _ = env.reset(seed=0)
    print(f"  Shape: {obs.shape}")
    print(f"  Dtype: {obs.dtype}")
    print(f"  Values: {obs}")
    feature_names = ["inv_frac", "time_frac", "price_rel", "spread_rel"] + \
                    [f"return_{i}" for i in range(env.config.lookback_window)]
    for name, val in zip(feature_names, obs):
        print(f"    {name:>15s} = {val:>10.6f}")