import numpy as np
from dataclasses import dataclass
from typing import List
from environment import OrderExecutionEnv, EnvConfig
from price_simulation import PriceSimConfig, simulate_volume_profile
from market_impact import MarketImpactConfig

class TWAPStrategy:
    def __init__(self, total_shares: int, n_steps: int, n_actions: int=51):
        self.total_shares = total_shares
        self.n_steps = n_steps
        self.n_actions = n_actions
        self.schedule = self._compute_schedule()
        
    def _compute_schedule(self) -> np.ndarray:
        base = self.total_shares // self.n_steps
        remainder = self.total_shares % self.n_steps
        schedule = np.full(self.n_steps, base)
        schedule[:remainder] += 1
        return schedule
    
    def get_action(self, step: int, remaining_shares: int, obs: np.ndarray) -> int:
        if remaining_shares <= 0 or step >= self.n_steps:
            return 0
        target_shares = min(self.schedule[step], remaining_shares)
        return self._shares_to_action(target_shares, remaining_shares)
    
    def _shares_to_action(self, target_shares: int, remaining_shares: int) -> int:
        best_action = 0
        best_diff = float("inf")
        for a in range(self.n_actions):
            frac = a / (self.n_actions - 1)
            shares = int(np.round(frac * remaining_shares))
            diff = abs(shares-target_shares)
            if diff < best_diff:
                best_diff = diff
                best_action = a
        if best_action ==0 and target_shares > 0:
            best_action = 1
            
        return best_action
    
class VWAPStrategy:
    def __init__(self, total_shares: int, n_steps: int, n_actions: int = 51, volume_profile: np.ndarray = None):
        self.total_shares = total_shares
        self.n_steps = n_steps
        self.n_actions = n_actions
        
        if volume_profile is None:
            t_norm = np.linspace(-1, 1, n_steps)
            volume_profile = 1.0 + 1.5 * t_norm ** 2
            volume_profile = volume_profile / volume_profile.sum()
            
        self.volume_profile = volume_profile
        self.schedule = self._compute_schedule()
        
    def _compute_schedule(self) -> np.ndarray:
        raw_schedule = self.volume_profile * self.total_shares
        schedule = np.round(raw_schedule).astype(int)
        diff = self.total_shares - schedule.sum()
        if diff != 0:
            idx = np.argmax(schedule)
            schedule[idx] += diff
        return schedule
    
    def get_action(self, step: int, remaining_shares: int, obs: np.ndarray) -> int:
        if remaining_shares <= 0 or step >= self.n_steps:
            return 0
        target_shares = min(self.schedule[step], remaining_shares)
        return self._shares_to_action(target_shares, remaining_shares)
    
    def _shares_to_action(self, target_shares: int, remaining_shares: int) -> int:
        best_action = 0
        best_diff = float("inf")
        for a in range(self.n_actions):
            frac = a / (self.n_actions - 1)
            shares = int(np.round(frac * remaining_shares))
            diff = abs(shares - target_shares)
            if diff < best_diff:
                best_diff = diff
                best_action = a
                
        if best_action == 0 and target_shares > 0:
            best_action = 1
            
        return best_action
    
class AlmgrenChrissStrategy:
    def __init__(self, total_shares: int, n_steps: int, n_actions: int = 51,
                sigma: float = 0.80, eta: float = 0.15, gamma: float = 0.02,
                lambda_risk: float = 1e-2):
        self.total_shares = total_shares
        self.n_steps = n_steps
        self.n_actions = n_actions
        self.sigma = sigma
        self.eta = eta
        self.gamma = gamma
        self.lambda_risk = lambda_risk
        self.schedule = self._compute_schedule()
 
    def _compute_schedule(self) -> np.ndarray:
        T = self.n_steps
        Q = self.total_shares
        kappa_sq = self.lambda_risk * (self.sigma ** 2) / self.eta
        kappa = np.sqrt(max(kappa_sq, 1e-12))
 
        times = np.arange(T + 1)
        sinh_denom = np.sinh(kappa * T)
 
        if abs(sinh_denom) < 1e-12:
            inventory = Q * (1.0 - times / T)
        else:
            inventory = Q * np.sinh(kappa * (T - times)) / sinh_denom
 
        trades = inventory[:-1] - inventory[1:]
        schedule = np.round(trades).astype(int)
 
        diff = Q - schedule.sum()
        if diff != 0:
            idx = np.argmax(schedule)
            schedule[idx] += diff
 
        schedule = np.maximum(schedule, 0)
        return schedule
 
    def get_action(self, step: int, remaining_shares: int, obs: np.ndarray) -> int:
        if remaining_shares <= 0 or step >= self.n_steps:
            return 0
        target_shares = min(self.schedule[step], remaining_shares)
        return self._shares_to_action(target_shares, remaining_shares)
 
    def _shares_to_action(self, target_shares: int, remaining_shares: int) -> int:
        best_action = 0
        best_diff = float("inf")
        for a in range(self.n_actions):
            frac = a / (self.n_actions - 1)
            shares = int(np.round(frac * remaining_shares))
            diff = abs(shares - target_shares)
            if diff < best_diff:
                best_diff = diff
                best_action = a
        if best_action == 0 and target_shares > 0:
            best_action = 1
        return best_action
    
@dataclass
class EvalResult:
    name: str
    shortfalls_bps: np.ndarray
    mean_shortfall: float
    std_shortfall: float
    min_shortfall: float
    max_shortfall: float
    median_shortfall: float
    completion_rate: float
    mean_trades: float
 
def evaluate_strategy(env: OrderExecutionEnv, strategy, name: str,
                      n_episodes: int = 1000, seed_offset: int = 0) -> EvalResult:
    shortfalls = []
    completions = []
    trade_counts = []
 
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        done = False
        step = 0
        n_trades = 0
 
        while not done:
            remaining = env.remaining_shares
            action = strategy.get_action(step, remaining, obs)
            obs, reward, terminated, truncated, info = env.step(action)
            if info["shares_executed"] > 0:
                n_trades += 1
            step += 1
            done = terminated or truncated
 
        shortfalls.append(env.get_total_shortfall_bps())
        completions.append(1.0 if env.remaining_shares == 0 else 0.0)
        trade_counts.append(n_trades)
 
    shortfalls = np.array(shortfalls)
 
    return EvalResult(
        name=name,
        shortfalls_bps=shortfalls,
        mean_shortfall=shortfalls.mean(),
        std_shortfall=shortfalls.std(),
        min_shortfall=shortfalls.min(),
        max_shortfall=shortfalls.max(),
        median_shortfall=np.median(shortfalls),
        completion_rate=np.mean(completions),
        mean_trades=np.mean(trade_counts),
    )
 
 
def print_comparison_table(results: List[EvalResult]):
    print(f"\n{'Strategy':<20s} {'Mean (bps)':>10s} {'Std':>8s} {'Median':>8s} "
          f"{'Min':>8s} {'Max':>8s} {'Compl.':>8s} {'Trades':>8s}")
    print("-" * 90)
    for r in results:
        print(f"{r.name:<20s} {r.mean_shortfall:>10.2f} {r.std_shortfall:>8.2f} "
              f"{r.median_shortfall:>8.2f} {r.min_shortfall:>8.2f} {r.max_shortfall:>8.2f} "
              f"{r.completion_rate:>7.0%} {r.mean_trades:>8.1f}")
 

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
 
    print("=" * 60)
    print("BASELINE STRATEGY EVALUATION")
    print("=" * 60)
 
    env = OrderExecutionEnv()
    n_eval = 1000
 
    print(f"\nEnvironment configuration:")
    print(f"  Volatility: {env.config.price_config.sigma:.0%} annualized")
    print(f"  Order size: {env.config.impact_config.total_shares:,} shares")
    print(f"  Daily volume: {env.config.impact_config.daily_volume:,} shares")
    print(f"  Participation rate: {env.config.impact_config.participation_rate:.1%}")
    print(f"  Temp impact coeff: {env.config.impact_config.temp_impact_coeff}")
    print(f"  Perm impact coeff: {env.config.impact_config.perm_impact_coeff}")
    print(f"  Spread: {env.config.spread_base_bps} bps")
    print(f"  Actions: {env.n_actions}")
 
    twap = TWAPStrategy(env.total_shares, env.n_steps, env.n_actions)
    vwap = VWAPStrategy(env.total_shares, env.n_steps, env.n_actions)
    ac = AlmgrenChrissStrategy(
        env.total_shares, env.n_steps, env.n_actions,
        sigma=env.config.price_config.sigma,
        eta=env.config.impact_config.temp_impact_coeff,
        gamma=env.config.impact_config.perm_impact_coeff,
        lambda_risk=1e-2,
    )
 
    print("\nExecution schedules (shares per step):")
    print(f"  {'Step':<6s} {'TWAP':>8s} {'VWAP':>8s} {'AC':>8s}")
    print("  " + "-" * 34)
    for t in range(env.n_steps):
        print(f"  {t:<6d} {twap.schedule[t]:>8d} {vwap.schedule[t]:>8d} {ac.schedule[t]:>8d}")
    print(f"  {'Total':<6s} {twap.schedule.sum():>8d} {vwap.schedule.sum():>8d} {ac.schedule.sum():>8d}")
 
    print(f"\nEvaluating {n_eval} episodes each...")
 
    results = []
    for strategy, name in [(twap, "TWAP"), (vwap, "VWAP"), (ac, "Almgren-Chriss")]:
        result = evaluate_strategy(env, strategy, name, n_episodes=n_eval, seed_offset=10000)
        results.append(result)
        print(f"  {name}: done")
 
    print_comparison_table(results)
 
    # ── Risk-adjusted comparison ──
    print(f"\nRisk-adjusted shortfall (mean + 0.5 * std):")
    for r in results:
        ra = r.mean_shortfall + 0.5 * r.std_shortfall
        print(f"  {r.name:<20s} {ra:>8.2f} bps")
 
    # ── Visualization ──
    print("\nGenerating plots...")
 
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
 
    # Plot 1: Execution schedules
    ax = axes[0, 0]
    steps = np.arange(env.n_steps)
    width = 0.25
    ax.bar(steps - width, twap.schedule, width, label="TWAP", color="tab:blue", alpha=0.8)
    ax.bar(steps, vwap.schedule, width, label="VWAP", color="tab:orange", alpha=0.8)
    ax.bar(steps + width, ac.schedule, width, label="Almgren-Chriss", color="tab:green", alpha=0.8)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Shares to Execute")
    ax.set_title("Execution Schedules")
    ax.legend()
    ax.grid(True, alpha=0.3)
 
    # Plot 2: Inventory trajectories
    ax = axes[0, 1]
    for strat, name, color in [(twap, "TWAP", "tab:blue"), (vwap, "VWAP", "tab:orange"),
                                (ac, "Almgren-Chriss", "tab:green")]:
        cum = env.total_shares - np.concatenate([[0], np.cumsum(strat.schedule)])
        ax.plot(cum, label=name, linewidth=2, color=color)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Remaining Shares")
    ax.set_title("Inventory Trajectories")
    ax.legend()
    ax.grid(True, alpha=0.3)
 
    # Plot 3: Shortfall box plots
    ax = axes[1, 0]
    box_data = [r.shortfalls_bps for r in results]
    box_labels = [r.name for r in results]
    bp = ax.boxplot(box_data, labels=box_labels, patch_artist=True,
                    medianprops=dict(color="black", linewidth=2))
    colors = ["tab:blue", "tab:orange", "tab:green"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel("Implementation Shortfall (bps)")
    ax.set_title("Shortfall Distribution (1,000 episodes)")
    ax.grid(True, alpha=0.3, axis="y")
 
    # Plot 4: Shortfall histograms
    ax = axes[1, 1]
    for r, color in zip(results, colors):
        ax.hist(r.shortfalls_bps, bins=40, alpha=0.4, color=color, label=r.name,
                edgecolor="black", linewidth=0.3)
        ax.axvline(r.mean_shortfall, color=color, linestyle="--", linewidth=1.5)
    ax.set_xlabel("Implementation Shortfall (bps)")
    ax.set_ylabel("Count")
    ax.set_title("Shortfall Histograms")
    ax.legend()
    ax.grid(True, alpha=0.3)
 
    plt.tight_layout()
    plt.savefig("baseline_evaluation.png", dpi=150)
    print("Saved baseline_evaluation.png")
 
    # ── Single episode comparison ──
    fig2, axes2 = plt.subplots(1, 3, figsize=(16, 4.5))
 
    for strat, name, color in [(twap, "TWAP", "tab:blue"), (vwap, "VWAP", "tab:orange"),
                                (ac, "Almgren-Chriss", "tab:green")]:
        obs, _ = env.reset(seed=12345)
        inventories = [env.remaining_shares]
        mid_prices = [env.current_mid_price]
        done = False
        step = 0
        while not done:
            remaining = env.remaining_shares
            action = strat.get_action(step, remaining, obs)
            obs, reward, terminated, truncated, info = env.step(action)
            inventories.append(env.remaining_shares)
            mid_prices.append(env.current_mid_price)
            step += 1
            done = terminated or truncated
        axes2[0].plot(inventories, label=name, linewidth=2, color=color)
        axes2[1].plot(mid_prices, label=name, linewidth=2, color=color)
 
    axes2[0].set_xlabel("Time Step")
    axes2[0].set_ylabel("Remaining Shares")
    axes2[0].set_title("Inventory Trajectories (Same Episode)")
    axes2[0].legend()
    axes2[0].grid(True, alpha=0.3)
 
    axes2[1].set_xlabel("Time Step")
    axes2[1].set_ylabel("Mid Price ($)")
    axes2[1].set_title("Mid-Price Under Each Strategy")
    axes2[1].legend()
    axes2[1].grid(True, alpha=0.3)
 
    ax = axes2[2]
    names = [r.name for r in results]
    means = [r.mean_shortfall for r in results]
    stds = [r.std_shortfall for r in results]
    bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors, alpha=0.7, edgecolor="black")
    ax.set_ylabel("Mean Shortfall (bps)")
    ax.set_title("Strategy Comparison")
    ax.grid(True, alpha=0.3, axis="y")
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{mean:.2f}", ha="center", fontsize=10, fontweight="bold")
 
    plt.tight_layout()
    plt.savefig("baseline_comparison.png", dpi=150)
    print("Saved baseline_comparison.png")
