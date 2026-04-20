# Price simulation engine using Geometric Browninan Motion (GBM)

import numpy as np
from dataclasses import dataclass

@dataclass
class PriceSimConfig:
    initial_price: float = 100.0
    mu: float = 0.0
    sigma: float = 0.20
    n_steps: int = 30
    trading_minutes: float = 30.0
    
    # Time increment per step expressed in years
    @property
    def dt(self) -> float:
        minutes_per_year = 252 * 6.5 * 60
        total_sessions_in_years = self.trading_minutes / minutes_per_year
        return total_sessions_in_years / self.n_steps
    
def simulate_gbm_prices(config: PriceSimConfig, rng: np.random.Generator = None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
        
    dt = config.dt 
    
    z = rng.standard_normal(config.n_steps)
    
    drift_per_step = (config.mu - 0.5 * config.sigma ** 2) * dt
    
    diffusion_per_step = config.sigma * np.sqrt(dt)
    
    log_returns = drift_per_step + diffusion_per_step * z
    
    log_prices = np.log(config.initial_price) + np.concatenate([[0.0], np.cumsum(log_returns)])
    
    prices = np.exp(log_prices)
    return prices

def simulate_spread(config: PriceSimConfig, rng: np.random.Generator = None,
                    base_spread_bps: float = 5.0, mean_reversion: float = 0.3,
                    spread_vol: float = 1.0) -> np.ndarray:
    
    if rng is None:
        rng = np.random.default_rng()
        
    base_spread = base_spread_bps * config.initial_price / 10_000
    
    spreads = np.zeros(config.n_steps + 1)
    spreads[0] = base_spread
    
    spread_vol_dollars = spread_vol * config.initial_price / 10_000
    
    for t in range(config.n_steps):
        shock = spread_vol_dollars * rng.standard_normal()
        spreads[t+1] = spreads[t] + mean_reversion * (base_spread - spreads[t]) + shock 
        spreads[t+1] = max(spreads[t+1], config.initial_price / 10_000)
    
    return spreads

def simulate_volume_profile(config: PriceSimConfig, rng: np.random.Generator = None,
                            noise_scale: float = 0.1) -> np.ndarray:
    
    if rng is None: 
        rng = np.random.default_rng()
    
    t_normalized = np.linspace(-1, 1, config.n_steps)
    base_volume = 1.0 + 0.5 * t_normalized ** 2
    
    noise = 1.0 + noise_scale * rng.standard_normal(config.n_steps)
    noise = np.clip(noise, 0.5, 1.5)

    volume = base_volume * noise
    volume_profile = volume / volume.sum()
    
    return volume_profile

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
 
    config = PriceSimConfig()
    rng = np.random.default_rng(42)
 
    # --- Plot 1: Multiple price paths ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
 
    ax = axes[0]
    for i in range(20):
        prices = simulate_gbm_prices(config, rng)
        ax.plot(prices, alpha=0.5, linewidth=0.8)
    ax.set_title("GBM Price Paths (20 samples)")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Price ($)")
    ax.axhline(config.initial_price, color="black", linestyle="--", linewidth=0.8, label="Initial")
    ax.legend(fontsize=8)
 
    # --- Plot 2: Spread simulation ---
    ax = axes[1]
    for i in range(10):
        spreads = simulate_spread(config, rng)
        ax.plot(spreads * 10_000 / config.initial_price, alpha=0.6, linewidth=0.8)
    ax.set_title("Bid-Ask Spread (10 samples)")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Spread (bps)")
    ax.axhline(5.0, color="black", linestyle="--", linewidth=0.8, label="Base (5 bps)")
    ax.legend(fontsize=8)
 
    # --- Plot 3: Volume profile ---
    ax = axes[2]
    for i in range(5):
        vol = simulate_volume_profile(config, rng)
        ax.bar(range(config.n_steps), vol, alpha=0.3)
    ax.set_title("Intraday Volume Profile (5 samples)")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Fraction of Total Volume")
 
    plt.tight_layout()
    plt.savefig("price_sim_validation.png", dpi=150)
    print("Saved price_sim_validation.png")
 
    prices = simulate_gbm_prices(config, np.random.default_rng(0))
    print(f"\nSanity checks:")
    print(f"  Price path length: {len(prices)} (expected {config.n_steps + 1})")
    print(f"  Starting price: ${prices[0]:.2f} (expected ${config.initial_price:.2f})")
    print(f"  All prices positive: {(prices > 0).all()}")
    print(f"  Price range: ${prices.min():.2f} - ${prices.max():.2f}")
    print(f"  dt (years): {config.dt:.8f}")
    print(f"  dt (minutes): {config.trading_minutes / config.n_steps:.1f}")
 
    spreads = simulate_spread(config, np.random.default_rng(0))
    print(f"\n  Spread path length: {len(spreads)} (expected {config.n_steps + 1})")
    print(f"  Spread range: ${spreads.min():.4f} - ${spreads.max():.4f}")
    print(f"  All spreads positive: {(spreads > 0).all()}")    
     

