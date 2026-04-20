import numpy as np
from dataclasses import dataclass

@dataclass
class MarketImpactConfig:
    temp_impact_coeff: float = 0.15
    perm_impact_coeff: float = 0.02
    total_shares: int = 10_000
    daily_volume: int = 1_000_000
    n_steps: int = 30
    
    @property
    def volume_per_step(self) -> float:
        fraction_of_day = self.n_steps / 390.0
        return self.daily_volume * fraction_of_day / self.n_steps
    
    @property
    def participation_rate(self) -> float:
        total_market_volume_in_window = self.volume_per_step * self.n_steps
        return self.total_shares / total_market_volume_in_window
    
def compute_temporary_impact(trade_volume: float, config: MarketImpactConfig) -> float: 
    if trade_volume == 0:
        return 0.0
        
    normalized_volume = abs(trade_volume) / config.volume_per_step
    impact = config.temp_impact_coeff * np.sign(trade_volume) * np.sqrt(normalized_volume)
    return impact
    
def compute_permanent_impact(trade_volume: float, config: MarketImpactConfig) -> float:
    if trade_volume == 0:
        return 0.0
    
    normalized_volume = trade_volume / config.volume_per_step
    impact = config.perm_impact_coeff * normalized_volume
    return impact


def compute_execution_price(mid_price: float, half_spread: float, trade_volume: float, config: MarketImpactConfig) -> float:
    if trade_volume <= 0:
        return mid_price
    
    temp_impact = compute_temporary_impact(trade_volume, config)
    exec_price = mid_price + half_spread + temp_impact
    
    return exec_price

def compute_new_mid_price(mid_price: float, trade_volume: float, config: MarketImpactConfig) -> float:
    perm_impact = compute_permanent_impact(trade_volume, config)
    return perm_impact + mid_price

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
 
    config = MarketImpactConfig()
 
    print("Market Impact Configuration:")
    print(f"  Total order: {config.total_shares:,} shares")
    print(f"  Daily volume: {config.daily_volume:,} shares")
    print(f"  Volume per step: {config.volume_per_step:,.0f} shares")
    print(f"  Participation rate: {config.participation_rate:.1%}")
    print(f"  Temp impact coeff (eta): {config.temp_impact_coeff}")
    print(f"  Perm impact coeff (gamma): {config.perm_impact_coeff}")
 
    # ── Plot 1: Impact as a function of trade size ──
 
    trade_sizes = np.linspace(0, config.total_shares / 3, 200)
 
    temp_impacts = [compute_temporary_impact(v, config) for v in trade_sizes]
    perm_impacts = [compute_permanent_impact(v, config) for v in trade_sizes]
    total_impacts = [t + p for t, p in zip(temp_impacts, perm_impacts)]
 
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
 
    ax = axes[0]
    ax.plot(trade_sizes, temp_impacts, label="Temporary (sqrt)", linewidth=2, color="tab:blue")
    ax.plot(trade_sizes, perm_impacts, label="Permanent (linear)", linewidth=2, color="tab:orange")
    ax.plot(trade_sizes, total_impacts, label="Total", linewidth=2, color="tab:red", linestyle="--")
    ax.set_xlabel("Trade Size (shares)")
    ax.set_ylabel("Impact ($)")
    ax.set_title("Impact vs. Trade Size")
    ax.legend()
    ax.grid(True, alpha=0.3)
 
    # ── Plot 2: Impact in basis points ──
 
    mid_price = 100.0
    temp_bps = [compute_temporary_impact(v, config) / mid_price * 10_000 for v in trade_sizes]
    perm_bps = [compute_permanent_impact(v, config) / mid_price * 10_000 for v in trade_sizes]
 
    ax = axes[1]
    ax.plot(trade_sizes, temp_bps, label="Temporary", linewidth=2, color="tab:blue")
    ax.plot(trade_sizes, perm_bps, label="Permanent", linewidth=2, color="tab:orange")
    ax.set_xlabel("Trade Size (shares)")
    ax.set_ylabel("Impact (bps)")
    ax.set_title("Impact in Basis Points")
    ax.legend()
    ax.grid(True, alpha=0.3)
 
    # ── Plot 3: Cumulative permanent impact over a TWAP execution ──
    # Show how the mid-price drifts upward as we execute uniformly
 
    shares_per_step = config.total_shares / config.n_steps
    mid_prices_twap = [mid_price]
    cumulative_perm = [0.0]
 
    current_mid = mid_price
    for t in range(config.n_steps):
        perm = compute_permanent_impact(shares_per_step, config)
        current_mid += perm
        mid_prices_twap.append(current_mid)
        cumulative_perm.append(cumulative_perm[-1] + perm)
 
    ax = axes[2]
    ax.plot(mid_prices_twap, label="Mid-price (TWAP)", linewidth=2, color="tab:green")
    ax.axhline(mid_price, color="black", linestyle="--", linewidth=0.8, label="Arrival price")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Mid Price ($)")
    ax.set_title(f"Cumulative Permanent Impact\n(TWAP: {shares_per_step:.0f} shares/step)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
 
    # Add annotation showing total drift
    total_drift_bps = (mid_prices_twap[-1] - mid_price) / mid_price * 10_000
    ax.annotate(f"Total drift: {total_drift_bps:.1f} bps",
                xy=(config.n_steps, mid_prices_twap[-1]),
                xytext=(config.n_steps * 0.6, mid_prices_twap[-1] + 0.01),
                fontsize=9, arrowprops=dict(arrowstyle="->", color="gray"))
 
    plt.tight_layout()
    plt.savefig("impact_model_validation.png", dpi=150)
    print("\nSaved impact_model_validation.png")
 
    # ── Sanity checks ──
 
    print("\nSanity checks:")
 
    # Trading zero shares should have zero impact
    assert compute_temporary_impact(0, config) == 0.0
    assert compute_permanent_impact(0, config) == 0.0
    print("  ✓ Zero volume → zero impact")
 
    # Impact should be positive for positive volume (buying pushes price up)
    assert compute_temporary_impact(1000, config) > 0
    assert compute_permanent_impact(1000, config) > 0
    print("  ✓ Positive volume → positive impact")
 
    # Temporary impact should be concave (doubling volume < doubles impact)
    imp_1000 = compute_temporary_impact(1000, config)
    imp_2000 = compute_temporary_impact(2000, config)
    assert imp_2000 < 2 * imp_1000, "Temporary impact should be concave!"
    print(f"  ✓ Concavity: impact(2000) = ${imp_2000:.4f} < 2 × impact(1000) = ${2*imp_1000:.4f}")
 
    # Permanent impact should be linear (doubling volume = doubles impact)
    perm_1000 = compute_permanent_impact(1000, config)
    perm_2000 = compute_permanent_impact(2000, config)
    assert abs(perm_2000 - 2 * perm_1000) < 1e-10, "Permanent impact should be linear!"
    print(f"  ✓ Linearity: perm(2000) = ${perm_2000:.6f} = 2 × perm(1000) = ${2*perm_1000:.6f}")
 
    # Execution price should be higher than mid-price (buying costs more)
    exec_p = compute_execution_price(100.0, 0.025, 1000, config)
    assert exec_p > 100.0
    print(f"  ✓ Execution price ${exec_p:.4f} > mid-price $100.00")
 
    # Check reasonable magnitudes for the full order
    full_temp = compute_temporary_impact(config.total_shares, config)
    full_temp_bps = full_temp / mid_price * 10_000
    print(f"\n  Full order temp impact: ${full_temp:.4f} ({full_temp_bps:.1f} bps)")
    print(f"  Full order perm impact: ${compute_permanent_impact(config.total_shares, config):.4f}")
    print(f"  This means dumping everything at once costs ~{full_temp_bps:.0f} bps in temp impact alone")
    print(f"  vs. spreading it out over {config.n_steps} steps via TWAP")
    print(f"  Total permanent drift from TWAP: {total_drift_bps:.1f} bps (unavoidable)")
        