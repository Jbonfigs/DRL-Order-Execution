import numpy as np
import torch

from environment import OrderExecutionEnv, EnvConfig
from price_simulation import PriceSimConfig
from market_impact import MarketImpactConfig
from DQN_Agent import DQNAgent, DQNConfig
from baseline import (
    TWAPStrategy, VWAPStrategy, AlmgrenChrissStrategy,
    evaluate_strategy, print_comparison_table, EvalResult,
)


def make_env(sigma=0.80, total_shares=25_000, spread_bps=8.0,
             temp_impact=0.15, perm_impact=0.02):
    price_cfg = PriceSimConfig(
        initial_price=100.0, mu=0.0, sigma=sigma,
        n_steps=30, trading_minutes=30.0,
    )
    impact_cfg = MarketImpactConfig(
        temp_impact_coeff=temp_impact, perm_impact_coeff=perm_impact,
        total_shares=total_shares, daily_volume=1_000_000, n_steps=30,
    )
    env_config = EnvConfig(
        price_config=price_cfg, impact_config=impact_cfg,
        spread_base_bps=spread_bps, n_actions=51,
    )
    return OrderExecutionEnv(config=env_config)


def make_baselines(env):
    twap = TWAPStrategy(env.total_shares, env.n_steps, env.n_actions)
    vwap = VWAPStrategy(env.total_shares, env.n_steps, env.n_actions)
    ac = AlmgrenChrissStrategy(
        env.total_shares, env.n_steps, env.n_actions,
        sigma=env.config.price_config.sigma,
        eta=env.config.impact_config.temp_impact_coeff,
        gamma=env.config.impact_config.perm_impact_coeff,
        lambda_risk=1e-2,
    )
    return twap, vwap, ac


def evaluate_all(env, agent, n_eval=500):
    twap, vwap, ac = make_baselines(env)
    results = []
    for strategy, name in [(twap, "TWAP"), (vwap, "VWAP"),
                           (ac, "Almgren-Chriss"), (agent, "DQN")]:
        r = evaluate_strategy(env, strategy, name, n_episodes=n_eval, seed_offset=80000)
        results.append(r)
    return results


def print_regime_results(regime_name, description, results):
    print(f"\n{'─' * 70}")
    print(f"  REGIME: {regime_name}")
    print(f"  {description}")
    print(f"{'─' * 70}")
    print_comparison_table(results)
    print(f"\n  Risk-adjusted (mean + 0.5*std):")
    for r in results:
        ra = r.mean_shortfall + 0.5 * r.std_shortfall
        print(f"    {r.name:<20s} {ra:>8.2f} bps")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("=" * 70)
    print("SENSITIVITY ANALYSIS — DQN Robustness Across Market Conditions")
    print("=" * 70)

    training_env = make_env() 
    agent = DQNAgent(
        state_dim=training_env.obs_dim,
        action_dim=training_env.n_actions,
        config=DQNConfig(),
    )
    agent.load("dqn_order_execution.pt")
    agent.epsilon = 0.0  

    n_eval = 500


    regimes = [
        ("Training Defaults",
         "sigma=0.80, shares=25k, spread=8bps, impact=0.15",
         {}),

        ("Low Volatility",
         "sigma=0.20 — calm market, less timing risk",
         {"sigma": 0.20}),

        ("Medium Volatility",
         "sigma=0.40 — moderate market conditions",
         {"sigma": 0.40}),

        ("Extreme Volatility",
         "sigma=1.50 — crisis-like conditions, very high timing risk",
         {"sigma": 1.50}),

        ("Small Order",
         "10,000 shares — lower participation rate, less impact",
         {"total_shares": 10_000}),

        ("Large Order",
         "50,000 shares — high participation rate, heavy impact",
         {"total_shares": 50_000}),

        ("Tight Spread",
         "3 bps spread — very liquid market",
         {"spread_bps": 3.0}),

        ("Wide Spread",
         "20 bps spread — illiquid market, expensive to cross",
         {"spread_bps": 20.0}),

        ("Low Impact",
         "temp=0.05 — market absorbs trades easily",
         {"temp_impact": 0.05, "perm_impact": 0.005}),

        ("High Impact",
         "temp=0.30 — large trades move the market significantly",
         {"temp_impact": 0.30, "perm_impact": 0.04}),
    ]


    all_regime_results = []

    for regime_name, description, kwargs in regimes:
        print(f"\nEvaluating: {regime_name}...", end=" ", flush=True)
        env = make_env(**kwargs)
        results = evaluate_all(env, agent, n_eval=n_eval)
        all_regime_results.append((regime_name, description, results))
        print("done")
        print_regime_results(regime_name, description, results)


    print("\n\n" + "=" * 70)
    print("SUMMARY — DQN vs Best Baseline Across All Regimes")
    print("=" * 70)

    print(f"\n{'Regime':<22s} {'DQN Mean':>9s} {'DQN Std':>8s} {'DQN RA':>7s} │ "
          f"{'Best BL':>8s} {'BL Std':>7s} {'BL RA':>7s} │ "
          f"{'RA Diff':>7s} {'Winner':>8s}")
    print("─" * 105)

    summary_data = []
    for regime_name, _, results in all_regime_results:
        dqn_r = [r for r in results if r.name == "DQN"][0]
        baselines = [r for r in results if r.name != "DQN"]

        # Best baseline by risk-adjusted metric
        best_bl = min(baselines, key=lambda r: r.mean_shortfall + 0.5 * r.std_shortfall)

        dqn_ra = dqn_r.mean_shortfall + 0.5 * dqn_r.std_shortfall
        bl_ra = best_bl.mean_shortfall + 0.5 * best_bl.std_shortfall
        ra_diff = bl_ra - dqn_ra
        winner = "DQN" if dqn_ra < bl_ra else best_bl.name

        summary_data.append({
            "regime": regime_name,
            "dqn_mean": dqn_r.mean_shortfall,
            "dqn_std": dqn_r.std_shortfall,
            "dqn_ra": dqn_ra,
            "bl_name": best_bl.name,
            "bl_mean": best_bl.mean_shortfall,
            "bl_std": best_bl.std_shortfall,
            "bl_ra": bl_ra,
            "ra_diff": ra_diff,
            "winner": winner,
        })

        print(f"{regime_name:<22s} {dqn_r.mean_shortfall:>9.2f} {dqn_r.std_shortfall:>8.2f} "
              f"{dqn_ra:>7.2f} │ {best_bl.mean_shortfall:>8.2f} {best_bl.std_shortfall:>7.2f} "
              f"{bl_ra:>7.2f} │ {ra_diff:>+7.2f} {winner:>8s}")

    dqn_wins = sum(1 for s in summary_data if s["winner"] == "DQN")
    print(f"\nDQN wins {dqn_wins}/{len(summary_data)} regimes on risk-adjusted metric")

    # ── Visualization ──
    print("\nGenerating sensitivity analysis plots...")

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    regime_names = [s["regime"] for s in summary_data]
    short_names = [n.replace("Training Defaults", "Default").replace("Volatility", "Vol")
                    .replace("Almgren-Chriss", "AC") for n in regime_names]

    # Plot 1: Mean shortfall comparison
    ax = axes[0, 0]
    x = np.arange(len(summary_data))
    width = 0.35
    dqn_means = [s["dqn_mean"] for s in summary_data]
    bl_means = [s["bl_mean"] for s in summary_data]
    ax.bar(x - width/2, dqn_means, width, label="DQN", color="tab:red", alpha=0.8)
    ax.bar(x + width/2, bl_means, width, label="Best Baseline", color="tab:green", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Mean Shortfall (bps)")
    ax.set_title("Mean Shortfall: DQN vs Best Baseline")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 2: Std comparison
    ax = axes[0, 1]
    dqn_stds = [s["dqn_std"] for s in summary_data]
    bl_stds = [s["bl_std"] for s in summary_data]
    ax.bar(x - width/2, dqn_stds, width, label="DQN", color="tab:red", alpha=0.8)
    ax.bar(x + width/2, bl_stds, width, label="Best Baseline", color="tab:green", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Std Shortfall (bps)")
    ax.set_title("Shortfall Volatility: DQN vs Best Baseline")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 3: Risk-adjusted comparison
    ax = axes[1, 0]
    dqn_ras = [s["dqn_ra"] for s in summary_data]
    bl_ras = [s["bl_ra"] for s in summary_data]
    ax.bar(x - width/2, dqn_ras, width, label="DQN", color="tab:red", alpha=0.8)
    ax.bar(x + width/2, bl_ras, width, label="Best Baseline", color="tab:green", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Risk-Adjusted Shortfall (bps)")
    ax.set_title("Risk-Adjusted: DQN vs Best Baseline")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 4: Improvement (RA gap)
    ax = axes[1, 1]
    ra_diffs = [s["ra_diff"] for s in summary_data]
    colors_bar = ["tab:green" if d > 0 else "tab:red" for d in ra_diffs]
    ax.bar(x, ra_diffs, color=colors_bar, alpha=0.8, edgecolor="black")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("RA Improvement (bps)")
    ax.set_title("DQN Improvement Over Best Baseline\n(Positive = DQN Wins)")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("sensitivity_analysis.png", dpi=150)
    print("Saved sensitivity_analysis.png")

    # ── Volatility-specific deep dive ──
    print("\nGenerating volatility deep-dive...")

    vol_regimes = [r for r in all_regime_results if "Vol" in r[0] or "Default" in r[0]]
    fig2, axes2 = plt.subplots(1, 3, figsize=(16, 5))

    vol_labels = [r[0] for r in vol_regimes]
    strategies = ["TWAP", "VWAP", "Almgren-Chriss", "DQN"]
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    # Mean shortfall by volatility
    ax = axes2[0]
    x2 = np.arange(len(vol_regimes))
    w = 0.2
    for i, (strat_name, color) in enumerate(zip(strategies, colors)):
        vals = []
        for _, _, results in vol_regimes:
            r = [r for r in results if r.name == strat_name][0]
            vals.append(r.mean_shortfall)
        ax.bar(x2 + i * w - 1.5 * w, vals, w, label=strat_name, color=color, alpha=0.8)
    ax.set_xticks(x2)
    ax.set_xticklabels(vol_labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Mean Shortfall (bps)")
    ax.set_title("Mean Shortfall by Volatility")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    # Std by volatility
    ax = axes2[1]
    for i, (strat_name, color) in enumerate(zip(strategies, colors)):
        vals = []
        for _, _, results in vol_regimes:
            r = [r for r in results if r.name == strat_name][0]
            vals.append(r.std_shortfall)
        ax.bar(x2 + i * w - 1.5 * w, vals, w, label=strat_name, color=color, alpha=0.8)
    ax.set_xticks(x2)
    ax.set_xticklabels(vol_labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Std Shortfall (bps)")
    ax.set_title("Shortfall Volatility by Regime")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    # Risk-adjusted by volatility
    ax = axes2[2]
    for i, (strat_name, color) in enumerate(zip(strategies, colors)):
        vals = []
        for _, _, results in vol_regimes:
            r = [r for r in results if r.name == strat_name][0]
            vals.append(r.mean_shortfall + 0.5 * r.std_shortfall)
        ax.bar(x2 + i * w - 1.5 * w, vals, w, label=strat_name, color=color, alpha=0.8)
    ax.set_xticks(x2)
    ax.set_xticklabels(vol_labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Risk-Adjusted Shortfall (bps)")
    ax.set_title("Risk-Adjusted by Volatility")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("volatility_deep_dive.png", dpi=150)
    print("Saved volatility_deep_dive.png")

    print("\nSensitivity analysis complete.")