import numpy as np
import torch

from environment import OrderExecutionEnv, EnvConfig
from price_simulation import PriceSimConfig
from market_impact import MarketImpactConfig
from DQN_Agent import DQNAgent, DQNConfig
from DDPG_Agent import DDPGAgent, DDPGConfig
from baseline import (
    TWAPStrategy, VWAPStrategy, AlmgrenChrissStrategy,
    evaluate_strategy, print_comparison_table, EvalResult,
)


def make_env(sigma=0.80, total_shares=25_000, spread_bps=8.0,
             temp_impact=0.15, perm_impact=0.02):
    price_cfg = PriceSimConfig(initial_price=100.0, mu=0.0, sigma=sigma,
                                n_steps=30, trading_minutes=30.0)
    impact_cfg = MarketImpactConfig(temp_impact_coeff=temp_impact, perm_impact_coeff=perm_impact,
                                     total_shares=total_shares, daily_volume=1_000_000, n_steps=30)
    env_config = EnvConfig(price_config=price_cfg, impact_config=impact_cfg,
                           spread_base_bps=spread_bps, n_actions=51)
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


def evaluate_all(env, dqn_agent, ddpg_agent, n_eval=500):
    twap, vwap, ac = make_baselines(env)
    results = []
    for strategy, name in [(twap, "TWAP"), (vwap, "VWAP"),
                           (ac, "Almgren-Chriss"),
                           (dqn_agent, "DQN"), (ddpg_agent, "DDPG")]:
        r = evaluate_strategy(env, strategy, name, n_episodes=n_eval, seed_offset=80000)
        results.append(r)
    return results


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("=" * 70)
    print("SENSITIVITY ANALYSIS — DQN vs DDPG Robustness")
    print("=" * 70)

    # Load both trained agents
    training_env = make_env()

    dqn_agent = DQNAgent(training_env.obs_dim, training_env.n_actions, DQNConfig())
    dqn_agent.load("dqn_order_execution.pt")
    dqn_agent.epsilon = 0.0

    ddpg_agent = DDPGAgent(training_env.obs_dim, training_env.n_actions, DDPGConfig())
    ddpg_agent.load("ddpg_order_execution.pt")

    n_eval = 500

    regimes = [
        ("Training Defaults", "sigma=0.80, shares=25k, spread=8bps, impact=0.15", {}),
        ("Low Volatility", "sigma=0.20 — calm market", {"sigma": 0.20}),
        ("Medium Volatility", "sigma=0.40 — moderate conditions", {"sigma": 0.40}),
        ("Extreme Volatility", "sigma=1.50 — crisis conditions", {"sigma": 1.50}),
        ("Small Order", "10,000 shares — low participation", {"total_shares": 10_000}),
        ("Large Order", "50,000 shares — heavy impact", {"total_shares": 50_000}),
        ("Tight Spread", "3 bps — very liquid", {"spread_bps": 3.0}),
        ("Wide Spread", "20 bps — illiquid", {"spread_bps": 20.0}),
        ("Low Impact", "temp=0.05 — easy to trade", {"temp_impact": 0.05, "perm_impact": 0.005}),
        ("High Impact", "temp=0.30 — expensive to trade", {"temp_impact": 0.30, "perm_impact": 0.04}),
    ]

    all_regime_results = []

    for regime_name, description, kwargs in regimes:
        print(f"\nEvaluating: {regime_name}...", end=" ", flush=True)
        env = make_env(**kwargs)
        results = evaluate_all(env, dqn_agent, ddpg_agent, n_eval=n_eval)
        all_regime_results.append((regime_name, description, results))
        print("done")

        print(f"\n{'─' * 70}")
        print(f"  REGIME: {regime_name}")
        print(f"  {description}")
        print(f"{'─' * 70}")
        print_comparison_table(results)
        print(f"\n  Risk-adjusted (mean + 0.5*std):")
        for r in results:
            ra = r.mean_shortfall + 0.5 * r.std_shortfall
            print(f"    {r.name:<20s} {ra:>8.2f} bps")

    # ── Summary table ──
    print("\n\n" + "=" * 120)
    print("SUMMARY — DQN vs DDPG vs Best Baseline")
    print("=" * 120)

    print(f"\n{'Regime':<22s} │ {'DQN Mean':>8s} {'DQN Std':>8s} {'DQN RA':>7s} │ "
          f"{'DDPG Mean':>9s} {'DDPG Std':>8s} {'DDPG RA':>7s} │ "
          f"{'BestBL RA':>9s} │ {'Winner':>6s}")
    print("─" * 120)

    summary_data = []
    dqn_wins = 0
    ddpg_wins = 0
    bl_wins = 0

    for regime_name, _, results in all_regime_results:
        dqn_r = [r for r in results if r.name == "DQN"][0]
        ddpg_r = [r for r in results if r.name == "DDPG"][0]
        baselines = [r for r in results if r.name not in ("DQN", "DDPG")]
        best_bl = min(baselines, key=lambda r: r.mean_shortfall + 0.5 * r.std_shortfall)

        dqn_ra = dqn_r.mean_shortfall + 0.5 * dqn_r.std_shortfall
        ddpg_ra = ddpg_r.mean_shortfall + 0.5 * ddpg_r.std_shortfall
        bl_ra = best_bl.mean_shortfall + 0.5 * best_bl.std_shortfall

        all_ra = {"DQN": dqn_ra, "DDPG": ddpg_ra, best_bl.name: bl_ra}
        winner = min(all_ra, key=all_ra.get)
        if winner == "DQN": dqn_wins += 1
        elif winner == "DDPG": ddpg_wins += 1
        else: bl_wins += 1

        summary_data.append({
            "regime": regime_name,
            "dqn_mean": dqn_r.mean_shortfall, "dqn_std": dqn_r.std_shortfall, "dqn_ra": dqn_ra,
            "ddpg_mean": ddpg_r.mean_shortfall, "ddpg_std": ddpg_r.std_shortfall, "ddpg_ra": ddpg_ra,
            "bl_ra": bl_ra, "bl_name": best_bl.name, "winner": winner,
        })

        print(f"{regime_name:<22s} │ {dqn_r.mean_shortfall:>8.2f} {dqn_r.std_shortfall:>8.2f} {dqn_ra:>7.2f} │ "
              f"{ddpg_r.mean_shortfall:>9.2f} {ddpg_r.std_shortfall:>8.2f} {ddpg_ra:>7.2f} │ "
              f"{bl_ra:>9.2f} │ {winner:>6s}")

    print(f"\nWins → DQN: {dqn_wins}  DDPG: {ddpg_wins}  Baseline: {bl_wins}")

    # ── Visualization ──
    print("\nGenerating plots...")

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    regime_names = [s["regime"] for s in summary_data]
    short_names = [n.replace("Training Defaults", "Default").replace("Volatility", "Vol")
                    .replace("Almgren-Chriss", "AC") for n in regime_names]
    x = np.arange(len(summary_data))
    width = 0.25

    # Plot 1: Mean shortfall
    ax = axes[0, 0]
    ax.bar(x - width, [s["dqn_mean"] for s in summary_data], width, label="DQN", color="tab:red", alpha=0.8)
    ax.bar(x, [s["ddpg_mean"] for s in summary_data], width, label="DDPG", color="tab:purple", alpha=0.8)
    ax.bar(x + width, [s["bl_ra"] for s in summary_data], width, label="Best BL (RA)", color="tab:green", alpha=0.5)
    ax.set_xticks(x); ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Mean Shortfall (bps)"); ax.set_title("Mean Shortfall by Regime")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis="y")

    # Plot 2: Std shortfall
    ax = axes[0, 1]
    ax.bar(x - width, [s["dqn_std"] for s in summary_data], width, label="DQN", color="tab:red", alpha=0.8)
    ax.bar(x, [s["ddpg_std"] for s in summary_data], width, label="DDPG", color="tab:purple", alpha=0.8)
    bl_stds = []
    for _, _, results in all_regime_results:
        baselines = [r for r in results if r.name not in ("DQN", "DDPG")]
        best_bl = min(baselines, key=lambda r: r.mean_shortfall + 0.5 * r.std_shortfall)
        bl_stds.append(best_bl.std_shortfall)
    ax.bar(x + width, bl_stds, width, label="Best BL", color="tab:green", alpha=0.5)
    ax.set_xticks(x); ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Std Shortfall (bps)"); ax.set_title("Shortfall Volatility by Regime")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis="y")

    # Plot 3: Risk-adjusted
    ax = axes[1, 0]
    ax.bar(x - width, [s["dqn_ra"] for s in summary_data], width, label="DQN", color="tab:red", alpha=0.8)
    ax.bar(x, [s["ddpg_ra"] for s in summary_data], width, label="DDPG", color="tab:purple", alpha=0.8)
    ax.bar(x + width, [s["bl_ra"] for s in summary_data], width, label="Best BL", color="tab:green", alpha=0.5)
    ax.set_xticks(x); ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Risk-Adjusted (bps)"); ax.set_title("Risk-Adjusted Shortfall by Regime")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis="y")

    # Plot 4: Winner by regime
    ax = axes[1, 1]
    winner_colors = []
    for s in summary_data:
        if s["winner"] == "DQN": winner_colors.append("tab:red")
        elif s["winner"] == "DDPG": winner_colors.append("tab:purple")
        else: winner_colors.append("tab:green")

    # Show DQN vs DDPG gap
    dqn_advantage = [s["ddpg_ra"] - s["dqn_ra"] for s in summary_data]
    bars = ax.bar(x, dqn_advantage, color=["tab:red" if d > 0 else "tab:purple" for d in dqn_advantage],
                  alpha=0.8, edgecolor="black")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("DDPG RA − DQN RA (bps)")
    ax.set_title("DQN vs DDPG Head-to-Head\n(Positive = DQN wins, Negative = DDPG wins)")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("sensitivity_dqn_vs_ddpg.png", dpi=150)
    print("Saved sensitivity_dqn_vs_ddpg.png")

    # ── Volatility deep dive with both agents ──
    print("Generating volatility deep dive...")

    vol_regimes = [r for r in all_regime_results if "Vol" in r[0] or "Default" in r[0]]

    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5))
    vol_labels = [r[0] for r in vol_regimes]
    strategies_list = ["TWAP", "VWAP", "Almgren-Chriss", "DQN", "DDPG"]
    colors_list = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]

    x2 = np.arange(len(vol_regimes))
    w = 0.15

    for panel_idx, (metric_name, metric_fn) in enumerate([
        ("Mean Shortfall (bps)", lambda r: r.mean_shortfall),
        ("Std Shortfall (bps)", lambda r: r.std_shortfall),
        ("Risk-Adjusted (bps)", lambda r: r.mean_shortfall + 0.5 * r.std_shortfall),
    ]):
        ax = axes2[panel_idx]
        for i, (sname, color) in enumerate(zip(strategies_list, colors_list)):
            vals = []
            for _, _, results in vol_regimes:
                r = [r for r in results if r.name == sname][0]
                vals.append(metric_fn(r))
            ax.bar(x2 + i * w - 2 * w, vals, w, label=sname, color=color, alpha=0.8)
        ax.set_xticks(x2)
        ax.set_xticklabels(vol_labels, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel(metric_name)
        ax.set_title(metric_name)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("volatility_dqn_vs_ddpg.png", dpi=150)
    print("Saved volatility_dqn_vs_ddpg.png")

    print("\nSensitivity analysis complete.")