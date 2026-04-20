# Deep Reinforcement Learning for Optimal Order Execution
 
Trained DQN and DDPG agents to execute large stock orders across a 30-minute trading window while minimizing market impact and timing risk. Both agents outperform standard execution benchmarks (TWAP, VWAP, Almgren-Chriss) across 10 different market conditions. 
 
| Strategy | Mean Shortfall (bps) | Std (bps) | Risk-Adjusted |
|---|---|---|---|
| TWAP | 20.55 | 76.58 | 58.84 |
| VWAP | 21.07 | 74.51 | 58.32 |
| Almgren-Chriss | 26.73 | 35.73 | 44.60 |
| **DQN** | **3.66** | **30.09** | **18.70** |
| **DDPG** | **-12.66** | **59.84** | **17.26** |
 
![Results](ddpg_vs_all.png)