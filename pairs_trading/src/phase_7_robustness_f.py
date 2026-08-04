import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings('ignore')
os.makedirs('results/scaled/plots', exist_ok=True)

print("=" * 85)
print("PHASE 7: SCALED ROBUSTNESS & SENSITIVITY ANALYSIS")
print("=" * 85)

try:
    valid_pairs = pd.read_csv('results/scaled/phase_2_valid_pairs.csv')
    prices = pd.read_csv('results/scaled/raw_prices.csv', index_col=0, parse_dates=True)
    p5_metrics = pd.read_csv('results/scaled/phase_5_oos_metrics.csv')
except FileNotFoundError:
    print("Error: Required CSV files from earlier phases not found.")
    exit()

top_pair_row = p5_metrics.sort_values('OOS_Sharpe', ascending=False).iloc[0]
pair_name = top_pair_row['pair']
ticker_a, ticker_b = pair_name.split(' - ')
pair_info = valid_pairs[valid_pairs['pair'] == pair_name].iloc[0]
beta = pair_info['beta']

print(f"Conducting Deep-Dive Sensitivity & Regime Analysis for Top Pair: {pair_name}")

pair_data = prices[[ticker_a, ticker_b]].dropna()
a = np.log(pair_data[ticker_a].values)
b = np.log(pair_data[ticker_b].values)
spread = b - beta * a
dates = pair_data.index

thresholds = [1.5, 2.0, 2.5, 3.0]
sensitivity_results = []

window = 20
rolling_mean = pd.Series(spread).rolling(window=window).mean()
rolling_std = pd.Series(spread).rolling(window=window).std()
zscore = (spread - rolling_mean) / rolling_std

for thresh in thresholds:
    position = 0
    trades = 0
    cumulative_pnl = 0
    entry_price = 0
    
    for i in range(len(spread)):
        z = zscore.iloc[i]
        if pd.isna(z): continue
            
        if position == 0 and abs(z) > thresh:
            position = 1 if z < -thresh else -1
            entry_price = spread[i]
        elif position != 0:
            if (position == 1 and z >= 0) or (position == -1 and z <= 0):
                cumulative_pnl += (spread[i] - entry_price) * position
                trades += 1
                position = 0
                
    avg_pnl_per_trade = cumulative_pnl / trades if trades > 0 else 0
    sensitivity_results.append({
        'Threshold': thresh,
        'Total Trades': trades,
        'Gross PnL (Spread Units)': cumulative_pnl,
        'Avg PnL per Trade': avg_pnl_per_trade
    })

sens_df = pd.DataFrame(sensitivity_results)
print("\n--- SENSITIVITY TO Z-SCORE THRESHOLD (Top Pair) ---")
print(sens_df.to_string(index=False))

mid_point = len(spread) // 2
period_1 = spread[:mid_point]
period_2 = spread[mid_point:]

vol_1 = np.std(period_1)
vol_2 = np.std(period_2)

print("\n--- TIME REGIME ROBUSTNESS ---")
print(f"Regime 1 (First Half) Spread Volatility: {vol_1:.4f}")
print(f"Regime 2 (Second Half) Spread Volatility: {vol_2:.4f}")
if abs(vol_1 - vol_2) < (vol_1 * 0.5):
    print("✓ Strategy spread behavior is relatively stable across distinct macroeconomic regimes.")
else:
    print("⚠ Spread behavior shifts between halves.")

portfolio_regime_results = []
for idx, row in p5_metrics.iterrows():
    p = row['pair']
    t_a, t_b = p.split(' - ')
    p_data = prices[[t_a, t_b]].dropna()
    p_beta = valid_pairs.loc[valid_pairs['pair'] == p, 'beta'].values[0]
    p_spread = np.log(p_data[t_b].values) - p_beta * np.log(p_data[t_a].values)
    
    mid = len(p_spread) // 2
    portfolio_regime_results.append({
        'pair': p,
        'Vol_Period_1': np.std(p_spread[:mid]),
        'Vol_Period_2': np.std(p_spread[mid:])
    })

port_reg_df = pd.DataFrame(portfolio_regime_results)
print("\n--- PORTFOLIO REGIME STABILITY SUMMARY ---")
print(f"Median Volatility (Period 1): {port_reg_df['Vol_Period_1'].median():.4f}")
print(f"Median Volatility (Period 2): {port_reg_df['Vol_Period_2'].median():.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f"Phase 7 Robustness & Sensitivity: {pair_name}", fontsize=14, fontweight='bold')

ax1 = axes[0]
ax2 = ax1.twinx()
ax1.bar(sens_df['Threshold'].astype(str), sens_df['Total Trades'], color='steelblue', alpha=0.7, label='Total Trades')
ax2.plot(sens_df['Threshold'].astype(str), sens_df['Avg PnL per Trade'], color='darkred', marker='o', linewidth=2, label='Avg PnL / Trade')

ax1.set_xlabel('Z-Score Entry Threshold')
ax1.set_ylabel('Number of Trades', color='steelblue')
ax2.set_ylabel('Average Profit per Trade', color='darkred')
ax1.set_title('Sensitivity: Trade Frequency vs. Profitability', fontweight='bold')
ax1.grid(True, alpha=0.3)

axes[1].boxplot([period_1, period_2], tick_labels=['Period 1 (Stable)', 'Period 2 (Volatile)'], patch_artist=True, boxprops=dict(facecolor='lightblue', color='black'))
axes[1].set_ylabel('Spread Value')
axes[1].set_title('Spread Stability Across Market Regimes', fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
output_path = 'results/scaled/plots/phase_7_robustness.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\n✓ Scaled visualization saved successfully to: {output_path}")

sens_df.to_csv('results/scaled/phase_7_sensitivity.csv', index=False)
port_reg_df.to_csv('results/scaled/phase_7_regimes.csv', index=False)
print("✓ Saved phase 7 metrics to results/scaled/")