import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress
from statsmodels.tsa.stattools import adfuller
import os
import warnings

warnings.filterwarnings('ignore')
os.makedirs('results/plots', exist_ok=True)

print("=" * 60)
print("PHASE 1: THE SPURIOUS REGRESSION TRAP")
print("=" * 60)

np.random.seed(42)
n_walks = 10000
n_days = 1000

print(f"Generating {n_walks} pairs of random walks (Length: {n_days} days)...")
increments = np.random.normal(0, 1, (n_days, n_walks * 2))
walks = np.cumsum(increments, axis=0)

significant_count = 0
spurious_pairs = []

print("Running OLS regression on all 10,000 pairs...")
for i in range(n_walks):
    x = walks[:, i * 2]
    y = walks[:, i * 2 + 1]
    
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    r_squared = r_value ** 2
    
    if p_value < 0.05:
        significant_count += 1
        spurious_pairs.append({
            'id': i,
            'x': x,
            'y': y,
            'slope': slope,
            'intercept': intercept,
            'r2': r_squared,
            'p_value': p_value
        })

type_1_error_rate = (significant_count / n_walks) * 100

print("\n--- SIMULATION RESULTS ---")
print(f"True Relationship:            0.0 (Independent Random Walks)")
print(f"Pairs showing 'Significance': {significant_count} out of {n_walks}")
print(f"Type I Error Rate:            {type_1_error_rate:.1f}% (Expected 5% for stationary data)")
print("Conclusion: Standard OLS completely breaks down on non-stationary price data.\n")


spurious_pairs.sort(key=lambda item: item['r2'], reverse=True)
worst_pair = spurious_pairs[0]

x_fake = worst_pair['x']
y_fake = worst_pair['y']
slope_fake = worst_pair['slope']
intercept_fake = worst_pair['intercept']
r2_fake = worst_pair['r2']

spread_fake = y_fake - (intercept_fake + slope_fake * x_fake)

adf_stat, adf_p, _, _, _, _ = adfuller(spread_fake)

print("--- DEEP DIVE: THE 'BEST' FAKE PAIR ---")
print(f"Fake Pair R-Squared: {r2_fake:.4f}")
print(f"Fake Pair p-value:   {worst_pair['p_value']:.4e}")
print(f"Spread ADF p-value:  {adf_p:.4f} (> 0.05 means NON-STATIONARY)")


spread_series = pd.Series(spread_fake)
rolling_mean = spread_series.rolling(20).mean()
rolling_std = spread_series.rolling(20).std()
z_score = (spread_series - rolling_mean) / rolling_std

position = 0
cumulative_pnl = [0]

for i in range(1, len(z_score)):
    z = z_score.iloc[i]
    pnl_change = 0
    
    if position != 0:
        pnl_change = (spread_fake[i] - spread_fake[i-1]) * position
        
    if pd.isna(z):
        cumulative_pnl.append(cumulative_pnl[-1])
        continue
        
    if position == 0 and abs(z) > 2.0:
        position = 1 if z < -2.0 else -1
    
    elif position != 0:
        if (position == 1 and z >= 0) or (position == -1 and z <= 0):
            position = 0
            
    cumulative_pnl.append(cumulative_pnl[-1] + pnl_change)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Phase 1: The Spurious Regression Trap', fontsize=16, fontweight='bold')

axes[0, 0].plot(x_fake, label='Random Walk A', color='blue')
axes[0, 0].plot(y_fake, label='Random Walk B', color='orange')
axes[0, 0].set_title('Independent Random Walks (Visually Correlated)', fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].scatter(x_fake, y_fake, alpha=0.3, color='gray')
axes[0, 1].plot(x_fake, intercept_fake + slope_fake * x_fake, color='red', linewidth=2, label=f'OLS Fit (R² = {r2_fake:.2f})')
axes[0, 1].set_title('Impressive Scatter Plot (Fake Correlation)', fontweight='bold')
axes[0, 1].set_xlabel('Walk A')
axes[0, 1].set_ylabel('Walk B')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].plot(spread_fake, color='purple')
axes[1, 0].set_title(f'Spread / Residuals (ADF p-value: {adf_p:.4f})', fontweight='bold')
axes[1, 0].axhline(0, color='black', linestyle='--')
axes[1, 0].text(0.05, 0.95, 'NON-STATIONARY (Wanders endlessly)', transform=axes[1, 0].transAxes, verticalalignment='top', color='red', fontweight='bold')
axes[1, 0].grid(True, alpha=0.3)

axes[1, 1].plot(cumulative_pnl, color='darkred', linewidth=2)
axes[1, 1].set_title('Trading the Fake Correlation (Z-Score Strategy)', fontweight='bold')
axes[1, 1].set_ylabel('Cumulative PnL')
axes[1, 1].set_xlabel('Days')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
output_path = 'results/plots/phase_1_spurious_trap.png'
plt.savefig(output_path, dpi=300)
print(f"\n✓ Visualizations saved to: {output_path}")