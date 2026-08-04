import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings('ignore')
os.makedirs('results/scaled/plots', exist_ok=True)

print("=" * 70)
print("PHASE 3: STATIC OLS VS DYNAMIC KALMAN HEDGING")
print("=" * 70)

try:
    valid_pairs = pd.read_csv('results/scaled/phase_2_valid_pairs.csv')
    prices = pd.read_csv('results/scaled/raw_prices.csv', index_col=0, parse_dates=True)
except FileNotFoundError:
    print("Error: Run Phase 2 first to generate fdr_filtered_pairs.csv and raw_prices.csv")
    exit()

if valid_pairs.empty:
    print("No valid pairs to process.")
    exit()

class OneStepAheadKalmanFilter:
    def __init__(self, initial_state, Q=1e-5, R=1e-3):
        self.x_hat = initial_state 
        self.P = 2.0  
        self.Q = Q    
        self.R = R    
        
        self.A = 1.0  
        self.B = 1.0  

    def update(self, C, y):
        S = (C * self.P * C) + self.R
        S_inv = 1.0 / S if S != 0 else 0
        
        Del = self.A * self.P * C * S_inv        
        A_cl = self.A - (Del * C)
        x_next = (A_cl * self.x_hat) + (Del * y)
        
        P_next = (A_cl * self.P * A_cl) + (self.B * self.Q * self.B)
        
        self.x_hat = x_next
        self.P = P_next
        
        return self.x_hat

def simple_zscore_backtest(spread_series):
    rolling_mean = pd.Series(spread_series).rolling(20).mean().values
    rolling_std = pd.Series(spread_series).rolling(20).std().values
    zscore = (spread_series - rolling_mean) / rolling_std
    
    position = 0
    cumulative_pnl = 0
    trades = 0
    
    for i in range(1, len(spread_series)):
        z = zscore[i]
        if pd.isna(z): continue
            
        if position != 0:
            cumulative_pnl += (spread_series[i] - spread_series[i-1]) * position
            
        if position == 0 and abs(z) > 2.0:
            position = 1 if z < -2.0 else -1
            trades += 1
        elif position != 0:
            if (position == 1 and z >= 0) or (position == -1 and z <= 0):
                position = 0
                
    return cumulative_pnl, trades

results = []
plot_data = {}

print(f"Modeling hedge ratios for {len(valid_pairs)} pairs...\n")

for idx, row in valid_pairs.iterrows():
    t_a = row['ticker_a']
    t_b = row['ticker_b']
    
    pair_data = prices[[t_a, t_b]].dropna()
    a = np.log(pair_data[t_a].values)
    b = np.log(pair_data[t_b].values)
    dates = pair_data.index
    
    X = sm.add_constant(a)
    ols_model = sm.OLS(b, X).fit()
    static_beta = ols_model.params[1]
    ci_lower, ci_upper = ols_model.conf_int()[1]
    
    spread_static = b - static_beta * a
    static_pnl, static_trades = simple_zscore_backtest(spread_static)
    
    kf = OneStepAheadKalmanFilter(initial_state=static_beta)
    dynamic_betas = np.array([kf.update(a[i], b[i]) for i in range(len(a))])
    spread_dynamic = b - dynamic_betas * a
    dynamic_pnl, dynamic_trades = simple_zscore_backtest(spread_dynamic)
    
    winner = "Kalman" if dynamic_pnl > static_pnl else "OLS"
    
    results.append({
        'pair': f"{t_a} - {t_b}",
        'static_beta': static_beta,
        'beta_95_CI': f"[{ci_lower:.3f}, {ci_upper:.3f}]",
        'static_gross_pnl': static_pnl,
        'kalman_gross_pnl': dynamic_pnl,
        'static_trades': static_trades,
        'kalman_trades': dynamic_trades,
        'preferred_model': winner
    })
    
    if idx == 0:
        plot_data = {
            'pair': f"{t_a} - {t_b}", 'dates': dates, 'spread_static': spread_static, 
            'spread_dynamic': spread_dynamic, 'dynamic_betas': dynamic_betas, 'static_beta': static_beta
        }

results_df = pd.DataFrame(results)
print(results_df[['pair', 'static_beta', 'beta_95_CI', 'static_gross_pnl', 'kalman_gross_pnl', 'preferred_model']].to_string(index=False))

results_df.to_csv('results/scaled/phase_3_model_comparison.csv', index=False)
print("\n✓ Model comparisons saved to results/scaled/phase_3_model_comparison.csv")

if plot_data:
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    fig.suptitle(f"Phase 3: Model Relationship for {plot_data['pair']}", fontsize=16, fontweight='bold')
    
    axes[0].plot(plot_data['dates'], plot_data['dynamic_betas'], label='Dynamic $\\beta_t$ (Kalman)', color='blue')
    axes[0].axhline(plot_data['static_beta'], color='red', linestyle='--', label='Static $\\beta$ (OLS)')
    axes[0].set_title('Hedge Ratio Evolution', fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(plot_data['dates'], plot_data['spread_static'], color='darkred', linewidth=1)
    axes[1].axhline(np.mean(plot_data['spread_static']), color='black', linestyle='--')
    axes[1].set_title('Static Spread (OLS)', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(plot_data['dates'], plot_data['spread_dynamic'], color='darkblue', linewidth=1)
    axes[2].axhline(np.mean(plot_data['spread_dynamic']), color='black', linestyle='--')
    axes[2].set_title('Dynamic Spread (Kalman)', fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    output_path = 'results/scaled/plots/phase_3_hedge_models.png'
    plt.savefig(output_path, dpi=300)
    print(f"✓ Visualizations saved to {output_path}")