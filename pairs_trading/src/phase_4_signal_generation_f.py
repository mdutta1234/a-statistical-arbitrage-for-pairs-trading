import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings('ignore')
os.makedirs('results/scaled/plots', exist_ok=True)

print("=" * 75)
print("PHASE 4: Z-SCORE SIGNAL GENERATION & IN-SAMPLE METRICS")
print("=" * 75)

try:
    valid_pairs = pd.read_csv('results/scaled/phase_2_valid_pairs.csv')
    model_prefs = pd.read_csv('results/scaled/phase_3_model_comparison.csv')
    prices = pd.read_csv('results/scaled/raw_prices.csv', index_col=0, parse_dates=True)
except FileNotFoundError:
    print("Error: Missing CSV files from Phase 2 or 3.")
    exit()

merged_data = pd.merge(valid_pairs[['pair', 'ticker_a', 'ticker_b', 'half_life_days']], 
                       model_prefs[['pair', 'static_beta', 'preferred_model']], 
                       on='pair')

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

def generate_signals_and_stats(spread_series, half_life, pair_name):
    window = 20
    rolling_mean = pd.Series(spread_series).rolling(window).mean().values
    rolling_std = pd.Series(spread_series).rolling(window).std().values
    zscore = (spread_series - rolling_mean) / rolling_std
    
    position = 0
    days_in_trade = 0
    min_holding_period = max(5, int(0.25 * half_life))  
    time_stop_limit = int(1.5 * half_life)
    
    trade_pnls = []
    holding_periods = []
    cumulative_pnl = [0]
    current_trade_pnl = 0
    
    for i in range(1, len(spread_series)):
        z = zscore[i]
        daily_pnl = 0
        
        if pd.isna(z):
            cumulative_pnl.append(0)
            continue
            
        if position != 0:
            daily_pnl = (spread_series[i] - spread_series[i-1]) * position
            current_trade_pnl += daily_pnl
            days_in_trade += 1
            
        if position != 0:
            exit_triggered = False
            
            if (position == 1 and z < -3.0) or (position == 1 and z > 3.0) or (days_in_trade > time_stop_limit):
                exit_triggered = True
            elif days_in_trade >= min_holding_period:
                if (position == 1 and z >= 0) or (position == -1 and z <= 0):
                    exit_triggered = True
                
            if exit_triggered:
                trade_pnls.append(current_trade_pnl)
                holding_periods.append(days_in_trade)
                position = 0
                days_in_trade = 0
                current_trade_pnl = 0
                
        if position == 0:
            if z < -2.0:
                position = 1  
            elif z > 2.0:
                position = -1 
                
        cumulative_pnl.append(cumulative_pnl[-1] + daily_pnl)
        
    trades_count = len(trade_pnls)
    if trades_count > 0:
        win_rate = (sum(1 for pnl in trade_pnls if pnl > 0) / trades_count) * 100
        avg_profit = np.mean(trade_pnls)
        avg_hold = np.mean(holding_periods)
    else:
        win_rate = avg_profit = avg_hold = 0.0
        
    stats = {
        'total_trades': trades_count,
        'win_rate_pct': win_rate,
        'avg_profit_per_trade': avg_profit,
        'avg_holding_days': avg_hold,
        'final_gross_pnl': cumulative_pnl[-1]
    }
    
    return cumulative_pnl, zscore, stats

results = []
plot_data = None
best_pnl = -np.inf

print("Processing strict entry/exit signals for all validated pairs...\n")

for idx, row in merged_data.iterrows():
    t_a, t_b = row['ticker_a'], row['ticker_b']
    pair_name = row['pair']
    model = row['preferred_model']
    static_beta = row['static_beta']
    hl = row['half_life_days']
    
    pair_data = prices[[t_a, t_b]].dropna()
    a = np.log(pair_data[t_a].values)
    b = np.log(pair_data[t_b].values)
    dates = pair_data.index
    
    if model == 'Kalman':
        kf = OneStepAheadKalmanFilter(initial_state=static_beta)
        dynamic_betas = np.array([kf.update(a[i], b[i]) for i in range(len(a))])
        spread = b - dynamic_betas * a
    else:
        spread = b - static_beta * a
        
    cum_pnl, z_series, stats = generate_signals_and_stats(spread, hl, pair_name)
    
    results.append({
        'pair': pair_name,
        'model_used': model,
        'total_trades': stats['total_trades'],
        'win_rate_%': f"{stats['win_rate_pct']:.1f}%",
        'avg_hold_days': f"{stats['avg_holding_days']:.1f}",
        'avg_pnl_per_trade': f"{stats['avg_profit_per_trade']:.4f}",
        'total_gross_pnl': f"{stats['final_gross_pnl']:.4f}"
    })
    
    if stats['final_gross_pnl'] > best_pnl:
        best_pnl = stats['final_gross_pnl']
        plot_data = {
            'pair': pair_name, 'dates': dates, 'spread': spread,
            'zscore': z_series, 'cum_pnl': cum_pnl, 'model': model,
            'time_limit': int(1.5 * hl)
        }

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
results_df.to_csv('results/scaled/phase_4_signal_stats.csv', index=False)
print("\n✓ In-sample signal statistics saved to results/scaled/phase_4_signal_stats.csv")

if plot_data:
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    fig.suptitle(f"Phase 4: Trading Signals & Equity Curve ({plot_data['pair']} | {plot_data['model']})", fontsize=16, fontweight='bold')
    
    axes[0].plot(plot_data['dates'], plot_data['spread'], color='black', linewidth=1)
    axes[0].axhline(np.nanmean(plot_data['spread']), color='blue', linestyle='--')
    axes[0].set_title('Normalized Spread', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(plot_data['dates'], plot_data['zscore'], color='gray', linewidth=1)
    axes[1].axhline(0, color='black', linestyle='-', alpha=0.5)
    axes[1].axhline(2.0, color='green', linestyle='--', label='Short Entry ($Z > +2$)')
    axes[1].axhline(-2.0, color='blue', linestyle='--', label='Long Entry ($Z < -2$)')
    axes[1].axhline(3.0, color='red', linestyle=':', label='Loss Cut ($Z > +3$)')
    axes[1].axhline(-3.0, color='red', linestyle=':')
    axes[1].set_title('Z-Score Signal State Machine', fontweight='bold')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(plot_data['dates'], plot_data['cum_pnl'], color='purple', linewidth=2)
    axes[2].set_title(f"Cumulative Gross PnL (Time-Stop: {plot_data['time_limit']} days)", fontweight='bold')
    axes[2].set_xlabel('Date')
    axes[2].set_ylabel('Spread Units')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    output_path = 'results/scaled/plots/phase_4_signals.png'
    plt.savefig(output_path, dpi=300)
    print(f"✓ Visualizations saved to {output_path}")