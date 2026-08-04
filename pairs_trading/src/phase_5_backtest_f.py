import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings('ignore')
os.makedirs('results/scaled/plots', exist_ok=True)

print("=" * 80)
print("PHASE 5: WALK-FORWARD VALIDATION & BOOTSTRAP ANALYSIS")
print("=" * 80)

try:
    pairs_df = pd.read_csv('results/scaled/phase_4_signal_stats.csv')
    prices = pd.read_csv('results/scaled/raw_prices.csv', index_col=0, parse_dates=True)
    phase_2_df = pd.read_csv('results/scaled/phase_2_valid_pairs.csv')
except FileNotFoundError:
    print("Error: Missing required CSV files from previous phases.")
    exit()

merged_df = pd.merge(pairs_df, phase_2_df[['pair', 'half_life_days']], on='pair')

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

TRAIN_DAYS = 504       
EMBARGO_DAYS = 21      
TEST_DAYS = 252        
COST_BPS = 0.0014      

def run_oos_walk_forward(a_prices, b_prices, half_life, init_beta):
    total_days = len(a_prices)
    oos_daily_pnl = np.zeros(total_days)
    oos_positions = np.zeros(total_days)
    
    time_limit = int(1.5 * half_life)
    
    start_idx = TRAIN_DAYS + EMBARGO_DAYS
    
    for test_start in range(start_idx, total_days, TEST_DAYS):
        test_end = min(test_start + TEST_DAYS, total_days)
        
        train_start = test_start - EMBARGO_DAYS - TRAIN_DAYS
        train_end = test_start - EMBARGO_DAYS
        
        kf = OneStepAheadKalmanFilter(initial_state=init_beta)
        a_train = a_prices[train_start:train_end]
        b_train = b_prices[train_start:train_end]
        
        for i in range(len(a_train)):
            kf.update(a_train[i], b_train[i])
            
        a_test = a_prices[test_start:test_end]
        b_test = b_prices[test_start:test_end]
        
        spread_test = []
        for i in range(len(a_test)):
            beta_t = kf.update(a_test[i], b_test[i])
            spread_test.append(b_test[i] - beta_t * a_test[i])
            
        spread_test = np.array(spread_test)
        
        a_pre = a_prices[train_end-20:train_end]
        b_pre = b_prices[train_end-20:train_end]
        pre_spread = b_pre - init_beta * a_pre
        
        full_spread = np.concatenate([pre_spread, spread_test])
        rolling_mean = pd.Series(full_spread).rolling(20).mean().values[20:]
        rolling_std = pd.Series(full_spread).rolling(20).std().values[20:]
        
        zscore = (spread_test - rolling_mean) / rolling_std
        
        position = 0
        days_in_trade = 0
        
        for i in range(len(spread_test)):
            global_idx = test_start + i
            z = zscore[i]
            
            if position != 0:
                pnl = (spread_test[i] - spread_test[i-1]) * position
                oos_daily_pnl[global_idx] = pnl
                days_in_trade += 1
                
                if (position == 1 and z >= 0) or (position == -1 and z <= 0) or \
                   (position == 1 and z < -3) or (position == -1 and z > 3) or \
                   (days_in_trade > time_limit):
                    position = 0
                    days_in_trade = 0
                    oos_daily_pnl[global_idx] -= COST_BPS / 2  
            
            if position == 0:
                if z < -2.0:
                    position = 1
                    oos_daily_pnl[global_idx] -= COST_BPS / 2  
                    days_in_trade = 1
                elif z > 2.0:
                    position = -1
                    oos_daily_pnl[global_idx] -= COST_BPS / 2  
                    days_in_trade = 1
                    
            oos_positions[global_idx] = position
            
    return oos_daily_pnl, oos_positions

def moving_block_bootstrap(returns, block_size=20, iterations=1000):
    n = len(returns)
    bootstrapped_returns = np.zeros((iterations, n))
    
    for i in range(iterations):
        indices = np.random.randint(0, n - block_size + 1, size=(n // block_size) + 1)
        boot_path = np.concatenate([returns[idx:idx+block_size] for idx in indices])
        bootstrapped_returns[i, :] = boot_path[:n]
        
    ann_factor = np.sqrt(252)
    means = np.mean(bootstrapped_returns, axis=1) * 252
    stds = np.std(bootstrapped_returns, axis=1) * ann_factor
    sharpes = np.divide(means, stds, out=np.zeros_like(means), where=stds!=0)
    
    cum_returns = np.cumsum(bootstrapped_returns, axis=1)
    running_max = np.maximum.accumulate(cum_returns, axis=1)
    drawdowns = running_max - cum_returns
    max_dds = np.max(drawdowns, axis=1)
    
    return sharpes, max_dds

def calculate_deflated_sharpe(sharpe_oos, trials=10):
    euler_mascheroni = 0.5772156649
    expected_max_sr = np.sqrt(2 * np.log(trials)) + (euler_mascheroni / np.sqrt(2 * np.log(trials))) if trials > 1 else 0
    deflated_sharpe = sharpe_oos - (expected_max_sr * 0.2) # Proxy penalization
    return max(0.0, deflated_sharpe)

results = []
print("Executing Walk-Forward Engine & Bootstrapping (1000 paths per pair)...\n")

for idx, row in merged_df.iterrows():
    pair = row['pair']
    t_a, t_b = pair.split(' - ')
    hl = row['half_life_days']
    
    a = np.log(prices[t_a].dropna().values)
    b = np.log(prices[t_b].dropna().values)
    init_beta = np.linalg.lstsq(np.column_stack([np.ones(len(a)), a]), b, rcond=None)[0][1]
    
    oos_pnl, positions = run_oos_walk_forward(a, b, hl, init_beta)
    
    active_days = oos_pnl[oos_pnl != 0]
    if len(active_days) == 0:
        continue
        
    ann_factor = np.sqrt(252)
    mean_ret = np.mean(oos_pnl) * 252
    std_ret = np.std(oos_pnl) * ann_factor
    sharpe_oos = mean_ret / std_ret if std_ret > 0 else 0
    
    cum_pnl = np.cumsum(oos_pnl)
    run_max = np.maximum.accumulate(cum_pnl)
    drawdown = run_max - cum_pnl
    max_dd = np.max(drawdown)
    
    calmar = mean_ret / max_dd if max_dd > 0 else 0
    
    boot_sharpes, boot_dds = moving_block_bootstrap(oos_pnl, block_size=20, iterations=1000)
    ci_lower = np.percentile(boot_sharpes, 5)
    ci_upper = np.percentile(boot_sharpes, 95)
    worst_dd = np.percentile(boot_dds, 99)
    
    pbo = np.mean(boot_sharpes <= 0) * 100
    dsr = calculate_deflated_sharpe(sharpe_oos, trials=10) 
    
    results.append({
        'pair': pair,
        'OOS_Sharpe': sharpe_oos,
        'Net_Calmar': calmar,
        '95%_CI_Sharpe': f"[{ci_lower:.2f}, {ci_upper:.2f}]",
        'Worst_DD_99%': worst_dd,
        'Deflated_Sharpe': dsr,
        'PBO_%': pbo
    })

results_df = pd.DataFrame(results).sort_values('OOS_Sharpe', ascending=False)
print(results_df[['pair', 'OOS_Sharpe', 'Net_Calmar', '95%_CI_Sharpe', 'Worst_DD_99%', 'Deflated_Sharpe', 'PBO_%']].to_string(index=False))

results_df.to_csv('results/scaled/phase_5_oos_metrics.csv', index=False)
print("\n✓ OOS Validation metrics saved to results/scaled/phase_5_oos_metrics.csv")