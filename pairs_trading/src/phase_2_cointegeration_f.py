import pandas as pd
import numpy as np
import yfinance as yf
from statsmodels.tsa.stattools import adfuller, kpss
from itertools import combinations
import os
import warnings

warnings.filterwarnings('ignore')
os.makedirs('results/scaled', exist_ok=True)

print("=" * 70)
print("PHASE 2: COINTEGRATION SCREENING (SCALED UNIVERSE)")
print("=" * 70)

SECTOR_UNIVERSE = {
    'US_Semiconductors': ['NVDA', 'AMD', 'INTC', 'AVGO', 'QCOM', 'TXN', 'MU', 'AMAT', 'LRCX', 'KLAC', 'TSM', 'ARM'],
    'US_Software_Cloud': ['MSFT', 'AAPL', 'GOOGL', 'AMZN', 'META', 'ADBE', 'CRM', 'ORCL', 'CSCO', 'NOW', 'INTU', 'PANW', 'SNOW', 'PLTR', 'PATH'],
    'US_Banking_Finance': ['JPM', 'BAC', 'GS', 'MS', 'WFC', 'C', 'BLK', 'AXP', 'SCHW', 'PYPL', 'V', 'MA'],
    'US_Energy_Oil': ['XOM', 'CVX', 'COP', 'SLB', 'EOG', 'MPC', 'PSX', 'VLO', 'OXY', 'HAL'],
    'Indian_IT': ['TCS.NS', 'INFY.NS', 'WIPRO.NS', 'HCLTECH.NS', 'TECHM.NS', 'LTIM.NS', 'PERSISTENT.NS', 'COFORGE.NS'],
    'Indian_Banking': ['HDFCBANK.NS', 'ICICIBANK.NS', 'SBIN.NS', 'AXISBANK.NS', 'KOTAKBANK.NS', 'INDUSINDBK.NS', 'BANKBARODA.NS', 'PNB.NS']
}

ALL_TICKERS = list(set([ticker for group in SECTOR_UNIVERSE.values() for ticker in group]))

print(f"Downloading 10 years of daily price data for {len(ALL_TICKERS)} tickers...")
raw_data = yf.download(ALL_TICKERS, start='2013-01-01', end='2023-12-31', progress=False)

price_dict = {}
for col in raw_data.columns:
    if isinstance(col, tuple):
        if 'Adj Close' in col or 'Close' in col:
            ticker = col[1] if col[0] in ['Adj Close', 'Close'] else col[0]
            if ticker not in price_dict or 'Adj Close' in col:
                price_dict[ticker] = raw_data[col]
    elif isinstance(col, str) and col in ALL_TICKERS:
        price_dict[col] = raw_data[col]

prices = pd.DataFrame(price_dict)
prices.columns = [str(c).strip() for c in prices.columns]
prices = prices.ffill()

candidate_pairs = []
for sector, tickers in SECTOR_UNIVERSE.items():
    valid_tickers = [t for t in tickers if t in prices.columns]
    for pair in combinations(valid_tickers, 2):
        candidate_pairs.append((pair[0], pair[1], sector))

tech_combined = [t for t in (SECTOR_UNIVERSE['US_Semiconductors'] + SECTOR_UNIVERSE['US_Software_Cloud']) if t in prices.columns]
for pair in combinations(tech_combined, 2):
    if (pair[0], pair[1], 'US_Software_Cloud') not in candidate_pairs and (pair[0], pair[1], 'US_Semiconductors') not in candidate_pairs:
        candidate_pairs.append((pair[0], pair[1], 'US_Tech_Cluster'))

print(f"Testing {len(candidate_pairs)} candidate pairs for cointegration...\n")

def engle_granger_test(series_a, series_b):
    X = np.column_stack([np.ones(len(series_a)), series_a])
    beta = np.linalg.lstsq(X, series_b, rcond=None)[0]
    residuals = series_b - (beta[0] + beta[1] * series_a)
    adf_pval = adfuller(residuals, autolag='AIC')[1]
    return beta[1], residuals, adf_pval

def hurst_exponent(series, lags=range(10, 100)):
    tau = [np.sqrt(np.mean(np.subtract(series[lag:], series[:-lag])**2)) for lag in lags]
    poly = np.polyfit(np.log(lags), np.log(tau), 1)
    return poly[0] 

def half_life(residuals):
    X = residuals[:-1].reshape(-1, 1)
    y = np.diff(residuals) 
    lambda_val = np.linalg.lstsq(X, y, rcond=None)[0][0]
    if lambda_val >= 0:
        return np.inf
    return np.log(0.5) / np.log(1 + lambda_val)

results = []
for ticker_a, ticker_b, sector in candidate_pairs:
    pair_data = prices[[ticker_a, ticker_b]].dropna()
    if len(pair_data) < 2000: continue
        
    a = np.log(pair_data[ticker_a].values)
    b = np.log(pair_data[ticker_b].values)
    
    try:
        beta, residuals, adf_pval = engle_granger_test(a, b)
        h = hurst_exponent(residuals)
        hl = half_life(residuals)
        
        results.append({
            'pair': f"{ticker_a} - {ticker_b}", 'ticker_a': ticker_a, 'ticker_b': ticker_b,
            'sector': sector, 'beta': beta, 'adf_pval': adf_pval, 'hurst': h, 'half_life_days': hl
        })
    except: pass

results_df = pd.DataFrame(results)

m = len(results_df)
Q = 0.10 
sorted_df = results_df.sort_values('adf_pval').reset_index(drop=True)
sorted_df['bh_crit'] = ((sorted_df.index + 1) / m) * Q
passing_bh = sorted_df[sorted_df['adf_pval'] <= sorted_df['bh_crit']]
bh_threshold = passing_bh['adf_pval'].max() if not passing_bh.empty else -1

results_df['adf_fdr_corrected'] = results_df['adf_pval'] <= bh_threshold

valid_pairs = results_df[
    (results_df['adf_fdr_corrected'] == True) & 
    (results_df['hurst'] < 0.55) & 
    (results_df['half_life_days'] >= 10) & 
    (results_df['half_life_days'] < 252)
]

print("--- BENJAMINI-HOCHBERG FDR RESULTS ---")
print(f"Total Pairs Tested:           {m}")
print(f"Uncorrected (p < 0.05) Pairs: {(results_df['adf_pval'] < 0.05).sum()}")
print(f"FDR Critical Threshold:       {bh_threshold:.4e}")
print(f"BH-FDR Corrected Pairs:       {(results_df['adf_fdr_corrected']).sum()}")
print(f"Final Valid Tradeable Pairs:  {len(valid_pairs)}")

results_df.to_csv('results/scaled/phase_2_all_pairs.csv', index=False)
valid_pairs.to_csv('results/scaled/phase_2_valid_pairs.csv', index=False)

prices.to_csv('results/scaled/raw_prices.csv')

print("\n✓ Valid pairs and raw prices saved to results/scaled/")