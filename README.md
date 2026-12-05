> 📊 **free trading signals — daily picks** · [daily picks](https://194-242-56-10.sslip.io/m/gh)

# A-Share Limit-Up ML Strategy

An XGBoost-driven strategy for A-share limit-up and consecutive limit-up (连板) trading, covering the full pipeline end to end: **feature engineering → label construction → walk-forward backtesting → T+1-compliant trade engine → live candidate output**.

How it works: yesterday's limit-up stocks form the candidate pool. A machine learning model predicts the expected return from buying at the next day's open, and once a position is opened, **it is held indefinitely while the stock keeps hitting limit-up and sold by rule when the streak breaks** — the strategy follows the life cycle of the streak rather than using conventional take-profit or stop-loss levels.

---

## Highlights (engineering rigor first)

- **No lookahead in feature engineering**
  - Missing values are filled with the **same-day median** (not the full-sample median, which would leak information)
  - ST status is determined on a **same-day basis** (no retroactive exclusion)
  - Data is stably sorted by the two keys `[trade_date, ts_code]`, so historical windows stay byte-for-byte reproducible as data is added incrementally
  - Open-only half-day records are dropped to prevent spurious samples

- **T+1-compliant backtest engine**
  - No selling on the buy day (the T+1 guard is explicit)
  - Positions stay locked on one-price limit-down days; if the limit-down opens intraday, the position is sold at the limit-down price
  - Cost modeling: commission 2.85 bp (万 2.85) + stamp duty 7.85 bp (万 7.85) + 30 bp slippage on both buys and sells
  - Labels are computed with the same logic the backtest engine uses (the same streak-break / streak-continuation / limit-down rules), so live and backtest follow identical conventions

- **Walk-forward backtesting**
  - Expanding training (full history) with rolling 1-month test windows, retrained monthly
  - Equity curves are stitched correctly across windows (no duplicated overlap periods, no stitching bias in the backtest)

- **Deterministic training**
  - XGBoost `nthread=1` with a fixed random seed (SEED=42)
  - Re-running on the same data is byte-for-byte reproducible, ruling out the random jitter caused by multi-threaded reduction order

- **Ambiguous-band labeling (mining the ambiguous band)**
  - Samples with `|return| <= 5%` are dropped, focusing the model on high-payoff streak signals and filtering out small-noise profits from the opening auction

---

## Backtest results (2020-07 to 2026-07, all trading costs included)

| Metric | Equal-weight, 5 stocks | Single-position (research only) |
|---|---|---|
| Final multiple | **520.84x** | 9,905.85x |
| CAGR | 181.71% | 358.78% |
| Sharpe ratio | 4.27 | 3.08 |
| Max drawdown (MDD) | -32.54% | -73.85% |
| Calmar | 5.58 | 4.86 |

> **Disclaimer**: the single-position mode posts extremely high net value but drawdowns beyond -70%, which is an extreme overfit signal — **research only, never use it in live trading**. The equal-weight 5-stock mode is the live-trading reference. Historical backtest results do not guarantee future returns; limit-up trading in A-shares is a high-risk strategy, and you bear the risk of any trades you make based on it.

---

## File structure

| File | Description |
|---|---|
| `limits_up_ml_strategy_v35.py` | **Main strategy**: 26 features including the open price, both equal-weight 5-stock and single-position modes, walk-forward backtest plus Excel/chart output |
| `limits_up_ml_strategy_v35_dynalloc.py` | Dynamic full-investment variant (that day's capital split evenly across the buys, so a single stock gets a large allocation when candidates are sparse) — experimental, MDD worsens considerably |
| `v35_top / v35_inst / v35_topinst / v35_hm / v35_flow / v35_smash ...` | Factor ablation variants: external factors such as the Dragon-Tiger list (龙虎榜), institutional seats, hot money, and capital flow are added one at a time to verify each factor's incremental value |

Main code flow: data loading and main-board filtering → feature engineering (26 features) → `scan_label` label construction → monthly walk-forward training and backtesting → metric calculation → live candidate output.

---

## Dependencies

```
Python 3.11+
pandas / numpy / xgboost / matplotlib / pyarrow
```

## Data notes

The strategy takes as input a local daily limit-up pool dataset, `merge_daily_limit.parquet` (containing 30+ fields per day such as limit-ups, consecutive boards, sealed order size, and one-price boards, built from Tushare/Tencent quote collection). **The data file is not included in this repository.**

Before running:
1. Place `merge_daily_limit.parquet` in your local data directory;
2. Change `DATA_DIR` near the top of the file (line 28) to point to that directory, and it will run directly:

```python
DATA_DIR = "D:/quant/limit_up/data"   # ← change this to your local data directory
```

```bash
python limits_up_ml_strategy_v35.py    # full walk-forward backtest + metric output
```

For live use, first run the morning price-fetch script to write the current day's candidates' (yesterday's limit-up pool) open prices and limit-up/limit-down prices into the parquet, then update `SIGNAL_DATE` / `BUY_DATE` in the file and run it to output that day's buy list.

---

## Statement

This project is intended solely for quantitative research and personal learning and exchange, and does not constitute any investment advice.

---

### 📡 Daily signals

- free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
- [Get the picks →](https://194-242-56-10.sslip.io/m/gh)
