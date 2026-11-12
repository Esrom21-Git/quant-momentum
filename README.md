# quant-momentum

A cross-sectional momentum screen and backtest for S&P 500 stocks, built on daily
adjusted closes from Yahoo Finance.

It is a **ranking tool, not a forecast**, and it places no orders.

## Install

```bash
pip install -r requirements.txt
```

## Usage

```bash
python momentum_screen.py                 # whole S&P 500, screen + backtest
python momentum_screen.py --max-price 100  # only stocks under $100
python momentum_screen.py --no-backtest    # screen only (much faster)
python momentum_screen.py --demo           # synthetic data, no internet needed
```

Constituents are scraped from Wikipedia; prices come from Yahoo Finance via
`yfinance`. The full ranking is written to `screen_results.csv` (gitignored).

## Signals

All computed from daily adjusted closes:

| signal | definition |
| --- | --- |
| `mom_12_1` | `P[t-21] / P[t-252] - 1` — 12-month return, skipping the last month |
| `vol` | `std(daily returns, 126d) * sqrt(252)` — annualized |
| `risk_adj` | `mom_12_1 / vol` |
| `near_high` | `P[t] / max(P, 252d) - 1` — `0` means at the 52-week high |
| `composite` | `0.5 * z(risk_adj) + 0.5 * z(near_high)`, cross-sectional z-scores |
| `exp_move_2m` | `vol * sqrt(42/252)` — one-sigma move over a ~2 month hold |

The last month is skipped in the formation window because of short-term reversal.

## Backtest result

Monthly rebalance into the top 10% by composite, equal weight, 108 months
ending 2026-11-11:

| portfolio | CAGR | Sharpe | max drawdown | months up |
| --- | --- | --- | --- | --- |
| momentum top 10% | 17.9% | 0.97 | -21.4% | 66% |
| all stocks, equal weight | 16.4% | 0.96 | -23.8% | 67% |

Read this honestly: the momentum tilt beat equal weight by 1.5pp of CAGR at an
essentially **identical Sharpe ratio** (0.97 vs 0.96). It bought that extra return
with proportionally more risk, not with skill, and the backtest charges no trading
costs — rebalancing a ~50-name book monthly would plausibly consume the entire
margin. On this sample the strategy does not clear its own benchmark.

## Known limitations

- **Survivorship bias.** Today's index members are used across the whole history,
  which flatters both rows of that table.
- **No trading costs**, no slippage, no taxes.
- **`risk_adj` blows up when volatility collapses.** A stock pinned near a
  take-private price has near-zero vol, so dividing by it floats a dead stock to
  the top of the ranking. A vol floor (drop anything under ~10% annualized) fixes
  this.
- **Single-day gaps dominate `mom_12_1`.** One +177% event can carry a name into
  the top ranks on momentum the model has no ability to forecast. Consider capping
  any single day's contribution to the formation return.
- Prices are unofficial Yahoo Finance data and are not survivorship- or
  delisting-adjusted.

## License

MIT
