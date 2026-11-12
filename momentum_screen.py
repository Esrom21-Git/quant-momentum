#!/usr/bin/env python3
"""
Momentum screen + backtest for S&P 500 stocks.

Usage (on your own machine):
    pip install yfinance pandas numpy lxml
    python momentum_screen.py                    # whole S&P 500
    python momentum_screen.py --max-price 100    # only stocks under $100
    python momentum_screen.py --demo             # synthetic data, no internet

Signals (all computed from daily adjusted closes):
    mom_12_1   = P[t-21] / P[t-252] - 1          12-month return, skipping last month
    vol        = std(daily returns, 126d) * sqrt(252)
    risk_adj   = mom_12_1 / vol
    near_high  = P[t] / max(P over 252d) - 1     0 = at 52-week high
    composite  = 0.5 * z(risk_adj) + 0.5 * z(near_high)   (cross-sectional z-scores)
    exp_move   = vol * sqrt(42/252)              one-sigma move over 2 months

Caveats: uses today's index members for the whole history (survivorship bias),
ignores trading costs, and is a ranking tool, not a forecast.
"""
import argparse
import sys

import numpy as np
import pandas as pd

TRADING_DAYS = 252
SKIP = 21          # skip the most recent month (short-term reversal)
LOOKBACK = 252     # 12-month formation window
VOL_WIN = 126
HOLD_DAYS = 42     # ~2 months


def sp500_tickers():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    table = pd.read_html(url, storage_options={"User-Agent": "Mozilla/5.0"})[0]
    return [t.replace(".", "-") for t in table["Symbol"].tolist()]


def load_prices(tickers, years=10):
    import yfinance as yf
    data = yf.download(tickers, period=f"{years}y", auto_adjust=True,
                       progress=False, threads=True)["Close"]
    return data.dropna(axis=1, how="all")


def demo_prices(n_stocks=200, years=10, seed=7):
    """Synthetic geometric Brownian motion prices, for testing the code only."""
    rng = np.random.default_rng(seed)
    n = years * TRADING_DAYS
    mu = rng.normal(0.08, 0.10, n_stocks) / TRADING_DAYS
    sig = rng.uniform(0.15, 0.70, n_stocks) / np.sqrt(TRADING_DAYS)
    rets = rng.normal(mu, sig, (n, n_stocks))
    px = rng.uniform(10, 300, n_stocks) * np.exp(np.cumsum(rets, axis=0))
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    return pd.DataFrame(px, index=idx, columns=[f"S{i:03d}" for i in range(n_stocks)])


def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)


def signals(px):
    """Return a DataFrame of signals as of the last row of px."""
    px = px.dropna(axis=1, thresh=LOOKBACK + 1)
    px = px.loc[:, px.iloc[-(LOOKBACK + 1):].notna().all()]
    rets = px.pct_change()
    last = px.iloc[-1]
    mom = px.iloc[-1 - SKIP] / px.iloc[-1 - LOOKBACK] - 1
    vol = rets.iloc[-VOL_WIN:].std() * np.sqrt(TRADING_DAYS)
    near_high = last / px.iloc[-LOOKBACK:].max() - 1
    yrs = (px.index[-1] - px.apply(pd.Series.first_valid_index)).dt.days / 365.25
    first = px.apply(lambda c: c.dropna().iloc[0])
    out = pd.DataFrame({
        "price": last,
        "mom_12_1": mom,
        "vol": vol,
        "risk_adj": mom / vol,
        "near_high": near_high,
        "ret_1m": last / px.iloc[-1 - SKIP] - 1,
        "cagr_hist": (last / first) ** (1 / yrs) - 1,
        "hist_years": yrs.round(1),
        "exp_move_2m": vol * np.sqrt(HOLD_DAYS / TRADING_DAYS),
    }).replace([np.inf, -np.inf], np.nan).dropna()
    out["composite"] = 0.5 * zscore(out["risk_adj"]) + 0.5 * zscore(out["near_high"])
    return out.sort_values("composite", ascending=False)


def backtest(px, top_frac=0.10, max_price=None):
    """Monthly rebalance into the top `top_frac` by composite, equal weight."""
    month_ends = px.groupby([px.index.year, px.index.month]).tail(1).index
    month_ends = [d for d in month_ends if px.index.get_loc(d) > LOOKBACK + 1]
    strat, bench = [], []
    for d0, d1 in zip(month_ends[:-1], month_ends[1:]):
        hist = px.loc[:d0]
        sig = signals(hist)
        if max_price is not None:
            sig = sig[sig["price"] < max_price]
        if len(sig) < 10:
            continue
        picks = sig.index[: max(1, int(len(sig) * top_frac))]
        fwd = px.loc[d1] / px.loc[d0] - 1
        strat.append((d1, fwd[picks].mean()))
        bench.append((d1, fwd[sig.index].mean()))
    s = pd.Series(dict(strat)); b = pd.Series(dict(bench))
    return s, b


def stats(r, name):
    n = len(r) / 12
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (1 / n) - 1
    sharpe = r.mean() / r.std() * np.sqrt(12)
    mdd = (eq / eq.cummax() - 1).min()
    hit = (r > 0).mean()
    return {"portfolio": name, "CAGR": f"{cagr:.1%}", "Sharpe": f"{sharpe:.2f}",
            "max_drawdown": f"{mdd:.1%}", "months_up": f"{hit:.0%}", "months": len(r)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-price", type=float, default=None)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--years", type=int, default=10)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--no-backtest", action="store_true")
    a = ap.parse_args()

    px = demo_prices(years=a.years) if a.demo else load_prices(sp500_tickers(), a.years)
    print(f"Loaded {px.shape[1]} tickers, {px.index[0].date()} to {px.index[-1].date()}")

    sig = signals(px)
    if a.max_price is not None:
        sig = sig[sig["price"] < a.max_price]
    pd.set_option("display.width", 200)
    fmt = {c: "{:.1%}".format for c in
           ["mom_12_1", "vol", "near_high", "ret_1m", "cagr_hist", "exp_move_2m"]}
    fmt.update({"price": "{:.2f}".format, "risk_adj": "{:.2f}".format,
                "composite": "{:.2f}".format})
    print(f"\nTop {a.top} by composite score"
          + (f" (price < ${a.max_price:g})" if a.max_price else ""))
    print(sig.head(a.top).to_string(formatters=fmt))
    sig.to_csv("screen_results.csv")
    print("\nFull ranking saved to screen_results.csv")

    if not a.no_backtest:
        s, b = backtest(px, max_price=a.max_price)
        print("\nBacktest (monthly rebalance, top 10%, equal weight, no costs)")
        print(pd.DataFrame([stats(s, "momentum top 10%"),
                            stats(b, "all stocks equal weight")]).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
