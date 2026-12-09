"""Rueckblick: spielt SMA-Strategie ueber einen frueheren Zeitraum durch (nur zur Ansicht)."""
import argparse
import pandas as pd
from backtest import load_prices, sig_sma, strategy_returns, metrics

ap = argparse.ArgumentParser()
ap.add_argument("--ticker", default="EUNL.DE")
ap.add_argument("--since", required=True)
ap.add_argument("--fast", type=int, default=50)
ap.add_argument("--slow", type=int, default=200)
ap.add_argument("--fee", type=float, default=0.001)
a = ap.parse_args()

p = load_prices(a.ticker, "2000-01-01")
sig = sig_sma(p, a.fast, a.slow)
r = strategy_returns(p, sig, a.fee)
bh = p.pct_change().fillna(0)
m = p.index >= pd.Timestamp(a.since)
pos = sig.shift(1).fillna(0)[m]
trades = int(pos.diff().abs().fillna(0).sum())
ms, mb = metrics(r[m]), metrics(bh[m])
es, eb = 1000 * (1 + r[m]).cumprod().iloc[-1], 1000 * (1 + bh[m]).cumprod().iloc[-1]
share = pos.mean()

def row(name, mm, end):
    return f"| {name} | {end:,.0f} EUR | {mm['total']:+.1%} | {mm['cagr']:+.1%} | {mm['maxdd']:.1%} | {mm['sharpe']:.2f} |"

print(f"Rueckblick {a.ticker}: {p.index[m][0].date()} bis {p.index[-1].date()} | SMA {a.fast}/{a.slow} | Gebuehr {a.fee:.2%}\n")
print("| | Endwert (Start 1000) | Gesamt | pro Jahr | max. Verlust | Sharpe |")
print("|---|---|---|---|---|---|")
print(row("Strategie", ms, es))
print(row("Kaufen und Halten", mb, eb))
print(f"\nHandelswechsel (Kauf/Verkauf): {trades} | Anteil der Zeit investiert: {share:.0%}")
print("Signal fuer morgen:", "INVESTIERT" if sig.iloc[-1] == 1 else "CASH")
