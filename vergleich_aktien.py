"""Vergleich aller Strategien auf Einzelaktien und einem Aktienkorb (nur zur Ansicht)."""
import argparse
import pandas as pd
from backtest import load_prices, strategy_grid, strategy_returns, metrics

# Mischung aus Gewinnern UND Verlierern, damit nicht nur bekannte Erfolgsaktien getestet werden
TICKER = ["AAPL", "MSFT", "NVDA", "AMZN", "TSLA", "JNJ", "KO",
          "SAP.DE", "SIE.DE", "ALV.DE", "VOW3.DE", "BAS.DE"]

ap = argparse.ArgumentParser()
ap.add_argument("--since", required=True)
ap.add_argument("--fee", type=float, default=0.001)
a = ap.parse_args()

grid = strategy_grid()
since = pd.Timestamp(a.since)
bh, strat = {}, {}
for t in TICKER:
    try:
        p = load_prices(t, "2000-01-01")
    except Exception as e:
        print("uebersprungen:", t, e)
        continue
    if len(p) < 300 or p.index[0] > since - pd.Timedelta(days=300):
        print("zu wenig Daten:", t)
        continue
    m = p.index >= since
    bh[t] = p.pct_change().fillna(0)[m]
    strat[t] = {" ".join(str(x) for x in n): strategy_returns(p, f(p), a.fee)[m] for n, f in grid.items()}

def end(r):
    return 1000 * (1 + r).cumprod().iloc[-1]

print(f"Aktien-Vergleich ab {a.since} | {len(bh)} Aktien | Gebuehr {a.fee:.2%} | Kurse in Landeswaehrung (kein Waehrungsausgleich)\n")
print("| Aktie | Kaufen+Halten | beste Variante | Endwert beste | Median aller Varianten | Varianten besser als K+H |")
print("|---|---|---|---|---|---|")
tot_beat = tot = 0
for t in bh:
    ends = {n: end(r) for n, r in strat[t].items()}
    b = end(bh[t])
    best = max(ends, key=ends.get)
    med = pd.Series(ends).median()
    beat = sum(v > b for v in ends.values())
    tot_beat += beat
    tot += len(ends)
    print(f"| {t} | {b:,.0f} | {best} | {ends[best]:,.0f} | {med:,.0f} | {beat} von {len(ends)} |")
print(f"\nInsgesamt schlagen {tot_beat} von {tot} Kombinationen ({tot_beat / tot:.0%}) Kaufen und Halten der jeweiligen Aktie.\n")

# Korb: gleich gewichtet
basket_bh = pd.concat(bh.values(), axis=1).fillna(0).mean(axis=1)
names = list(next(iter(strat.values())).keys())
basket = {n: pd.concat([strat[t][n] for t in strat], axis=1).fillna(0).mean(axis=1) for n in names}
rows = sorted(((n, end(r), metrics(r)) for n, r in basket.items()), key=lambda x: -x[1])
mb = metrics(basket_bh)
print("Gleichgewichteter Korb aller Aktien (je Strategie auf jede Aktie angewendet):\n")
print("| | Endwert (Start 1000) | pro Jahr | max. Verlust | Sharpe |")
print("|---|---|---|---|---|")
print(f"| Kaufen und Halten (Korb) | {end(basket_bh):,.0f} | {mb['cagr']:+.1%} | {mb['maxdd']:.1%} | {mb['sharpe']:.2f} |")
for n, e, mm in rows[:6]:
    print(f"| {n} | {e:,.0f} | {mm['cagr']:+.1%} | {mm['maxdd']:.1%} | {mm['sharpe']:.2f} |")
print(f"\nVarianten, die den Korb-Kaufen-und-Halten schlagen: {sum(e > end(basket_bh) for _, e, _ in rows)} von {len(rows)}")
