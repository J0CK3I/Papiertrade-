"""Vergleicht alle Strategie-Varianten ueber einen Zeitraum (nur zur Ansicht, mit Gebuehren)."""
import argparse
import pandas as pd
from backtest import load_prices, strategy_grid, strategy_returns, metrics

ap = argparse.ArgumentParser()
ap.add_argument("--ticker", default="EUNL.DE")
ap.add_argument("--since", required=True)
ap.add_argument("--fee", type=float, default=0.001)
a = ap.parse_args()

p = load_prices(a.ticker, "2000-01-01")
bh = p.pct_change().fillna(0)
m = p.index >= pd.Timestamp(a.since)
idx = p.index[m]
cut = idx[int(len(idx) * 0.6)]          # erste 60 % = Auswahl, letzte 40 % = Pruefung
tr, te = m & (p.index < cut), p.index >= cut

rows = []
for name, fn in strategy_grid().items():
    sig = fn(p)
    r = strategy_returns(p, sig, a.fee)
    mm = metrics(r[m])
    pos = sig.shift(1).fillna(0)[m]
    rows.append(dict(
        Strategie=" ".join(str(x) for x in name),
        Endwert=1000 * (1 + r[m]).cumprod().iloc[-1],
        pro_Jahr=mm["cagr"], max_Verlust=mm["maxdd"],
        Sharpe_gesamt=mm["sharpe"],
        Sharpe_Auswahl=metrics(r[tr])["sharpe"],
        Sharpe_Pruefung=metrics(r[te])["sharpe"],
        Wechsel=int(pos.diff().abs().fillna(0).sum()),
    ))
df = pd.DataFrame(rows).sort_values("Endwert", ascending=False)
mb = metrics(bh[m])
bh_end = 1000 * (1 + bh[m]).cumprod().iloc[-1]
print(f"Vergleich {a.ticker}: {idx[0].date()} bis {p.index[-1].date()} | Auswahl bis {cut.date()}, Pruefung danach | Gebuehr {a.fee:.2%}\n")
print(f"Kaufen und Halten: {bh_end:,.0f} EUR | {mb['cagr']:+.1%} pro Jahr | max. Verlust {mb['maxdd']:.1%} | Sharpe {mb['sharpe']:.2f}"
      f" | Sharpe Auswahl {metrics(bh[tr])['sharpe']:.2f} / Pruefung {metrics(bh[te])['sharpe']:.2f}\n")
print("| Strategie | Endwert | pro Jahr | max. Verlust | Sharpe ges. | Sharpe Auswahl | Sharpe Pruefung | Wechsel |")
print("|---|---|---|---|---|---|---|---|")
for _, x in df.iterrows():
    print(f"| {x.Strategie} | {x.Endwert:,.0f} | {x.pro_Jahr:+.1%} | {x.max_Verlust:.1%} | {x.Sharpe_gesamt:.2f} | {x.Sharpe_Auswahl:.2f} | {x.Sharpe_Pruefung:.2f} | {x.Wechsel} |")
better = (df["Endwert"] > bh_end).sum()
print(f"\nVarianten, die Kaufen und Halten ueber den ganzen Zeitraum schlagen: {better} von {len(df)}")
