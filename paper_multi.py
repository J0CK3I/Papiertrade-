"""Papierhandel mit mehreren Strategien gleichzeitig (1000 EUR Papiergeld je Strategie)."""
import argparse, os
import pandas as pd
from backtest import load_prices, strategy_grid, strategy_returns

# Auswahl: "Sieger" der Auswahlphase (zeigen, ob sie weiter funktionieren) + Bestwerte des 5-Jahres-Vergleichs
STRATEGIEN = [
    ("SMA", 50, 200),        # Klassiker
    ("SMA", 50, 100),        # beste im 5-Jahres-Vergleich
    ("MOM", 200),            # Momentum 200 Tage
    ("SMA", 50, 150),        # Auswahl-Sieger (im Test eingebrochen)
    ("RSI", 14, 25, 60),     # Auswahl-Sieger (im Test eingebrochen)
    ("RSI", 14, 30, 60),     # Auswahl-Sieger (im Test eingebrochen)
]

ap = argparse.ArgumentParser()
ap.add_argument("--ticker", default="EUNL.DE")
ap.add_argument("--since", required=True)
ap.add_argument("--fee", type=float, default=0.001)
ap.add_argument("--synthetic", action="store_true")
a = ap.parse_args()

p = load_prices(a.ticker, "2000-01-01", a.synthetic)
mask = p.index >= pd.Timestamp(a.since)
if mask.sum() < 2:
    print("Noch keine Handelstage seit dem Startdatum.")
    raise SystemExit(0)

grid = strategy_grid()
bh_eq = 1000 * (1 + p.pct_change().fillna(0)[mask]).cumprod().iloc[-1]
zeile = {"datum": str(p.index[-1].date()), "kurs": round(float(p.iloc[-1]), 2), "kaufen_halten": round(float(bh_eq), 2)}
report = [f"Papierhandel {a.ticker} | Stand {zeile['datum']} | Kurs {zeile['kurs']} | seit {a.since} | Start je 1000 EUR\n",
          "| Strategie | Signal fuer morgen | Papierstand | Abstand zu Kaufen+Halten |", "|---|---|---|---|"]
for name in STRATEGIEN:
    sig = grid[name](p)
    eq = 1000 * (1 + strategy_returns(p, sig, a.fee)[mask]).cumprod().iloc[-1]
    label = " ".join(str(x) for x in name)
    zeile[label] = round(float(eq), 2)
    report.append(f"| {label} | {'INVESTIERT' if sig.iloc[-1] == 1 else 'CASH'} | {eq:,.2f} EUR | {eq - bh_eq:+,.2f} EUR |")
report.append(f"| Kaufen und Halten | - | {bh_eq:,.2f} EUR | - |")

pfad = "paper_log.csv"
neu = pd.DataFrame([zeile])
if os.path.exists(pfad):
    alt = pd.read_csv(pfad)
    alt = alt[alt["datum"] != zeile["datum"]]
    neu = pd.concat([alt, neu], ignore_index=True)
neu.to_csv(pfad, index=False)
open("report.md", "w").write("\n".join(report) + "\n")
print("\n".join(report))
