"""Papierhandel mit Aktienkorb (gleich gewichtet) und mehreren Strategien. 1000 EUR Papiergeld je Strategie."""
import argparse, os
import numpy as np
import pandas as pd
from backtest import load_prices, strategy_grid, strategy_returns

TICKER = ["AAPL", "MSFT", "NVDA", "AMZN", "TSLA", "JNJ", "KO",
          "SAP.DE", "SIE.DE", "ALV.DE", "VOW3.DE", "BAS.DE"]
STRATEGIEN = [
    ("RSI", 14, 30, 70),   # beste Risiko-Kennzahl im 5-Jahres-Korbvergleich
    ("RSI", 14, 30, 60),
    ("SMA", 50, 100),
    ("SMA", 50, 200),      # Klassiker
    ("MOM", 200),
]

ap = argparse.ArgumentParser()
ap.add_argument("--since", required=True)
ap.add_argument("--fee", type=float, default=0.001)
ap.add_argument("--synthetic", action="store_true")
a = ap.parse_args()

def lade(t, i):
    if a.synthetic:
        rng = np.random.default_rng(i)
        idx = pd.bdate_range("2012-01-02", periods=3500)
        return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(idx)))), index=idx)
    return load_prices(t, "2000-01-01")

since = pd.Timestamp(a.since)
grid = strategy_grid()
preise = {}
for i, t in enumerate(TICKER):
    try:
        preise[t] = lade(t, i)
    except Exception as e:
        print("uebersprungen:", t, e)
letzter = max(p.index[-1] for p in preise.values())
ref = next(iter(preise.values()))
if (ref.index >= since).sum() < 2:
    print("Noch keine Handelstage seit dem Startdatum.")
    raise SystemExit(0)

def korb(rets):
    df = pd.concat(rets, axis=1).fillna(0).mean(axis=1)
    return df[df.index >= since]

bh = korb([p.pct_change().fillna(0) for p in preise.values()])
bh_end = 1000 * (1 + bh).cumprod().iloc[-1]
zeile = {"datum": str(letzter.date()), "korb_kaufen_halten": round(float(bh_end), 2)}
zeilen = [f"| Kaufen und Halten (Korb) | - | {bh_end:,.2f} EUR | - |"]
signale = {}
for name in STRATEGIEN:
    label = " ".join(str(x) for x in name)
    rets, sig_heute = [], {}
    for t, p in preise.items():
        s = grid[name](p)
        rets.append(strategy_returns(p, s, a.fee))
        sig_heute[t] = "IN" if s.iloc[-1] == 1 else "CASH"
    eq = 1000 * (1 + korb(rets)).cumprod().iloc[-1]
    zeile[label] = round(float(eq), 2)
    signale[label] = sig_heute
    zeilen.append(f"| {label} | {sum(v == 'IN' for v in sig_heute.values())} von {len(sig_heute)} Aktien investiert | {eq:,.2f} EUR | {eq - bh_end:+,.2f} EUR |")

bericht = [f"Papierhandel Aktienkorb ({len(preise)} Aktien, gleich gewichtet) | Stand {zeile['datum']} | seit {a.since} | Start je 1000 EUR\n",
           "| Strategie | Signale heute | Papierstand | Abstand zu Kaufen+Halten |", "|---|---|---|---|"]
bericht += zeilen
bericht.append("\nSignale je Aktie:\n")
bericht.append("| Aktie | " + " | ".join(signale) + " |")
bericht.append("|---|" + "---|" * len(signale))
for t in preise:
    bericht.append(f"| {t} | " + " | ".join(signale[l][t] for l in signale) + " |")

pfad = "paper_log_aktien.csv"
neu = pd.DataFrame([zeile])
if os.path.exists(pfad):
    alt = pd.read_csv(pfad)
    alt = alt[alt["datum"] != zeile["datum"]]
    neu = pd.concat([alt, neu], ignore_index=True)
neu.to_csv(pfad, index=False)
open("report_aktien.md", "w").write("\n".join(bericht) + "\n")
print("\n".join(bericht))
