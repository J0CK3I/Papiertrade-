"""Papierhandel Momentum (relative Staerke) auf DAX- und US-Aktien. 1000 EUR Papiergeld je Strategie."""
import argparse, os
import pandas as pd
import momentum_lab as ml

ap = argparse.ArgumentParser()
ap.add_argument("--since", required=True)
ap.add_argument("--fee", type=float, default=0.001)
a = ap.parse_args()
since = pd.Timestamp(a.since)
start = (since - pd.Timedelta(days=500)).strftime("%Y-%m-%d")
VARIANTEN = [("Momentum 12M top20% ohne Filter", 252, 0.2, False),
             ("Momentum 12M top20% mit Marktfilter", 252, 0.2, True)]

zeile, bericht = {}, []
for name, (tick, bench) in ml.UNIVERSEN.items():
    prices = ml.lade(tick, start)
    prices = prices.loc[:, prices.iloc[-1].notna()]
    m = prices.index >= since
    if m.sum() < 2:
        print("Noch keine Handelstage seit dem Startdatum.")
        raise SystemExit(0)
    zeile.setdefault("datum", str(prices.index[-1].date()))
    ew = prices.pct_change().fillna(0).mean(axis=1)
    bp = ml.lade([bench], start).iloc[:, 0].reindex(prices.index).ffill().pct_change().fillna(0)
    end = lambda r: float(1000 * (1 + r[m]).cumprod().iloc[-1])
    e_ew, e_b = end(ew), end(bp)
    key = name.split()[0]
    zeile[f"{key}_gleichgew_kaufen_halten"], zeile[f"{key}_{bench}"] = round(e_ew, 2), round(e_b, 2)
    bericht += [f"\n**Universum {name}** ({len(prices.columns)} Aktien)\n",
                "| Strategie | Papierstand | Abstand zu gleichgew. K+H | Abstand zu Index-ETF |", "|---|---|---|---|"]
    for label, lb, tf, mf in VARIANTEN:
        r, _, w = ml.momentum(prices, lb, tf, mf, a.fee, with_weights=True)
        e = end(r)
        zeile[f"{key}_{label}"] = round(e, 2)
        halt = w.iloc[-1]
        halt = ", ".join(f"{t} ({x:.0%})" for t, x in halt[halt > 0].sort_values(ascending=False).items()) or "nichts (Cash)"
        bericht.append(f"| {label} | {e:,.2f} EUR | {e - e_ew:+,.2f} EUR | {e - e_b:+,.2f} EUR |")
        bericht.append(f"|  ↳ Bestand fuer naechsten Monat | {halt} | | |")
    bericht.append(f"| Gleichgew. Kaufen+Halten | {e_ew:,.2f} EUR | - | - |")
    bericht.append(f"| {bench} Kaufen+Halten | {e_b:,.2f} EUR | - | - |")

pfad = "paper_log_momentum.csv"
neu = pd.DataFrame([zeile])
if os.path.exists(pfad):
    alt = pd.read_csv(pfad)
    neu = pd.concat([alt[alt["datum"] != zeile["datum"]], neu], ignore_index=True)
neu.to_csv(pfad, index=False)
text = f"Momentum-Papierhandel | Stand {zeile['datum']} | seit {a.since} | Start je 1000 EUR (Kurse in Landeswaehrung)\n" + "\n".join(bericht) + "\n"
open("report_momentum.md", "w").write(text)
print(text)
