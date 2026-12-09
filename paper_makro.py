"""Makro-Urteil-Konto: Ein Urteil aus Nachrichten (RISK_ON=100 %, NEUTRAL=50 %, RISK_OFF=0 % Aktienquote) bestimmt die Quote im MSCI-World-ETF (EUNL.DE).
Die Urteile stehen in macro_view.csv und werden VOR der jeweiligen Woche eingetragen (Commit-Zeitstempel = Nachweis). Nur anhaengen, nie rueckwirkend aendern."""
import argparse
import numpy as np
import pandas as pd
from backtest import load_prices

ap = argparse.ArgumentParser()
ap.add_argument("--since", required=True)
ap.add_argument("--fee", type=float, default=0.001)
a = ap.parse_args()
since = pd.Timestamp(a.since)
views = pd.read_csv("macro_view.csv", parse_dates=["datum"]).sort_values("datum")
p = load_prices("EUNL.DE", "2025-01-01")
ret = p.pct_change().fillna(0)
exp = pd.Series(np.nan, index=p.index)
for _, v in views.iterrows():
    exp[p.index > v["datum"]] = v["exposure"] / 100
exp = exp.fillna(0)
m = p.index >= since
if m.sum() < 2:
    print("Noch keine Handelstage seit dem Startdatum.")
    raise SystemExit(0)
r = exp * ret - a.fee * exp.diff().abs().fillna(exp.abs())
eq = 1000 * (1 + r[m]).cumprod().iloc[-1]
bh = 1000 * (1 + ret[m]).cumprod().iloc[-1]
datum = str(p.index[-1].date())
import os
row = pd.DataFrame([{"datum": datum, "makro_eur": round(float(eq), 2), "kaufen_halten_eur": round(float(bh), 2), "aktienquote": float(exp.iloc[-1])}])
if os.path.exists("paper_log_makro.csv"):
    old = pd.read_csv("paper_log_makro.csv")
    row = pd.concat([old[old["datum"] != datum], row], ignore_index=True)
row.to_csv("paper_log_makro.csv", index=False)
txt = [f"Makro-Urteil-Konto (EUNL.DE) | Stand {datum} | seit {a.since} | Start 1000 EUR\n",
       "| | Papierstand |", "|---|---|", f"| Makro-Urteil (Aktienquote jetzt {exp.iloc[-1]:.0%}) | {eq:,.2f} EUR |",
       f"| Kaufen und Halten (100 %) | {bh:,.2f} EUR |", f"| Abstand | {eq - bh:+,.2f} EUR |", "\nLetzte Urteile:\n",
       "| Datum | Urteil | Quote | Begruendung |", "|---|---|---|---|"]
for _, v in views.tail(4).iterrows():
    txt.append(f"| {v['datum'].date()} | {v['urteil']} | {int(v['exposure'])} % | {v['begruendung']} |")
open("report_makro.md", "w").write("\n".join(txt) + "\n")
print("\n".join(txt))
