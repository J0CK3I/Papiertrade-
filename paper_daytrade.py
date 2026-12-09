"""Papier-Daytrading: taeglich nach Boersenschluss werden die Tagestrades mehrerer Regeln mit den echten Tageskerzen ausgewertet.
Einstieg Eroeffnung (bzw. Ausbruchskurs), Ausstieg Schluss, 0,1 % Kosten pro Trade. Dazu eine Zufalls-Kontrolle (10 % der Werte zufaellig)."""
import argparse, json, os
import numpy as np
import pandas as pd
import momentum_lab as ml
import daytrade_lab as dl
from backtest import metrics

COST = 0.001
LOG = "daytrade_log.csv"
SPALTEN = ["datum", "universum", "strategie", "trades", "brutto_avg", "netto_avg", "tagesrendite_netto"]

ap = argparse.ArgumentParser()
ap.add_argument("--since", required=True)
a = ap.parse_args()
since = pd.Timestamp(a.since)
start = (since - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
cfg = json.load(open("daytrade_config.json"))
aktiv = {k: pd.Timestamp(v) for k, v in cfg["aktiv"].items()}
beendet = cfg.get("beendet", {})
log = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame(columns=SPALTEN)
fertig = set(zip(log["datum"], log["universum"], log["strategie"]))
neu = []
for uni, (tick, bench) in ml.UNIVERSEN.items():
    d = dl.lade_ohlc(tick, start)
    strat = {**dl.strategien(d), **dl.kandidaten(d)}
    O, C = d["Open"], d["Close"]
    ok = O.notna() & C.notna() & C.shift(1).notna()
    zufall = pd.DataFrame({c: False for c in C.columns}, index=C.index)
    for t in C.index:
        rng = np.random.default_rng(int(t.strftime("%Y%m%d")))
        zufall.loc[t] = rng.random(C.shape[1]) < 0.10
    strat["Zufalls-Kontrolle (10 % der Werte)"] = (ok & zufall, C / O - 1)
    strat = {k: v for k, v in strat.items() if k in aktiv}
    for lab, (sig, ret) in strat.items():
        for t in C.index[C.index >= max(since, aktiv[lab])]:
            key = (str(t.date()), uni, lab)
            if key in fertig:
                continue
            s, r = sig.loc[t], ret.loc[t]
            r = r[s.fillna(False).astype(bool)].dropna()
            n = len(r)
            neu.append([str(t.date()), uni, lab, n,
                        r.mean() if n else 0.0, (r.mean() - COST) if n else 0.0,
                        (r - COST).mean() if n else 0.0])
if neu:
    log = pd.concat([log, pd.DataFrame(neu, columns=SPALTEN)], ignore_index=True)
if log.empty:
    print("Noch keine Handelstage seit dem Startdatum.")
    raise SystemExit(0)
log = log.sort_values(["universum", "strategie", "datum"])
log.to_csv(LOG, index=False)

zeilen = [f"Papier-Daytrading | Stand {log['datum'].max()} | seit {a.since} | Start je 1000 EUR | Kosten {COST:.1%} pro Trade\n"]
for uni, g in log.groupby("universum"):
    zeilen += [f"\n**Universum {uni}**\n", "| Strategie | Tage | Trades | Ø pro Trade netto | Papierstand | max. Verlust |", "|---|---|---|---|---|---|"]
    for lab, h in g.groupby("strategie"):
        eq = (1 + h["tagesrendite_netto"]).cumprod()
        t = h["trades"].sum()
        avg = (h["trades"] * h["netto_avg"]).sum() / t if t else 0
        zeilen.append(f"| {lab}{' (beendet ' + beendet[lab] + ')' if lab in beendet else ''} | {len(h)} | {int(t)} | {avg:+.3%} | {1000 * eq.iloc[-1]:,.0f} EUR | {(eq / eq.cummax() - 1).min():.1%} |")
zeilen.append("\nAenderungen der Strategieliste nur nach festen Regeln (siehe CHANGELOG.md). Bestehender Code wird nicht veraendert.")
open("report_daytrade.md", "w").write("\n".join(zeilen) + "\n")
print("\n".join(zeilen))
