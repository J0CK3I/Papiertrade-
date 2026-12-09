"""Daytrading-Strategien auf Tageskerzen (Eroeffnung/Hoch/Tief/Schluss) - Ein- und Ausstieg am selben Tag.
Annahmen: Einstieg zum Eroeffnungskurs (bzw. Ausbruchskurs), Ausstieg zum Schlusskurs, Kosten pro Trade als Abzug.
Nur Lernzwecke. Echte Ausfuehrung (Spread, Slippage, Verzoegerung) ist schlechter als hier angenommen."""
import argparse
import numpy as np
import pandas as pd
import momentum_lab as ml
from backtest import metrics


def lade_ohlc(tickers, start):
    import yfinance as yf
    df = yf.download(tickers, start=start, auto_adjust=True, progress=False)
    out = {}
    for f in ["Open", "High", "Low", "Close"]:
        x = df[f]
        if isinstance(x, pd.Series):
            x = x.to_frame(tickers[0])
        out[f] = x
    keep = out["Close"].columns[out["Close"].notna().mean() > 0.9]
    return {k: v[keep] for k, v in out.items()}


def strategien(d):
    O, H, L, C = d["Open"], d["High"], d["Low"], d["Close"]
    pc, ph = C.shift(1), H.shift(1)
    ibs_prev = ((C - L) / (H - L).replace(0, np.nan)).shift(1)
    ok = O.notna() & C.notna() & pc.notna()
    s = {}
    s["Immer: Eroeffnung kaufen, Schluss verkaufen"] = (ok, C / O - 1)
    s["Gap-Down kaufen (Eroeffnung >1 % unter Vortag)"] = (ok & (O < pc * 0.99), C / O - 1)
    s["Gap-Up mitgehen (Eroeffnung >1 % ueber Vortag)"] = (ok & (O > pc * 1.01), C / O - 1)
    s["IBS-Rueckkehr (Vortag schloss nahe Tagestief)"] = (ok & (ibs_prev < 0.2), C / O - 1)
    entry = np.maximum(O, ph)
    s["Ausbruch ueber Vortageshoch, Ausstieg Schluss"] = (ok & (H > ph), C / entry - 1)
    s["Referenz: nur ueber Nacht halten (Schluss->Eroeffnung)"] = (ok, O / pc - 1)
    return s


def kandidaten(d):
    """Vorab festgelegte Ersatz-Strategien (Reihenfolge = Einsatz-Reihenfolge). Werden nur per Konfiguration aktiviert."""
    O, H, L, C = d["Open"], d["High"], d["Low"], d["Close"]
    pc, ph = C.shift(1), H.shift(1)
    ret_prev = C.shift(1) / C.shift(2) - 1
    ibs_prev = ((C - L) / (H - L).replace(0, np.nan)).shift(1)
    ok = O.notna() & C.notna() & pc.notna()
    inside = (H.shift(1) < H.shift(2)) & (L.shift(1) > L.shift(2))
    s = {}
    s["K1 Gap-Down 2 % kaufen"] = (ok & (O < pc * 0.98), C / O - 1)
    s["K2 Vortagesverlierer (unter -3 %) kaufen"] = (ok & (ret_prev < -0.03), C / O - 1)
    s["K3 Vortagesgewinner (ueber +3 %) mitgehen"] = (ok & (ret_prev > 0.03), C / O - 1)
    s["K4 IBS extrem (unter 0,1) kaufen"] = (ok & (ibs_prev < 0.1), C / O - 1)
    s["K5 Gap-Down plus IBS niedrig"] = (ok & (O < pc * 0.99) & (ibs_prev < 0.3), C / O - 1)
    s["K6 Inside-Day-Ausbruch"] = (ok & inside & (H > ph), C / np.maximum(O, ph) - 1)
    return s


def pf(ret, sig, cost):
    r = (ret - cost).where(sig)
    return r.mean(axis=1).fillna(0)


def block(name, tick, bench, since):
    start = (since - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    d = lade_ohlc(tick, start)
    m = d["Close"].index >= since
    years = m.sum() / 252
    b = lade_ohlc([bench], start)["Close"].iloc[:, 0]
    ew = d["Close"].pct_change().fillna(0).mean(axis=1)
    print(f"\n### Daytrading-Test {name}: {d['Close'].shape[1]} Werte | {d['Close'].index[m][0].date()} bis {d['Close'].index[-1].date()} | Kosten 0,1 % pro Trade (Hin+Rueck)\n")
    print("| Strategie | Trades/Jahr | Ø pro Trade brutto | Ø pro Trade netto | Endwert netto (Start 1000) | pro Jahr | max. Verlust | Sharpe | Endwert ohne Kosten |")
    print("|---|---|---|---|---|---|---|---|---|")
    for lab, (sig, ret) in strategien(d).items():
        sig, ret = sig[m], ret[m]
        net, gross = pf(ret, sig, 0.001), pf(ret, sig, 0.0)
        mm = metrics(net)
        v = ret.where(sig).stack()
        print(f"| {lab} | {sig.sum().sum() / years:,.0f} | {v.mean():+.3%} | {v.mean() - 0.001:+.3%} | {1000 * (1 + net).prod():,.0f} | {mm['cagr']:+.1%} | {mm['maxdd']:.1%} | {mm['sharpe']:.2f} | {1000 * (1 + gross).prod():,.0f} |")
    for lab, r in [("Kaufen+Halten gleichgew.", ew[m]), (f"{bench} Kaufen+Halten", b.pct_change().fillna(0)[b.index >= since])]:
        mm = metrics(r)
        print(f"| **{lab}** | - | - | - | {1000 * (1 + r).prod():,.0f} | {mm['cagr']:+.1%} | {mm['maxdd']:.1%} | {mm['sharpe']:.2f} | - |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2021-12-09")
    a = ap.parse_args()
    for name, (tick, bench) in ml.UNIVERSEN.items():
        block(name, tick, bench, pd.Timestamp(a.since))
    print("\nWichtig: Einstieg exakt zum Eroeffnungskurs und Ausstieg zum Schlusskurs ist in der Praxis kaum erreichbar. Echte Ergebnisse waeren schlechter.")


if __name__ == "__main__":
    main()
