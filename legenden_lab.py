"""Strategien bekannter Investoren/Forscher nachgebaut (nur Lernzwecke, keine Anlageberatung).
ETF-Teil: Buffett 90/10, Permanent Portfolio (Browne), All Weather (Dalio, vereinfacht), 60/40, Faber GTAA, Antonacci Dual Momentum.
Aktien-Teil: Turtle (Donchian), Minervini Trend Template, Buffett-Proxy (niedrige Schwankung, optional 1.7x Hebel).
Fundamentaldaten-Strategien (Buffett Qualitaet/Value, Magic Formula) sind mit freien Kursdaten NICHT testbar."""
import argparse
import numpy as np
import pandas as pd
import momentum_lab as ml
from backtest import metrics

FEE = 0.001


def periods_pos(idx, freq):
    per = idx.to_period(freq)
    return list(np.where(per[1:] != per[:-1])[0])


def run_alloc(P, rebal, rule, start_pos, fee=FEE):
    vals, n = P.values, len(P)
    navs = np.full(n, np.nan)
    plist = [p for p in rebal if p >= start_pos]
    nav, w_prev = 1.0, None
    for j, p in enumerate(plist):
        w = np.nan_to_num(np.asarray(rule(p), dtype=float))
        turn = w.sum() if w_prev is None else np.abs(w - w_prev).sum()
        nav *= 1 - fee * turn
        end = plist[j + 1] if j + 1 < len(plist) else n - 1
        g = np.nan_to_num(vals[p:end + 1] / vals[p], nan=1.0)
        v = g @ w + (1 - w.sum())
        navs[p:end + 1] = nav * v
        nav = navs[end]
        w_prev = (g[-1] * w) / v[-1]
    return pd.Series(navs, index=P.index).pct_change()


def report_rows(title, series, since, extra_note=""):
    print(f"\n### {title}\n")
    print("| Strategie | Endwert (Start 1000) | pro Jahr | max. Verlust | Sharpe | schlechtestes Kalenderjahr |")
    print("|---|---|---|---|---|---|")
    for name, r in series:
        r = r[r.index >= since].dropna()
        mm = metrics(r)
        yr = (1 + r).groupby(r.index.year).prod() - 1
        print(f"| {name} | {1000 * (1 + r).prod():,.0f} | {mm['cagr']:+.1%} | {mm['maxdd']:.1%} | {mm['sharpe']:.2f} | {yr.min():+.1%} ({yr.idxmin()}) |")
    if extra_note:
        print("\n" + extra_note)


def etf_block(since):
    tick = ["SPY", "EFA", "AGG", "TLT", "IEF", "GLD", "DBC", "VNQ", "SHY", "BRK-B"]
    P = ml.lade(tick, "2005-06-01")[tick].ffill()
    cols = {c: i for i, c in enumerate(P.columns)}
    sp = int(np.searchsorted(P.index, since))
    E = periods_pos(P.index, "M")
    kmap = {p: k for k, p in enumerate(E)}
    me = P.iloc[E]
    sma10 = me.rolling(10).mean()
    r12 = me.pct_change(12)

    def fixed(d):
        w = np.zeros(len(cols))
        for t, x in d.items():
            w[cols[t]] = x
        return lambda p: w

    def faber(p):
        k = kmap[p]; w = np.zeros(len(cols))
        for a in ["SPY", "EFA", "IEF", "DBC", "VNQ"]:
            if me[a].iloc[k] > sma10[a].iloc[k]:
                w[cols[a]] += 0.2
            else:
                w[cols["SHY"]] += 0.2
        return w

    def gem(p):
        k = kmap[p]; w = np.zeros(len(cols))
        if r12["SPY"].iloc[k] > r12["SHY"].iloc[k]:
            w[cols["SPY"] if r12["SPY"].iloc[k] >= r12["EFA"].iloc[k] else cols["EFA"]] = 1
        else:
            w[cols["AGG"]] = 1
        return w

    strat = {
        "Buffett-Empfehlung 90 % S&P 500 / 10 % Kurzläufer": fixed({"SPY": .9, "SHY": .1}),
        "Permanent Portfolio (Browne): je 25 % Aktien/Anleihen/Gold/Cash": fixed({"SPY": .25, "TLT": .25, "GLD": .25, "SHY": .25}),
        "All Weather (Dalio, vereinfacht)": fixed({"SPY": .3, "TLT": .4, "IEF": .15, "GLD": .075, "DBC": .075}),
        "Klassisch 60/40 (Aktien/Anleihen)": fixed({"SPY": .6, "AGG": .4}),
        "Faber GTAA (10-Monats-Schnitt, 5 Anlageklassen)": faber,
        "Antonacci Dual Momentum (GEM)": gem,
    }
    ret = P.pct_change().fillna(0)
    series = [("S&P 500 (SPY) Kaufen+Halten", ret["SPY"]), ("Berkshire Hathaway (BRK-B) Kaufen+Halten", ret["BRK-B"])]
    for name, rule in strat.items():
        series.append((name, run_alloc(P, E, rule, sp)))
    report_rows(f"ETF-Legenden ab {since.date()} (USD-ETFs, Monatsende-Umschichtung, 0,1 % Gebuehr)", series, since,
                "Hinweis: Alle Regeln sind die veroeffentlichten Standardregeln, nichts wurde auf diese Daten optimiert. "
                "Zeitraum enthaelt 2008, 2020 und 2022.")


def stock_block(name, tick, bench, since):
    start = (since - pd.Timedelta(days=600)).strftime("%Y-%m-%d")
    P = ml.lade(tick, start)
    P = P.loc[:, P.iloc[-1].notna()]
    bp = ml.lade([bench], start).iloc[:, 0].reindex(P.index).ffill()
    ret = P.pct_change().fillna(0)
    sp = int(np.searchsorted(P.index, since))
    W, M = periods_pos(P.index, "W"), periods_pos(P.index, "M")
    n = P.shape[1]
    V = P.values

    # Turtle: Donchian 55 Einstieg / 20 Ausstieg, gleich gewichtet ueber alle Aktien
    hi, lo = P.shift(1).rolling(55).max().values, P.shift(1).rolling(20).min().values
    state = np.zeros_like(V)
    for t in range(1, len(V)):
        s = state[t - 1].copy()
        s[V[t] > hi[t]] = 1
        s[V[t] < lo[t]] = 0
        state[t] = np.nan_to_num(s)
    turtle = lambda p: state[p] / n

    # Minervini Trend Template + relative Staerke (obere 30 %)
    sma = {k: P.rolling(k).mean() for k in (50, 150, 200)}
    cond = ((P > sma[150]) & (P > sma[200]) & (sma[150] > sma[200]) & (sma[200] > sma[200].shift(21))
            & (P > sma[50]) & (sma[50] > sma[150]) & (P >= 1.3 * P.rolling(252).min()) & (P >= 0.75 * P.rolling(252).max()))
    rs = (P.shift(21) / P.shift(252) - 1)
    rs_ok = rs.rank(axis=1, pct=True) >= 0.7
    mini = (cond & rs_ok).values

    def minervini(p):
        q = mini[p]
        w = np.zeros(n)
        if q.sum():
            w[q] = min(1 / q.sum(), 0.10)
        return w

    # Buffett-Proxy: 20 % Aktien mit niedrigster Schwankung (nur Kursdaten, kein Qualitaets-/Value-Filter)
    vol = ret.rolling(252).std().values

    def lowvol(p):
        v = vol[p]; ok = ~np.isnan(v); w = np.zeros(n)
        if ok.sum() >= 5:
            k = max(1, int(round(ok.sum() * 0.2)))
            w[np.argsort(np.where(ok, v, np.inf))[:k]] = 1 / k
        return w

    ew = ret.mean(axis=1)
    lv = run_alloc(P, M, lowvol, sp)
    lv17 = 1.7 * lv - 0.7 * 0.03 / 252
    series = [("Gleichgew. Kaufen+Halten (alle Aktien)", ew), (f"Index-ETF {bench} Kaufen+Halten", bp.pct_change().fillna(0)),
              ("Turtle (Donchian 55/20)", run_alloc(P, W, turtle, sp)),
              ("Minervini Trend Template", run_alloc(P, W, minervini, sp)),
              ("Buffett-Proxy: niedrige Schwankung (20 %)", lv),
              ("Buffett-Proxy mit 1,7x Hebel (3 % Finanzierung, grob)", lv17)]
    report_rows(f"Aktien-Legenden {name}: {n} Aktien ab {since.date()} (0,1 % Gebuehr, Landeswaehrung)", series, since)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etf_since", default="2007-01-01")
    ap.add_argument("--stock_since", default="2016-01-01")
    a = ap.parse_args()
    etf_block(pd.Timestamp(a.etf_since))
    for name, (tick, bench) in ml.UNIVERSEN.items():
        stock_block(name, tick, bench, pd.Timestamp(a.stock_since))
    print("\nNicht testbar mit freien Kursdaten: Buffett-Qualitaet/Value, Magic Formula, Graham, Lynch (brauchen historische Bilanzdaten).")


if __name__ == "__main__":
    main()
