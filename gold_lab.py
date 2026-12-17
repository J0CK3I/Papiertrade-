"""Gold-Labor: gaengige Strategien auf Gold (GLD) ueber 5 Jahre, mit Gebuehren.

Allgemeine Probe, KEIN Test der Signale eines bestimmten Anbieters.
Regeln: Signal wird um 1 Tag verschoben (kein Blick in die Zukunft), Gebuehr je
Positionswechsel, Aufteilung in Auswahl-Zeitraum und Test-Zeitraum, Zufalls-Kontrolle.
Aufruf: python gold_lab.py [--ticker GLD] [--years 5] [--fee 0.001]
"""
import argparse
import numpy as np
import pandas as pd
import yfinance as yf


def lade(ticker, start):
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    c = df["Close"]
    if isinstance(c, pd.DataFrame):
        c = c.iloc[:, 0]
    return c.dropna()


def rsi(p, n=14):
    d = p.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def zustand(entry, exit_):
    """Halte-Zustand: 1 ab Einstieg bis Ausstieg."""
    s = pd.Series(np.nan, index=entry.index)
    s[entry] = 1.0
    s[exit_] = 0.0
    return s.ffill().fillna(0.0)


def signale(p):
    out = {}
    out["Trend SMA 50/200"] = (p.rolling(50).mean() > p.rolling(200).mean()).astype(float)
    out["Trend SMA 20/50"] = (p.rolling(20).mean() > p.rolling(50).mean()).astype(float)
    out["Momentum 12M > 0"] = ((p / p.shift(252) - 1) > 0).astype(float)
    out["Momentum 6M > 0"] = ((p / p.shift(126) - 1) > 0).astype(float)
    hi20, lo10 = p.rolling(20).max().shift(1), p.rolling(10).min().shift(1)
    out["Ausbruch 20/10 (Donchian)"] = zustand(p > hi20, p < lo10)
    hi55, lo20 = p.rolling(55).max().shift(1), p.rolling(20).min().shift(1)
    out["Ausbruch 55/20 (Turtle)"] = zustand(p > hi55, p < lo20)
    r = rsi(p)
    out["Gegenbewegung RSI<30 bis >50"] = zustand(r < 30, r > 50)
    out["Gegenbewegung RSI<40 bis >60"] = zustand(r < 40, r > 60)
    out["Trend + Rutsch-Kauf (SMA200 & RSI<40)"] = zustand((p > p.rolling(200).mean()) & (r < 40), r > 60)
    return out


def rendite(p, sig, fee, von=None, bis=None):
    ret = p.pct_change()
    pos = sig.shift(1).fillna(0.0)
    wechsel = pos.diff().abs().fillna(0.0)
    r = ret * pos - wechsel * fee
    if von is not None:
        r = r[(r.index >= von) & (r.index < bis)]
        pos = pos[r.index]
        wechsel = wechsel[r.index]
    return r.dropna(), pos, wechsel


def kennzahlen(r, pos, wechsel):
    if len(r) < 30:
        return None
    eq = (1 + r).cumprod()
    jahre = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / jahre) - 1
    vol = r.std() * np.sqrt(252)
    sharpe = r.mean() * 252 / (r.std() * np.sqrt(252)) if r.std() > 0 else 0.0
    dd = (eq / eq.cummax() - 1).min()
    return {
        "Rendite p.a.": f"{cagr * 100:.1f} %",
        "Gesamt": f"{(eq.iloc[-1] - 1) * 100:.0f} %",
        "Sharpe": f"{sharpe:.2f}",
        "Max. Verlust": f"{dd * 100:.0f} %",
        "Investiert": f"{pos.mean() * 100:.0f} %",
        "Wechsel": int(round(wechsel.sum() / 2)),
    }


def tabelle(zeilen):
    df = pd.DataFrame(zeilen).set_index("Strategie")
    return df.to_markdown()


def zufall(p, sig, fee, von, bis, n=300, seed=1):
    """Zufalls-Kontrolle: das Signal der Regel wird zufaellig zeitlich verschoben
    (gleiche Investiert-Quote, gleiche Haltedauern, gleiche Zahl der Wechsel)."""
    rng = np.random.default_rng(seed)
    werte = sig.values
    ergebnisse = []
    for _ in range(n):
        k = int(rng.integers(30, len(werte) - 30))
        s = pd.Series(np.roll(werte, k), index=sig.index)
        r, _, _ = rendite(p, s, fee, von, bis)
        ergebnisse.append((1 + r).prod() - 1)
    return float(np.mean(ergebnisse)), float(np.percentile(ergebnisse, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="GLD")
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--fee", type=float, default=0.001)
    a = ap.parse_args()

    ende = pd.Timestamp.today().normalize()
    start = ende - pd.DateOffset(years=a.years)
    p = lade(a.ticker, (start - pd.DateOffset(years=2)).strftime("%Y-%m-%d"))
    sig = signale(p)
    sig["Kaufen und Halten"] = pd.Series(1.0, index=p.index)

    teilung = start + (ende - start) * 0.6   # 60 % Auswahl, 40 % Test
    perioden = {
        f"GESAMT {start.date()} bis {ende.date()}": (start, ende + pd.Timedelta(days=1)),
        f"AUSWAHL-ZEITRAUM bis {teilung.date()}": (start, teilung),
        f"TEST-ZEITRAUM ab {teilung.date()} (nicht zur Auswahl benutzt)": (teilung, ende + pd.Timedelta(days=1)),
    }

    md = [f"# Gold-Labor ({a.ticker}, Gebuehr {a.fee * 100:.2f} % je Positionswechsel)", "",
          "Allgemeine Probe gaengiger Regeln auf Gold. Kein Test der Signale eines bestimmten Anbieters. "
          "Ohne Slippage und Steuern. Lernprojekt, keine Anlageberatung.", ""]
    ergebnis_gesamt = {}
    for titel, (von, bis) in perioden.items():
        zeilen = []
        for name, s in sig.items():
            r, pos, w = rendite(p, s, a.fee, von, bis)
            k = kennzahlen(r, pos, w)
            if k:
                zeilen.append({"Strategie": name, **k})
                ergebnis_gesamt[(titel, name)] = (1 + r).prod() - 1
        md += [f"## {titel}", "", tabelle(zeilen), ""]

    # Zufalls-Kontrolle im Gesamtzeitraum, Investiert-Quote je Regel
    von, bis = start, ende + pd.Timedelta(days=1)
    zz = []
    for name, s in sig.items():
        if name == "Kaufen und Halten":
            continue
        r, pos, w = rendite(p, s, a.fee, von, bis)
        anteil = float(pos.mean())
        m, p95 = zufall(p, s, a.fee, von, bis)
        regel = (1 + r).prod() - 1
        zz.append({"Strategie": name, "Investiert": f"{anteil * 100:.0f} %",
                   "Regel gesamt": f"{regel * 100:.0f} %",
                   "Zufall Ø (verschobene Kopien)": f"{m * 100:.0f} %",
                   "Zufall 95. Perzentil": f"{p95 * 100:.0f} %",
                   "Regel > 95 % der Zufallslaeufe": "ja" if regel > p95 else "nein"})
    md += ["## Zufalls-Kontrolle (300 zeitlich verschobene Kopien der Regel)", "", tabelle(zz), "",
           "Lesehilfe: Die Kopien haben gleiche Investiert-Quote, Haltedauer und Wechselzahl, nur zufaellige Lage. "
           "Schlaegt eine Regel nicht fast alle Kopien, ist ihr Ergebnis mit Glueck oder reinem Gold-Anstieg erklaerbar."]
    print("\n".join(md))


if __name__ == "__main__":
    main()
