"""
Backtest-Labor (nur Lernzwecke, keine Anlageberatung).

Ablauf:
 1. Kurse laden (yfinance) oder simulierte Kurse (--synthetic)
 2. Zeitraum teilen: Training (Parameter suchen) | Test (ehrlich pruefen)
 3. Strategien mit Gebuehren testen und mit Kaufen-und-Halten vergleichen

Start:  python backtest.py --ticker EUNL.DE --start 2012-01-01 --split 2020-01-01
Test:   python backtest.py --synthetic
"""
import argparse, itertools
import numpy as np
import pandas as pd


def load_prices(ticker, start, synthetic=False):
    if synthetic:
        rng = np.random.default_rng(42)
        idx = pd.bdate_range("2012-01-02", periods=3500)
        r = rng.normal(0.0003, 0.011, len(idx))
        return pd.Series(100 * np.exp(np.cumsum(r)), index=idx, name="close")
    import yfinance as yf
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.dropna().rename("close")


# ---------- Strategien: liefern 1 (investiert) oder 0 (Cash) pro Tag ----------
def sig_sma(p, fast, slow):
    return (p.rolling(fast).mean() > p.rolling(slow).mean()).astype(float)


def sig_mom(p, n):
    return ((p / p.shift(n) - 1) > 0).astype(float)


def sig_rsi(p, n, low, high):
    d = p.diff()
    up = d.clip(lower=0).rolling(n).mean()
    down = (-d.clip(upper=0)).rolling(n).mean()
    rsi = 100 - 100 / (1 + up / down.replace(0, np.nan))
    pos, out = 0.0, []
    for v in rsi.fillna(50):
        if v < low:
            pos = 1.0
        elif v > high:
            pos = 0.0
        out.append(pos)
    return pd.Series(out, index=p.index)


def strategy_grid():
    g = {}
    for f, s in itertools.product([10, 20, 50], [100, 150, 200]):
        g[("SMA", f, s)] = lambda p, f=f, s=s: sig_sma(p, f, s)
    for n in [20, 60, 120, 200]:
        g[("MOM", n)] = lambda p, n=n: sig_mom(p, n)
    for n, lo, hi in itertools.product([7, 14], [25, 30], [60, 70]):
        g[("RSI", n, lo, hi)] = lambda p, n=n, lo=lo, hi=hi: sig_rsi(p, n, lo, hi)
    return g


# ---------- Backtest ----------
def strategy_returns(p, signal, fee):
    """Signal von heute wird erst morgen gehandelt (kein Blick in die Zukunft).
    fee = Kosten pro Kauf/Verkauf als Anteil, z. B. 0.001 = 0,1 %."""
    ret = p.pct_change().fillna(0)
    pos = signal.shift(1).fillna(0)
    trades = pos.diff().abs().fillna(pos.abs())
    return pos * ret - trades * fee


def metrics(r):
    if len(r) < 30:
        return dict(total=np.nan, cagr=np.nan, vol=np.nan, sharpe=np.nan, maxdd=np.nan)
    eq = (1 + r).cumprod()
    years = len(r) / 252
    vol = r.std() * np.sqrt(252)
    return dict(
        total=eq.iloc[-1] - 1,
        cagr=eq.iloc[-1] ** (1 / years) - 1,
        vol=vol,
        sharpe=(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan,
        maxdd=(eq / eq.cummax() - 1).min(),
    )


def fmt(m):
    return (f"Gesamt {m['total']:+7.1%} | pro Jahr {m['cagr']:+6.1%} | "
            f"Schwankung {m['vol']:5.1%} | Sharpe {m['sharpe']:5.2f} | "
            f"max. Verlust {m['maxdd']:6.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="EUNL.DE")
    ap.add_argument("--start", default="2012-01-01")
    ap.add_argument("--split", default="2020-01-01", help="Beginn des Testzeitraums")
    ap.add_argument("--fee", type=float, default=0.001, help="Kosten pro Handel (0.001 = 0,1 %%)")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    p = load_prices(a.ticker, a.start, a.synthetic)
    split = pd.Timestamp(a.split) if not a.synthetic else p.index[int(len(p) * 0.6)]
    train_mask, test_mask = p.index < split, p.index >= split
    print(f"Daten: {p.index[0].date()} bis {p.index[-1].date()} | Test ab {split.date()}")
    print(f"Training: {train_mask.sum()} Tage | Test: {test_mask.sum()} Tage | Gebuehr/Handel: {a.fee:.2%}\n")

    bh = p.pct_change().fillna(0)
    rows = []
    for name, fn in strategy_grid().items():
        r = strategy_returns(p, fn(p), a.fee)
        rows.append((name, metrics(r[train_mask])["sharpe"], metrics(r[test_mask])["sharpe"], r))
    df = pd.DataFrame([(n, tr, te) for n, tr, te, _ in rows], columns=["name", "sharpe_train", "sharpe_test"])

    best_i = df["sharpe_train"].idxmax()
    best_name, _, _, best_r = rows[best_i]

    print("Kaufen und Halten (Vergleich)")
    print("  Training:", fmt(metrics(bh[train_mask])))
    print("  Test:    ", fmt(metrics(bh[test_mask])), "\n")
    print(f"Beste Strategie im Training: {best_name}  (aus {len(df)} getesteten Varianten)")
    print("  Training:", fmt(metrics(best_r[train_mask])))
    print("  Test:    ", fmt(metrics(best_r[test_mask])), "\n")

    print("Ueberanpassungs-Check (Sharpe-Kennzahl):")
    print(f"  beste Variante im Training: {df['sharpe_train'].max():5.2f}")
    print(f"  dieselbe Variante im Test:  {df.loc[best_i, 'sharpe_test']:5.2f}")
    print(f"  Median ALLER Varianten im Test: {df['sharpe_test'].median():5.2f}")
    print(f"  Kaufen und Halten im Test:  {metrics(bh[test_mask])['sharpe']:5.2f}")
    beats = (df["sharpe_test"] > metrics(bh[test_mask])["sharpe"]).mean()
    print(f"  Anteil der Varianten, die im Test Kaufen-und-Halten schlagen: {beats:.0%}\n")
    print("Faustregel: Nur wenn die Strategie im TEST klar besser ist als Kaufen-und-Halten")
    print("und die meisten Varianten das schaffen, ist das mehr als Zufall.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4.5))
        (1 + bh[test_mask]).cumprod().plot(ax=ax, label="Kaufen und Halten")
        (1 + best_r[test_mask]).cumprod().plot(ax=ax, label=f"Strategie {best_name}")
        ax.set_title("Testzeitraum (nicht zum Optimieren benutzt)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("backtest_test_period.png", dpi=130)
        print("Diagramm gespeichert: backtest_test_period.png")
    except Exception as e:
        print("Diagramm uebersprungen:", e)


if __name__ == "__main__":
    main()
