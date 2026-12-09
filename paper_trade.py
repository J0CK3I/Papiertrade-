"""
Papierhandel: spielt eine feste Strategie ab einem Startdatum durch (ohne echtes Geld)
und schreibt das Ergebnis nach paper_log.csv. Taeglich oder woechentlich ausfuehren.

Start:  python paper_trade.py --ticker EUNL.DE --strategy sma --params 50 200 --since 2026-12-10
Test:   python paper_trade.py --synthetic --since 2020-01-01
"""
import argparse, os
import pandas as pd
from backtest import load_prices, sig_sma, sig_mom, strategy_returns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="EUNL.DE")
    ap.add_argument("--strategy", choices=["sma", "mom"], default="sma")
    ap.add_argument("--params", nargs="+", type=int, default=[50, 200])
    ap.add_argument("--since", required=True, help="Startdatum des Papierhandels")
    ap.add_argument("--fee", type=float, default=0.001)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    p = load_prices(a.ticker, "2000-01-01", a.synthetic)
    sig = sig_sma(p, *a.params) if a.strategy == "sma" else sig_mom(p, a.params[0])
    r = strategy_returns(p, sig, a.fee)
    since = pd.Timestamp(a.since)
    mask = p.index >= since
    if mask.sum() < 2:
        print("Noch keine Handelstage seit dem Startdatum.")
        return
    strat_eq = (1 + r[mask]).cumprod() * 1000   # 1000 EUR Papiergeld
    bh_eq = (1 + p.pct_change().fillna(0)[mask]).cumprod() * 1000
    today = pd.DataFrame({
        "datum": p.index[-1].date(),
        "kurs": round(float(p.iloc[-1]), 2),
        "signal_fuer_morgen": "INVESTIERT" if sig.iloc[-1] == 1 else "CASH",
        "papier_strategie_eur": round(float(strat_eq.iloc[-1]), 2),
        "papier_kaufen_halten_eur": round(float(bh_eq.iloc[-1]), 2),
    }, index=[0])
    path = "paper_log.csv"
    if os.path.exists(path):
        old = pd.read_csv(path)
        today = pd.concat([old[old["datum"] != str(today.loc[0, "datum"])], today])
    today.to_csv(path, index=False)
    print(today.tail(5).to_string(index=False))
    print("\nBedenke: Das ist Papier. Erst nach mehreren Monaten besser als Kaufen-und-Halten")
    print("waere ueberhaupt ein erstes Indiz, und auch dann kein Beweis.")


if __name__ == "__main__":
    main()
