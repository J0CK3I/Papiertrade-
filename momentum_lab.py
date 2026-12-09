"""Relative Staerke (Cross-Sectional Momentum) + Marktfilter auf groesseren Aktienlisten. Nur Lernzwecke."""
import argparse, itertools
import numpy as np
import pandas as pd
from backtest import metrics

DE = ["ADS.DE","AIR.DE","ALV.DE","BAS.DE","BAYN.DE","BEI.DE","BMW.DE","BNR.DE","CBK.DE","CON.DE","1COV.DE","DTG.DE",
      "DBK.DE","DB1.DE","DHL.DE","DTE.DE","EOAN.DE","FRE.DE","FME.DE","G1A.DE","HNR1.DE","HEI.DE","HEN3.DE","IFX.DE",
      "MBG.DE","MRK.DE","MTX.DE","MUV2.DE","P911.DE","PAH3.DE","QIA.DE","RHM.DE","RWE.DE","SAP.DE","SRT3.DE","SIE.DE",
      "ENR.DE","SY1.DE","VOW3.DE","VNA.DE","ZAL.DE"]
US = ["AAPL","MSFT","NVDA","AMZN","GOOGL","META","TSLA","BRK-B","JPM","V","UNH","XOM","JNJ","WMT","MA","PG","HD","CVX",
      "MRK","ABBV","KO","PEP","COST","AVGO","LLY","BAC","CSCO","MCD","ADBE","CRM","NFLX","AMD","TMO","ABT","ACN","DIS",
      "WFC","LIN","NKE","TXN","CAT","IBM","GE","INTC","PFE","ORCL","QCOM","AMGN","HON","UPS"]
UNIVERSEN = {"DE (DAX-Werte)": (DE, "EXS1.DE"), "US (grosse Aktien)": (US, "SPY")}


def lade(tickers, start):
    import yfinance as yf
    df = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
    if isinstance(df, pd.Series):
        df = df.to_frame()
    return df.dropna(axis=1, how="all").ffill(limit=5)


def momentum(prices, lookback, top_frac, market_filter, fee=0.001, skip=21, sma=200, with_weights=False):
    ret = prices.pct_change().fillna(0)
    score = (prices.shift(skip) / prices.shift(lookback) - 1)
    ew = (1 + ret.mean(axis=1)).cumprod()
    mkt_ok = (ew > ew.rolling(sma).mean()).values
    eom = set(prices.groupby([prices.index.year, prices.index.month]).tail(1).index)
    w = np.zeros(prices.shape)
    cur = np.zeros(prices.shape[1])
    sc = score.values
    for i, d in enumerate(prices.index):
        if d in eom:
            s = sc[i]
            ok = ~np.isnan(s)
            if ok.sum() >= 5:
                cur = np.zeros(prices.shape[1])
                if (not market_filter) or mkt_ok[i]:
                    n = max(1, int(round(ok.sum() * top_frac)))
                    idx = np.argsort(np.where(ok, s, -np.inf))[::-1][:n]
                    cur[idx] = 1.0 / n
        w[i] = cur
    pos = pd.DataFrame(w, index=prices.index, columns=prices.columns).shift(1).fillna(0)
    gross = (pos * ret).sum(axis=1)
    turnover = pos.diff().abs().sum(axis=1).fillna(0)
    if with_weights:
        return gross - fee * turnover, turnover, pd.DataFrame(w, index=prices.index, columns=prices.columns)
    return gross - fee * turnover, turnover


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2016-01-01")
    ap.add_argument("--fee", type=float, default=0.001)
    a = ap.parse_args()
    since = pd.Timestamp(a.since)
    start = (since - pd.Timedelta(days=500)).strftime("%Y-%m-%d")
    for name, (tick, bench) in UNIVERSEN.items():
        prices = lade(tick, start)
        # nur Aktien mit Kursen bis heute
        prices = prices.loc[:, prices.iloc[-1].notna()]
        bp = lade([bench], start).iloc[:, 0]
        m = prices.index >= since
        idx = prices.index[m]
        cut = idx[int(len(idx) * 0.6)]
        tr, te = m & (prices.index < cut), prices.index >= cut
        ewr = prices.pct_change().fillna(0).mean(axis=1)
        br = bp.reindex(prices.index).ffill().pct_change().fillna(0)

        def end(r):
            return 1000 * (1 + r[m]).cumprod().iloc[-1]

        print(f"\n### Universum {name}: {len(prices.columns)} Aktien | {idx[0].date()} bis {prices.index[-1].date()} | Auswahl bis {cut.date()}, Pruefung danach | Gebuehr {a.fee:.2%}\n")
        print("| Strategie | Endwert (Start 1000) | pro Jahr | max. Verlust | Sharpe ges. | Sharpe Auswahl | Sharpe Pruefung | Umsatz/Jahr |")
        print("|---|---|---|---|---|---|---|---|")
        rows = []
        for lb, tf, mf in itertools.product([126, 252], [0.1, 0.2, 0.3], [True, False]):
            r, turn = momentum(prices, lb, tf, mf, a.fee)
            mm = metrics(r[m])
            label = f"Momentum {lb//21}M top{int(tf*100)}% {'mit Marktfilter' if mf else 'ohne Filter'}"
            rows.append((end(r), f"| {label} | {end(r):,.0f} | {mm['cagr']:+.1%} | {mm['maxdd']:.1%} | {mm['sharpe']:.2f} | {metrics(r[tr])['sharpe']:.2f} | {metrics(r[te])['sharpe']:.2f} | {turn[m].sum() / (m.sum() / 252):.1f}x |"))
        for lab, r in [("Gleichgew. Kaufen+Halten (alle Aktien)", ewr), (f"Index-ETF {bench} Kaufen+Halten", br)]:
            mm = metrics(r[m])
            print(f"| **{lab}** | {end(r):,.0f} | {mm['cagr']:+.1%} | {mm['maxdd']:.1%} | {mm['sharpe']:.2f} | {metrics(r[tr])['sharpe']:.2f} | {metrics(r[te])['sharpe']:.2f} | - |")
        for _, line in sorted(rows, key=lambda x: -x[0]):
            print(line)
        be, bb = end(ewr), end(br)
        print(f"\nVarianten besser als gleichgew. Kaufen+Halten: {sum(e > be for e, _ in rows)} von {len(rows)} | besser als {bench}: {sum(e > bb for e, _ in rows)} von {len(rows)}")


if __name__ == "__main__":
    main()
