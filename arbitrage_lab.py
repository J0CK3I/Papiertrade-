"""Arbitrage-Messlabor (nur Lesen, kein Konto, kein echtes Geld).

Fragt oeffentliche Bid/Ask-Kurse mehrerer Boersen ab und prueft, ob ein
Preisunterschied NACH Gebuehren uebrig bleibt.

Krypto: Kauf zum Ask auf Boerse A, Verkauf zum Bid auf Boerse B.
Forex:  Dreieckshandel (EUR->USD->GBP->EUR und rueckwaerts) mit Bid/Ask einer Quelle.

Aufruf: python arbitrage_lab.py [--samples 5] [--pause 30]
Schreibt arbitrage_log.csv (eine Zeile je Messung und Pfad).
Experiment endet am ENDE-Datum, danach tut das Skript nichts mehr.
"""
import argparse
import csv
import datetime as dt
import json
import os
import time
import urllib.request

LOG = "arbitrage_log.csv"
ENDE = dt.date(2027, 1, 8)          # 4 Wochen Messung ab Start
GEBUEHREN = {"fee010": 0.0010, "fee025": 0.0025}   # je Seite (Kauf und Verkauf)
FELDER = ["zeit_utc", "markt", "pfad", "brutto_pct", "netto_fee010_pct", "netto_fee025_pct"]


def get(url, timeout=10):
    req = urllib.request.Request(url, headers={"User-Agent": "papiertrade-lab/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


# ---------- Krypto: Bid/Ask je Boerse ----------
def kraken(sym):
    d = get(f"https://api.kraken.com/0/public/Ticker?pair={sym}")["result"]
    t = next(iter(d.values()))
    return float(t["b"][0]), float(t["a"][0])


def coinbase(sym):
    d = get(f"https://api.exchange.coinbase.com/products/{sym}/ticker")
    return float(d["bid"]), float(d["ask"])


def bitstamp(sym):
    d = get(f"https://www.bitstamp.net/api/v2/ticker/{sym}/")
    return float(d["bid"]), float(d["ask"])


def bitfinex(sym):
    d = get(f"https://api-pub.bitfinex.com/v2/ticker/{sym}")
    return float(d[0]), float(d[2])     # BID, ASK


KRYPTO = {
    "BTC/EUR": {"Kraken": (kraken, "XBTEUR"), "Coinbase": (coinbase, "BTC-EUR"),
                "Bitstamp": (bitstamp, "btceur"), "Bitfinex": (bitfinex, "tBTCEUR")},
    "ETH/EUR": {"Kraken": (kraken, "ETHEUR"), "Coinbase": (coinbase, "ETH-EUR"),
                "Bitstamp": (bitstamp, "etheur"), "Bitfinex": (bitfinex, "tETHEUR")},
}


def krypto_messung(jetzt):
    zeilen = []
    for paar, boersen in KRYPTO.items():
        quotes = {}
        for name, (fn, sym) in boersen.items():
            try:
                quotes[name] = fn(sym)
            except Exception as e:  # Boerse nicht erreichbar -> auslassen
                print(f"  {paar} {name}: {type(e).__name__} {str(e)[:60]}")
        # alle Richtungen: kaufe bei a (Ask), verkaufe bei b (Bid)
        for a, (_, ask_a) in quotes.items():
            for b, (bid_b, _) in quotes.items():
                if a == b:
                    continue
                brutto = bid_b / ask_a - 1
                netto = {k: (bid_b * (1 - f)) / (ask_a * (1 + f)) - 1 for k, f in GEBUEHREN.items()}
                zeilen.append([jetzt, f"Krypto {paar}", f"kaufe {a} / verkaufe {b}",
                               round(brutto * 100, 4), round(netto["fee010"] * 100, 4),
                               round(netto["fee025"] * 100, 4)])
    return zeilen


# ---------- Forex: Dreieckshandel (Kraken-Orderbuch, Bid/Ask) ----------
FX = {"EURUSD": "EURUSD", "GBPUSD": "GBPUSD", "EURGBP": "EURGBP"}


def forex_messung(jetzt):
    q = {}
    for k, sym in FX.items():
        try:
            q[k] = kraken(sym)
        except Exception as e:
            print(f"  Forex {k}: {type(e).__name__} {str(e)[:60]}")
    if len(q) < 3:
        return []
    bid = {k: v[0] for k, v in q.items()}
    ask = {k: v[1] for k, v in q.items()}
    # Kurse: EURUSD = USD je EUR, GBPUSD = USD je GBP, EURGBP = GBP je EUR
    # Weg 1: EUR -> USD (EURUSD bid) -> GBP (GBPUSD ask) -> EUR (EURGBP ask)
    w1 = bid["EURUSD"] / ask["GBPUSD"] / ask["EURGBP"] - 1
    # Weg 2: EUR -> GBP (EURGBP bid) -> USD (GBPUSD bid) -> EUR (EURUSD ask)
    w2 = bid["EURGBP"] * bid["GBPUSD"] / ask["EURUSD"] - 1
    zeilen = []
    for name, brutto in (("EUR>USD>GBP>EUR", w1), ("EUR>GBP>USD>EUR", w2)):
        # drei Handelsschritte, daher Gebuehr dreimal
        netto = {k: (1 + brutto) * (1 - f) ** 3 - 1 for k, f in GEBUEHREN.items()}
        zeilen.append([jetzt, "Forex Dreieck", name, round(brutto * 100, 4),
                       round(netto["fee010"] * 100, 4), round(netto["fee025"] * 100, 4)])
    return zeilen


def schreibe(zeilen):
    neu = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if neu:
            w.writerow(FELDER)
        w.writerows(zeilen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--pause", type=int, default=30)
    args = ap.parse_args()
    if dt.datetime.utcnow().date() > ENDE:
        print("Messzeitraum beendet.")
        return
    for i in range(args.samples):
        jetzt = dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        print(f"Messung {i + 1}/{args.samples} {jetzt}")
        zeilen = krypto_messung(jetzt) + forex_messung(jetzt)
        schreibe(zeilen)
        print(f"  {len(zeilen)} Zeilen")
        if i < args.samples - 1:
            time.sleep(args.pause)


if __name__ == "__main__":
    main()
