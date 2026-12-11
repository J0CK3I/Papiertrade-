"""Wertet arbitrage_log.csv aus und schreibt report_arbitrage.md."""
import pandas as pd

df = pd.read_csv("arbitrage_log.csv", parse_dates=["zeit_utc"])
messungen = df["zeit_utc"].nunique()
von, bis = df["zeit_utc"].min(), df["zeit_utc"].max()

# je Messzeitpunkt und Markt nur den besten Pfad
best = (df.sort_values("brutto_pct", ascending=False)
          .groupby(["zeit_utc", "markt"], as_index=False).first())

zeilen = []
for markt, g in best.groupby("markt"):
    n = len(g)
    zeilen.append({
        "Markt": markt,
        "Messungen": n,
        "Ø bester Brutto-Abstand %": round(g["brutto_pct"].mean(), 3),
        "Max Brutto %": round(g["brutto_pct"].max(), 3),
        "Anteil netto>0 bei 0,10 % Gebuehr": f"{(g['netto_fee010_pct'] > 0).mean() * 100:.1f} %",
        "Anteil netto>0 bei 0,25 % Gebuehr": f"{(g['netto_fee025_pct'] > 0).mean() * 100:.1f} %",
        "Bester Netto % (0,10)": round(g["netto_fee010_pct"].max(), 3),
    })
tab = pd.DataFrame(zeilen)

md = [
    "# Arbitrage-Messlabor (nur Lesen, Papier)",
    "",
    f"Zeitraum: {von} bis {bis} UTC, {messungen} Messzeitpunkte. Je Zeitpunkt zaehlt der beste Pfad.",
    "",
    tab.to_markdown(index=False),
    "",
    "Lesehilfe: Netto > 0 heisst, dass nach Gebuehren (je Seite, bei Forex 3 Schritte) rechnerisch "
    "ein Rest uebrig waere. Nicht beruecksichtigt: Slippage (Orderbuch-Tiefe), Ueberweisungsdauer, "
    "Steuern, Kontosperren, Latenz. Messung nur im Abstand von etwa 30 Sekunden, echte Luecken "
    "sind oft kuerzer. Reines Lernprojekt, keine Anlageberatung.",
]
open("report_arbitrage.md", "w").write("\n".join(md))
print("\n".join(md))
