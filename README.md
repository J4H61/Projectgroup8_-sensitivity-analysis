# Sensitivity Lab: Interaktive Sensitivitätsanalyse für LPs (Topic 8)

Optimisation and Data Analytics · Prof. Dr. Diana Hristova · Team: Ahmed Bauer, Jakob Mehl, David Heßburg

## Starten

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py               # öffnet http://localhost:8501
python -m pytest                   # alle Tests
```

## Was die App kann

- LP eingeben (max/min, beliebig viele Variablen und Nebenbedingungen) oder ein Beispiel laden
- Optimale Lösung, Schattenpreise, Slack, binding, reduzierte Kosten, Gültigkeitsintervalle
- Parameter wählen (rechte Seite bᵢ oder Zielkoeffizient cⱼ) und Δ per Regler ändern
- Graph in der Mitte passt sich sofort an: Lösungsraum (bei 2 Variablen) oder Sensitivitätskurve z\*(Δ)
- Vergleich Prognose (Schattenpreis × Δ) vs. tatsächliches Neu-Lösen, Ampel für Basiswechsel
- Fehlerbehandlung für ungültige Eingaben, unzulässige und unbeschränkte Modelle

## Dateien

| Datei | Inhalt | Verantwortlich |
| --- | --- | --- |
| `lp_model.py` | gemeinsames Datenmodell (`LPModel`, `Solution`) + Fehlerklassen | alle (Phase 1) |
| `optimizer.py` | LP mit PuLP + HiGHS lösen | Jakob |
| `validation.py` | Eingabeprüfung | Jakob |
| `sensitivity.py` | Gültigkeitsintervalle (highspy), Szenario, Sensitivitätskurve | David |
| `visualization.py` | Plotly-Figuren | Ahmed |
| `app.py` | Streamlit-Oberfläche | Ahmed |
| `datasets/` | Beispiel-LPs als JSON | David |
| `notebooks/` | IndustryOR sichten | David |
| `tests/` | pytest | alle |

## Stand (Grundgerüst vom 08.12.)

Fertig und getestet: Optimizer, Validierung, Intervalle, Szenario, Kurve, eine lauffähige Oberfläche,
Referenztests (Schokoladenbeispiel, Übung 8.1, HA 8 P3).

Offen:
- [ ] Schokoladenmodell mit der Vorlesungsfolie abgleichen (`datasets/schokolade.json` ist aus der Ergebnistabelle rekonstruiert)
- [ ] 3 bis 5 IndustryOR-Probleme als JSON formulieren und gegen `en_answer` testen
- [ ] UI-Feinschliff (z. B. Δ zusätzlich als Zahlenfeld, Szenario-Polygon dezenter, mehrere Änderungen gleichzeitig)
- [ ] Hinweis bei entarteten Lösungen
- [ ] Präsentation und Demo-Szenarien

## Hinweise

- PuLP ≥ 4 ist nötig (`model.add_variable`, `solve()` gibt ein Objekt mit `status_str` zurück), wie in den Übungen.
- Die Intervalle kommen aus `highspy.getRanging()`. Bei nicht bindenden Constraints setzt `sensitivity.ranges`
  das Intervall selbst auf [Aktivität; ∞) bzw. (−∞; Aktivität], weil HiGHS dort andere Werte liefert.
