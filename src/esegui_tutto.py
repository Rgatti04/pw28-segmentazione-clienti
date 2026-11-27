"""
Esegue l'intera pipeline nell'ordine corretto:
    1. generazione dei dati sintetici   (genera_dati.py)
    2. pulizia e variabili derivate     (prepara_dati.py)
    3. clustering e risultati           (segmenta.py)

Uso:
    python src/esegui_tutto.py          sceglie k automaticamente
    python src/esegui_tutto.py --k 4    forza il numero di gruppi

Poi si avvia la dashboard con:  streamlit run src/dashboard.py
"""

import time

import genera_dati
import prepara_dati
import segmenta


def main():
    inizio = time.time()
    for titolo, fase in [("1/3 Generazione dei dati", genera_dati.main),
                         ("2/3 Pulizia dei dati", prepara_dati.main),
                         ("3/3 Segmentazione", segmenta.main)]:
        print(f"\n=== {titolo} " + "=" * (60 - len(titolo)))
        fase()
    print(f"\nPipeline completata in {time.time() - inizio:.1f} secondi.")
    print("Avvia la dashboard con:  streamlit run src/dashboard.py")


if __name__ == "__main__":
    main()
