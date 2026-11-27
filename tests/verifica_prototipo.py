"""
Verifiche automatiche del prototipo PW 28.

Da eseguire dalla cartella del progetto, dopo la pipeline:
    python src/esegui_tutto.py
    python tests/verifica_prototipo.py

Controlla tre cose:
1. la normalizzazione coincide con lo z-score calcolato a mano;
2. la classificazione di alcuni clienti nuovi dà il gruppo atteso;
3. la dashboard si avvia senza browser, senza errori, e il modulo
   "Nuovo cliente" restituisce un gruppo.
"""

import sys
from pathlib import Path

import numpy as np

CARTELLA_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(CARTELLA_SRC))

import config  # noqa: E402
import segmenta  # noqa: E402

# (richieste, spesa totale in euro, giorni dall'ultima richiesta) -> gruppo atteso
CASI_NUOVI_CLIENTI = [
    ((3, 180, 30), "Nuovi clienti"),
    ((20, 1000, 5), "Clienti fedeli"),
    ((2, 120, 250), "Inattivi"),
    ((4, 400, 60), "Occasionali alto valore"),
]


def verifica_normalizzazione():
    """Lo scaler deve applicare la formula z = (x - media) / deviazione standard (ddof=0)."""
    clienti = segmenta.carica_puliti()
    _, matrice = segmenta.normalizza(clienti)
    variabili = clienti[config.VARIABILI_CLUSTERING]
    a_mano = (variabili - variabili.mean()) / variabili.std(ddof=0)
    assert np.allclose(matrice, a_mano.to_numpy()), "lo z-score non coincide con il calcolo a mano"
    print("OK  normalizzazione uguale al calcolo a mano")


def verifica_classificazione():
    """I casi di esempio devono finire nel gruppo atteso."""
    modello = segmenta.carica_modello()
    for (richieste, spesa, giorni), atteso in CASI_NUOVI_CLIENTI:
        _, nome = segmenta.classifica_cliente(modello, richieste, spesa, giorni)
        assert nome == atteso, f"{richieste} richieste, {spesa} €, {giorni} giorni: {nome} invece di {atteso}"
        print(f"OK  {richieste} richieste, {spesa} €, {giorni} giorni -> {nome}")


def verifica_dashboard():
    """Avvia la dashboard senza browser e prova il modulo del nuovo cliente."""
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(CARTELLA_SRC / "dashboard.py"), default_timeout=120)
    app.run()
    assert not app.exception, f"la dashboard genera un errore: {app.exception}"
    print("OK  dashboard avviata senza errori")

    pulsante = next(b for b in app.button if b.label == "Classifica il cliente")
    pulsante.click().run()
    assert not app.exception, f"errore nel modulo del nuovo cliente: {app.exception}"
    risposte = [messaggio.value for messaggio in app.success]
    assert any("Nuovi clienti" in r for r in risposte), f"risposta inattesa: {risposte}"
    print("OK  modulo 'Nuovo cliente': il cliente di esempio va nei Nuovi clienti")


def main():
    verifica_normalizzazione()
    verifica_classificazione()
    verifica_dashboard()
    print("Tutte le verifiche sono superate.")


if __name__ == "__main__":
    main()
