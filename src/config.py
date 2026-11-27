"""
Parametri comuni del progetto PW 28 - Segmentazione automatica della clientela.

Tutti i valori che influenzano i risultati sono raccolti qui, in un solo punto,
così che il lavoro sia riproducibile: cambiando un parametro e rieseguendo
la pipeline si ottengono nuovi risultati, sempre uguali a parità di parametri.
"""

from datetime import date
from pathlib import Path

# --- Cartelle del progetto -------------------------------------------------
CARTELLA_BASE = Path(__file__).resolve().parent.parent
CARTELLA_DATI = CARTELLA_BASE / "data"
CARTELLA_OUTPUT = CARTELLA_BASE / "output"

# File prodotti nelle diverse fasi (convenzione del corso:
# dati grezzi -> dati pre-elaborati -> dati del modello -> dati di analisi)
FILE_GREZZI = CARTELLA_DATI / "clienti_grezzi.csv"
FILE_PROFILI_SIMULATI = CARTELLA_DATI / "profili_simulati.csv"
FILE_PULITI = CARTELLA_DATI / "clienti_puliti.csv"
FILE_SEGMENTATI = CARTELLA_DATI / "clienti_segmentati.csv"
FILE_CONFRONTO_K = CARTELLA_OUTPUT / "confronto_k.csv"
FILE_PROFILI_GRUPPI = CARTELLA_OUTPUT / "profili_gruppi.csv"
FILE_VALIDAZIONE = CARTELLA_OUTPUT / "validazione_profili.csv"
FILE_MODELLO = CARTELLA_OUTPUT / "modello_segmentazione.joblib"

# --- Riproducibilità ------------------------------------------------------
SEME = 42  # seme pseudo-casuale usato con np.random.seed e da K-Means

# --- Contesto della startup fittizia ---------------------------------------
NOME_AZIENDA = "DomiGo (startup fittizia)"
DATA_LANCIO = date(2025, 11, 1)        # avvio del servizio
DATA_RIFERIMENTO = date(2026, 10, 31)  # data di estrazione dei dati
N_CLIENTI = 500                        # la traccia chiede 300-600 record

ZONE = ["Centro", "Nord", "Sud", "Est", "Ovest"]
PROB_ZONE = [0.30, 0.20, 0.15, 0.20, 0.15]

CATEGORIE = [
    "Pulizie",
    "Piccole riparazioni",
    "Assistenza informatica",
    "Giardinaggio",
    "Traslochi",
]

# --- Variabili usate dal clustering ----------------------------------------
# Frequenza, valore e "freschezza" del cliente (schema RFM del marketing)
VARIABILI_CLUSTERING = [
    "Num_Richieste",
    "Importo_Medio",
    "Giorni_Ultima_Richiesta",
]

# Nomi leggibili usati in grafici e dashboard
ETICHETTE = {
    "Num_Richieste": "Numero di richieste (12 mesi)",
    "Importo_Medio": "Importo medio per richiesta (EUR)",
    "Importo_Totale": "Importo totale speso (EUR)",
    "Giorni_Ultima_Richiesta": "Giorni dall'ultima richiesta",
    "Anzianita_Giorni": "Giorni dall'iscrizione",
}

# --- Scelta del numero di gruppi -------------------------------------------
K_MIN, K_MAX = 2, 8          # intervallo esplorato con gomito e silhouette
K_AMMESSI = (3, 4, 5)        # la traccia chiede 3-5 gruppi
N_INIZIALIZZAZIONI = 10      # ripetizioni di K-Means con centroidi iniziali diversi
