"""
Fase 2 - Raccolta dei dati: generatore del dataset sintetico.

Crea i clienti di una startup fittizia di servizi a domicilio on-demand.
Ogni cliente appartiene a uno di quattro profili di comportamento
(molto attivo, occasionale, recente, inattivo), generati con distribuzioni
diverse. I dati sono interamente inventati e non contengono informazioni
personali: l'identificativo e' un codice progressivo.

Il profilo usato per generare ogni cliente viene salvato in un file separato
(profili_simulati.csv) e NON viene mai usato dal clustering: serve solo alla
fine, per verificare se l'algoritmo ha ritrovato la struttura dei dati.

Uscite:
    data/clienti_grezzi.csv    una riga per cliente (dati grezzi)
    data/profili_simulati.csv  profilo di generazione, solo per la validazione
"""

from datetime import timedelta

import numpy as np
import pandas as pd

import config

# Parametri di ogni profilo di comportamento.
#   quota          frazione dei clienti con questo profilo
#   iscrizione     intervallo (in giorni dal lancio) in cui il cliente si iscrive
#   prob_categorie probabilità della categoria preferita, nell'ordine di config.CATEGORIE
#   importo_medio  media e deviazione standard dell'importo per richiesta (EUR)
PROFILI = {
    "Molto attivo": {
        "quota": 0.15,
        "iscrizione": (0, 150),
        "prob_categorie": [0.60, 0.10, 0.10, 0.15, 0.05],
        "importo_medio": (48, 8),
    },
    "Occasionale": {
        "quota": 0.40,
        "iscrizione": (0, 300),
        "prob_categorie": [0.15, 0.35, 0.20, 0.10, 0.20],
        "importo_medio": (95, 20),
    },
    "Recente": {
        "quota": 0.20,
        "iscrizione": (320, 364),
        "prob_categorie": [0.30, 0.20, 0.25, 0.15, 0.10],
        "importo_medio": (55, 15),
    },
    "Inattivo": {
        "quota": 0.25,
        "iscrizione": (0, 180),
        "prob_categorie": [0.25, 0.25, 0.20, 0.15, 0.15],
        "importo_medio": (60, 18),
    },
}


def genera_richieste_e_recency(profilo, anzianita):
    """Restituisce (numero di richieste, giorni dall'ultima richiesta) per un cliente.

    I giorni dall'ultima richiesta non possono superare i giorni trascorsi
    dall'iscrizione (anzianita).
    """
    if profilo == "Molto attivo":
        richieste = np.random.binomial(40, 0.55)            # circa 22 richieste
        giorni = np.random.randint(0, 16)                   # attivo negli ultimi 15 giorni
    elif profilo == "Occasionale":
        richieste = np.random.binomial(10, 0.45)            # circa 4-5 richieste
        giorni = np.random.randint(20, 121)                 # ultima richiesta 1-4 mesi fa
    elif profilo == "Recente":
        richieste = np.random.randint(1, 4)                 # 1-3 richieste
        giorni = np.random.randint(0, anzianita + 1)        # appena iscritto
    else:  # Inattivo
        richieste = np.random.randint(1, 5)                 # 1-4 richieste
        giorni = np.random.randint(150, anzianita + 1)      # fermo da oltre 5 mesi
    richieste = max(int(richieste), 1)                      # ogni cliente ha almeno una richiesta
    giorni = min(int(giorni), anzianita)
    return richieste, giorni


def genera_cliente(profilo):
    """Genera un singolo cliente del profilo indicato e lo restituisce come dizionario."""
    parametri = PROFILI[profilo]
    durata_attivita = (config.DATA_RIFERIMENTO - config.DATA_LANCIO).days

    inizio, fine = parametri["iscrizione"]
    giorno_iscrizione = np.random.randint(inizio, min(fine, durata_attivita) + 1)
    data_iscrizione = config.DATA_LANCIO + timedelta(days=int(giorno_iscrizione))
    anzianita = (config.DATA_RIFERIMENTO - data_iscrizione).days

    richieste, giorni_ultima = genera_richieste_e_recency(profilo, anzianita)

    media, deviazione = parametri["importo_medio"]
    importo_medio = max(np.random.normal(media, deviazione), 20.0)  # minimo 20 EUR a intervento
    importo_totale = round(richieste * importo_medio, 2)

    return {
        "Zona": np.random.choice(config.ZONE, p=config.PROB_ZONE),
        "Data_Iscrizione": data_iscrizione,
        "Num_Richieste": richieste,
        "Importo_Totale": importo_totale,
        "Giorni_Ultima_Richiesta": giorni_ultima,
        "Categoria_Preferita": np.random.choice(config.CATEGORIE, p=parametri["prob_categorie"]),
        "Profilo_Simulato": profilo,
    }


def genera_clienti(n_clienti):
    """Genera n_clienti suddivisi nei profili secondo le quote previste."""
    righe = []
    for profilo, parametri in PROFILI.items():
        quanti = round(n_clienti * parametri["quota"])
        righe.extend(genera_cliente(profilo) for _ in range(quanti))

    clienti = pd.DataFrame(righe)
    # Identificativo progressivo in ordine di iscrizione, come in un gestionale reale
    clienti = clienti.sort_values("Data_Iscrizione", kind="stable").reset_index(drop=True)
    clienti.insert(0, "Id_Cliente", [f"C{i:04d}" for i in range(1, len(clienti) + 1)])
    return clienti


def sporca_dati(clienti):
    """Introduce di proposito alcuni difetti tipici dei dati reali.

    Servono a mostrare la fase di pulizia richiesta dalla traccia:
    - 2% di categorie preferite mancanti;
    - 1% di importi totali mancanti;
    - 4 righe duplicate (come dopo una doppia esportazione dal gestionale).
    """
    clienti = clienti.copy()
    n = len(clienti)

    righe_senza_categoria = np.random.choice(n, size=round(n * 0.02), replace=False)
    clienti.loc[righe_senza_categoria, "Categoria_Preferita"] = np.nan

    righe_senza_importo = np.random.choice(n, size=round(n * 0.01), replace=False)
    clienti.loc[righe_senza_importo, "Importo_Totale"] = np.nan

    righe_duplicate = np.random.choice(n, size=4, replace=False)
    clienti = pd.concat([clienti, clienti.loc[righe_duplicate]], ignore_index=True)
    return clienti


def main():
    np.random.seed(config.SEME)
    config.CARTELLA_DATI.mkdir(parents=True, exist_ok=True)

    clienti = genera_clienti(config.N_CLIENTI)
    clienti = sporca_dati(clienti)

    # Il profilo simulato va in un file a parte: il clustering non lo deve vedere
    profili = clienti[["Id_Cliente", "Profilo_Simulato"]].drop_duplicates()
    profili.to_csv(config.FILE_PROFILI_SIMULATI, index=False)
    clienti.drop(columns="Profilo_Simulato").to_csv(config.FILE_GREZZI, index=False)

    print(f"Generati {clienti['Id_Cliente'].nunique()} clienti ({len(clienti)} righe con i duplicati)")
    print("Clienti per profilo simulato:", profili["Profilo_Simulato"].value_counts().to_dict())
    print(f"Dati grezzi salvati in {config.FILE_GREZZI}")


if __name__ == "__main__":
    main()
