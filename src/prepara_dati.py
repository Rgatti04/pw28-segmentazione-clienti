"""
Fase 4a - Pre-elaborazione: pulizia dei dati grezzi e variabili derivate.

Passi, nell'ordine:
    1. rimozione delle righe duplicate;
    2. valori mancanti della categoria preferita -> sostituiti con la costante "Non indicata";
    3. valori mancanti dell'importo totale -> rimozione del record (dropna),
       perché l'importo non si può ricostruire in modo affidabile;
    4. conversione della data di iscrizione in tipo data;
    5. controlli di coerenza (almeno una richiesta, importi non negativi,
       ultima richiesta non precedente all'iscrizione);
    6. variabili derivate: importo medio per richiesta, giorni dall'iscrizione,
       fascia di spesa.

Ingresso:  data/clienti_grezzi.csv
Uscite:    data/clienti_puliti.csv, output/report_pulizia.csv
"""

import pandas as pd

import config

CATEGORIA_MANCANTE = "Non indicata"


def carica_grezzi():
    """Legge i dati grezzi e stampa una prima esplorazione."""
    clienti = pd.read_csv(config.FILE_GREZZI)
    print("Dimensioni dei dati grezzi:", clienti.shape)
    print("Valori mancanti per colonna:")
    print(clienti.isnull().sum().to_string())
    return clienti


def pulisci(clienti):
    """Applica i passi di pulizia e restituisce (dati puliti, registro dei passi)."""
    registro = [("Righe nei dati grezzi", len(clienti))]

    clienti = clienti.drop_duplicates().reset_index(drop=True)
    registro.append(("Dopo la rimozione dei duplicati", len(clienti)))

    mancanti = clienti["Categoria_Preferita"].isnull().sum()
    clienti["Categoria_Preferita"] = clienti["Categoria_Preferita"].fillna(CATEGORIA_MANCANTE)
    registro.append((f"Categorie mancanti sostituite con '{CATEGORIA_MANCANTE}': {mancanti}", len(clienti)))

    clienti = clienti.dropna(subset=["Importo_Totale"]).reset_index(drop=True)
    registro.append(("Dopo la rimozione dei record senza importo", len(clienti)))

    clienti["Data_Iscrizione"] = pd.to_datetime(clienti["Data_Iscrizione"])
    data_riferimento = pd.Timestamp(config.DATA_RIFERIMENTO)
    clienti["Anzianita_Giorni"] = (data_riferimento - clienti["Data_Iscrizione"]).dt.days

    coerenti = (
        (clienti["Num_Richieste"] >= 1)
        & (clienti["Importo_Totale"] >= 0)
        & (clienti["Giorni_Ultima_Richiesta"] <= clienti["Anzianita_Giorni"])
    )
    clienti = clienti[coerenti].reset_index(drop=True)
    registro.append(("Dopo i controlli di coerenza", len(clienti)))

    return clienti, registro


def aggiungi_variabili_derivate(clienti):
    """Calcola le variabili usate dall'analisi a partire da quelle raccolte."""
    clienti = clienti.copy()
    clienti["Importo_Medio"] = (clienti["Importo_Totale"] / clienti["Num_Richieste"]).round(2)
    # Discretizzazione per quantili (pd.qcut): tre fasce di spesa totale di uguale numerosità
    clienti["Fascia_Spesa"] = pd.qcut(clienti["Importo_Totale"], 3, labels=["Bassa", "Media", "Alta"])
    return clienti


def main():
    config.CARTELLA_OUTPUT.mkdir(parents=True, exist_ok=True)

    grezzi = carica_grezzi()
    puliti, registro = pulisci(grezzi)
    puliti = aggiungi_variabili_derivate(puliti)

    puliti.to_csv(config.FILE_PULITI, index=False, date_format="%Y-%m-%d")
    pd.DataFrame(registro, columns=["Passo", "Righe"]).to_csv(
        config.CARTELLA_OUTPUT / "report_pulizia.csv", index=False
    )

    print("\nRegistro della pulizia:")
    for passo, righe in registro:
        print(f"  {passo:<70} {righe:>4}")
    print("\nStatistiche descrittive dei dati puliti:")
    print(puliti.describe().round(2).to_string())
    print(f"\nDati puliti salvati in {config.FILE_PULITI}")


if __name__ == "__main__":
    main()
