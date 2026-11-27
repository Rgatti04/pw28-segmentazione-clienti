# Dizionario dei dati

Per ogni variabile sono indicati:
- **nome**;
- **definizione**, con unità di misura e valori;
- **tipo**;
- **forma** (strutturato o non strutturato);
- **motivo dell'inclusione**.

Tutti i dati sono **sintetici**: li genera `src/genera_dati.py` con il seme 42 e non contengono informazioni personali. I valori minimi e massimi si riferiscono ai parametri predefiniti di `src/config.py`.

I file seguono la fase dei dati: grezzi, puliti, del modello, di analisi. La forma è **strutturata** per tutte le variabili: tabelle CSV con una riga per cliente e una colonna per variabile.

## 1. Dati grezzi – `data/clienti_grezzi.csv`

Sono 504 righe: 500 clienti più 4 righe duplicate inserite di proposito. Ogni riga è un cliente.

| Nome | Definizione | Tipo | Forma | Motivo dell'inclusione |
|---|---|---|---|---|
| `Id_Cliente` | Codice progressivo in ordine di iscrizione, da `C0001` a `C0500` | Testo | Strutturato | Identifica il cliente senza dati personali e collega i file fra loro |
| `Zona` | Zona dell'area metropolitana: Centro, Nord, Sud, Est, Ovest | Testo (categorica) | Strutturato | Richiesta dalla traccia; filtro della dashboard e descrizione dei gruppi |
| `Data_Iscrizione` | Data di registrazione al servizio, da 01/11/2025 a 31/10/2026, formato `AAAA-MM-GG` | Data | Strutturato | Richiesta dalla traccia; filtro per periodo e calcolo dell'anzianità |
| `Num_Richieste` | Richieste di servizio negli ultimi 12 mesi, da 1 a 30 | Intero | Strutturato | Frequenza (F di RFM): variabile del clustering |
| `Importo_Totale` | Spesa totale negli ultimi 12 mesi in euro, da 30,25 a 1.624,94; 5 valori mancanti | Decimale | Strutturato | Valore economico del cliente; base per l'importo medio |
| `Giorni_Ultima_Richiesta` | Giorni trascorsi dall'ultima richiesta al 31/10/2026, da 0 a 333 | Intero | Strutturato | Recency (R di RFM): variabile del clustering |
| `Categoria_Preferita` | Servizio richiesto più spesso: Pulizie, Piccole riparazioni, Assistenza informatica, Giardinaggio, Traslochi; 10 valori mancanti | Testo (categorica) | Strutturato | Richiesta dalla traccia; filtro della dashboard e descrizione dei gruppi |

## 2. Profili di generazione – `data/profili_simulati.csv`

Sono 500 righe. Questo file **non** è usato dal clustering.

| Nome | Definizione | Tipo | Forma | Motivo dell'inclusione |
|---|---|---|---|---|
| `Id_Cliente` | Come nei dati grezzi | Testo | Strutturato | Collega il profilo al cliente |
| `Profilo_Simulato` | Profilo con cui il generatore ha creato il cliente: Molto attivo, Occasionale, Recente, Inattivo | Testo (categorica) | Strutturato | Verifica finale: confrontare i gruppi trovati con la struttura nota dei dati |

## 3. Dati puliti – `data/clienti_puliti.csv`

Sono 495 righe, dopo la pulizia: duplicati rimossi, categorie mancanti sostituite, record senza importo rimossi. Contiene tutte le variabili dei dati grezzi più tre variabili derivate.

| Nome | Definizione | Tipo | Forma | Motivo dell'inclusione |
|---|---|---|---|---|
| `Categoria_Preferita` | Come nei dati grezzi. I 10 valori mancanti sono sostituiti dalla costante `Non indicata` | Testo (categorica) | Strutturato | Mantiene i clienti senza categoria nell'analisi |
| `Anzianita_Giorni` | Giorni dall'iscrizione al 31/10/2026, da 0 a 364 | Intero (derivata) | Strutturato | Distingue i clienti nuovi; usata per dare il nome ai gruppi, non per il clustering |
| `Importo_Medio` | `Importo_Totale` / `Num_Richieste`, in euro, da 21,56 a 156,88 | Decimale (derivata) | Strutturato | Valore per richiesta (M di RFM): variabile del clustering, poco correlata con la frequenza (−0,25), a differenza dell'importo totale (0,92) |
| `Fascia_Spesa` | Fascia di spesa totale (Bassa, Media, Alta) per terzili, calcolata con `pd.qcut`; 165 clienti per fascia | Categoria (derivata) | Strutturato | Lettura semplice della spesa nelle tabelle e nei filtri |

## 4. Dati del modello – in memoria e in `output/modello_segmentazione.joblib`

| Nome | Definizione | Tipo | Forma | Motivo dell'inclusione |
|---|---|---|---|---|
| Matrice normalizzata | Le tre variabili del clustering trasformate in z-score, (x − media) / deviazione standard: media 0 e deviazione standard 1 | Matrice di decimali, 495 × 3 | Strutturato | Rende confrontabili richieste, euro e giorni nella distanza euclidea di K-Means |
| Modello salvato | Dizionario con scaler (medie e deviazioni standard), K-Means (centroidi), variabili, mappa e nomi dei gruppi, k, motivo della scelta, silhouette, seme, data di addestramento | Oggetto Python serializzato con joblib | Strutturato | Permette alla dashboard di classificare un cliente nuovo senza riaddestrare |

## 5. Dati di analisi – `data/clienti_segmentati.csv`

Sono 495 righe: le variabili dei dati puliti più due.

| Nome | Definizione | Tipo | Forma | Motivo dell'inclusione |
|---|---|---|---|---|
| `Gruppo` | Numero del gruppo assegnato da K-Means, da 1 a k, in ordine di spesa totale media decrescente | Intero | Strutturato | Risultato della segmentazione |
| `Nome_Gruppo` | Nome di marketing del gruppo: Clienti fedeli, Occasionali alto valore, Inattivi, Nuovi clienti, Occasionali | Testo (categorica) | Strutturato | Rende il risultato leggibile e collega ogni gruppo a un'azione di marketing |

## 6. Tabelle di risultato – cartella `output/`

| File | Variabili | Contenuto |
|---|---|---|
| `confronto_k.csv` | `k`, `Inerzia`, `Silhouette` | Misure di qualità per k da 2 a 8 (gomito e silhouette) |
| `profili_gruppi.csv` | `Gruppo`, `Nome_Gruppo`, `Clienti`, `Quota_%`, medie di `Num_Richieste`, `Importo_Medio`, `Importo_Totale`, `Giorni_Ultima_Richiesta` e `Anzianita_Giorni`, `Categoria_Prevalente` | Profilo e numerosità di ogni gruppo del modello finale |
| `profili_k3.csv`, `profili_k4.csv`, `profili_k5.csv` | Come `profili_gruppi.csv` | Profili delle tre configurazioni confrontate |
| `validazione_profili.csv` | `Gruppo_Trovato` e una colonna per ogni profilo simulato | Tabella di contingenza fra gruppi trovati e profili di generazione |
| `report_pulizia.csv` | `Passo`, `Righe` | Righe rimaste dopo ogni passo di pulizia |
