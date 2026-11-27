# Segmentazione automatica della clientela

Prototipo di **segmentazione dei clienti con K-Means** per un'azienda digitale di servizi, con dashboard interattiva in Streamlit.

Project Work del corso di laurea L-31 *Informatica per le aziende digitali*, Tema 6: *Intelligenza Artificiale e Machine Learning per i processi aziendali*.

L'azienda è **DomiGo**, una startup fittizia di servizi a domicilio on-demand: pulizie, piccole riparazioni, assistenza informatica, giardinaggio e traslochi, in cinque zone di un'area metropolitana. I dati sono **sintetici** e non contengono informazioni personali.

![Gruppi di clienti](output/dispersione_richieste_recency.png)

## Cosa fa

1. **Genera** un dataset sintetico di 500 clienti con quattro profili di comportamento (molto attivi, occasionali, recenti, inattivi). Inserisce di proposito qualche difetto: valori mancanti e righe duplicate.
2. **Pulisce** i dati e calcola le variabili derivate.
3. **Segmenta** i clienti con K-Means su tre variabili ispirate allo schema RFM: frequenza, importo medio e giorni dall'ultima richiesta. Il numero di gruppi si sceglie con il metodo del gomito e l'indice di silhouette, confrontando k = 3, 4 e 5.
4. **Mostra** i risultati in una dashboard. Ci sono filtri, profili dei gruppi, un suggerimento di marketing per ogni gruppo e la classificazione di un cliente nuovo.

Il risultato con i parametri predefiniti è di **4 gruppi**, con silhouette 0,536:

| Gruppo | Clienti | Richieste medie | Importo medio | Giorni dall'ultima richiesta |
|---|---|---|---|---|
| 1. Clienti fedeli | 73 | 21,8 | 48,8 € | 7,6 |
| 2. Occasionali alto valore | 175 | 4,5 | 100,3 € | 71,8 |
| 3. Inattivi | 125 | 2,7 | 58,0 € | 209,4 |
| 4. Nuovi clienti | 122 | 2,4 | 55,4 € | 21,0 |

## Requisiti

- **Python 3.13**. Il progetto è stato sviluppato e verificato con Python 3.13.1 su Windows 10.
- Circa 500 MB di spazio per l'ambiente virtuale.
- **Solo su Windows: un percorso breve.** Streamlit contiene file annidati molto in profondità. Se il percorso della cartella `.venv` supera circa 100 caratteri, l'installazione fallisce per il limite di 260 caratteri di Windows. Conviene usare una cartella come `D:\progetti\pw28-segmentazione-clienti`, oppure attivare i [percorsi lunghi di Windows](https://learn.microsoft.com/windows/win32/fileio/maximum-file-path-limitation).

## Installazione

L'installazione richiede circa 3 minuti. Dalla cartella del progetto, su Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Su macOS o Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Esecuzione

**1. Pipeline completa.** Genera i dati, li pulisce, esegue il clustering e salva i risultati. Dura pochi secondi.

```
python src/esegui_tutto.py
```

**2. Dashboard.** Si apre nel browser all'indirizzo http://localhost:8501.

```
streamlit run src/dashboard.py
```

**3. Notebook di analisi esplorativa (facoltativo).** Il notebook è già salvato con i risultati, quindi si può anche solo leggere.

```
jupyter notebook notebook/analisi_esplorativa.ipynb
```

Le fasi si possono eseguire anche una alla volta, nell'ordine indicato:

```
python src/genera_dati.py
python src/prepara_dati.py
python src/segmenta.py
```

**4. Verifiche automatiche (facoltative).** Dopo la pipeline, controllano tre cose: la normalizzazione è uguale al calcolo a mano, alcuni clienti di esempio finiscono nel gruppo atteso, la dashboard si avvia senza errori. Durano circa 10 secondi.

```
python tests/verifica_prototipo.py
```

## Parametri

Tutti i parametri che influenzano i risultati sono in [`src/config.py`](src/config.py). A parità di parametri, i risultati sono sempre identici.

| Parametro | Valore | Significato |
|---|---|---|
| `SEME` | 42 | Seme pseudo-casuale di generazione dei dati e di K-Means |
| `N_CLIENTI` | 500 | Numero di clienti generati (la traccia chiede 300–600) |
| `DATA_LANCIO`, `DATA_RIFERIMENTO` | 01/11/2025, 31/10/2026 | Periodo coperto dai dati |
| `VARIABILI_CLUSTERING` | `Num_Richieste`, `Importo_Medio`, `Giorni_Ultima_Richiesta` | Variabili usate da K-Means |
| `K_MIN`, `K_MAX` | 2, 8 | Valori di k esplorati con gomito e silhouette |
| `K_AMMESSI` | 3, 4, 5 | Valori fra cui si sceglie k (la traccia chiede 3–5 gruppi) |
| `N_INIZIALIZZAZIONI` | 10 | Esecuzioni di K-Means con centroidi iniziali diversi |

Il numero di gruppi si può anche forzare da riga di comando:

```
python src/esegui_tutto.py --k 5
```

## Struttura del progetto

```
pw28-segmentazione-clienti/
├── README.md                  questo file (documentazione di prodotto)
├── requirements.txt           pacchetti con le versioni esatte
├── src/
│   ├── config.py              parametri comuni
│   ├── genera_dati.py         fase 2: generazione del dataset sintetico
│   ├── prepara_dati.py        fase 4a: pulizia e variabili derivate
│   ├── segmenta.py            fase 4b: normalizzazione, K-Means, scelta di k, risultati
│   ├── esegui_tutto.py        esegue le tre fasi in ordine
│   └── dashboard.py           dashboard Streamlit
├── tests/
│   └── verifica_prototipo.py  verifiche automatiche (normalizzazione, classificazione, dashboard)
├── notebook/
│   └── analisi_esplorativa.ipynb   esplorazione dei dati e scelta di k, commentate
├── data/                      dati, dalla fase grezza a quella di analisi
├── output/                    tabelle, grafici e modello salvato
└── docs/
    ├── metodologia.md         algoritmo, scelte e parametri (documentazione metodologica)
    ├── dizionario_dati.md     dizionario dei dati
    └── screenshot/            immagini della dashboard
```

## File prodotti

| File | Contenuto |
|---|---|
| `data/clienti_grezzi.csv` | Dati grezzi, con i difetti introdotti di proposito |
| `data/profili_simulati.csv` | Profilo di generazione di ogni cliente: serve solo per la verifica finale |
| `data/clienti_puliti.csv` | Dati puliti con le variabili derivate |
| `data/clienti_segmentati.csv` | Dati di analisi: ogni cliente con il suo gruppo |
| `output/confronto_k.csv` | Inerzia e silhouette per k da 2 a 8 |
| `output/profili_gruppi.csv` | Profilo medio e numerosità di ogni gruppo |
| `output/profili_k3.csv`, `_k4`, `_k5` | Profili delle tre configurazioni confrontate |
| `output/validazione_profili.csv` | Gruppi trovati confrontati con i profili simulati |
| `output/report_pulizia.csv` | Righe rimaste dopo ogni passo di pulizia |
| `output/*.png` | Grafici: gomito, silhouette, dispersione, silhouette per cliente |
| `output/modello_segmentazione.joblib` | Modello salvato (scaler e K-Means), usato dalla dashboard |

I file in `data/` e `output/` sono inclusi nel repository, così i risultati si possono consultare senza eseguire nulla. La pipeline li ricrea identici.

## Manuale della dashboard

**Barra laterale: filtri.** Zona, periodo di iscrizione, categoria di servizio preferita e gruppi. Tutti gli indicatori, i grafici e le tabelle si aggiornano sui clienti selezionati. In fondo alla barra ci sono k, silhouette, seme e data di addestramento del modello.

**Indicatori.** In alto: clienti selezionati, spesa totale, richieste medie per cliente e giorni medi dall'ultima richiesta.

**Schede**

| Scheda | Contenuto |
|---|---|
| Gruppi | Grafico a dispersione su due variabili, scelte dai due menu, con i centroidi; numero di clienti per gruppo |
| Profili dei gruppi | Tabella dei valori medi; grafico dei centroidi normalizzati, cioè quanto ogni gruppo si discosta dalla media; interpretazione e azione di marketing suggerita per ogni gruppo |
| Nuovo cliente | Si inseriscono numero di richieste, importo totale e giorni dall'ultima richiesta. **Classifica il cliente** restituisce il gruppo e lo mostra come stella rossa sul grafico |
| Qualità del modello | Motivo della scelta di k, grafici del gomito e della silhouette, silhouette di ogni cliente, confronto con i profili simulati e purezza |
| Dati | Tabella dei clienti filtrati e pulsante per scaricarli in CSV |

![Dashboard](docs/screenshot/dashboard_gruppi.png)

## Documentazione

- [`docs/metodologia.md`](docs/metodologia.md): come funzionano generazione dei dati, pulizia, K-Means, scelta di k e validazione, con le fonti.
- [`docs/dizionario_dati.md`](docs/dizionario_dati.md): ogni variabile con definizione, tipo, forma e motivo dell'inclusione.

## Limiti

Il prototipo lavora su dati simulati. Il clustering usa solo variabili numeriche: zona e categoria descrivono i gruppi, ma non entrano nel modello. Il modello va riaddestrato quando arrivano dati nuovi. Le possibili estensioni sono descritte in [`docs/metodologia.md`](docs/metodologia.md#limiti-e-sviluppi).
