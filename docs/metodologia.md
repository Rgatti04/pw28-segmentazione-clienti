# Documentazione metodologica

Questo documento descrive algoritmo, scelte e parametri del prototipo. Installazione e uso sono nel [README](../README.md); il significato di ogni variabile è nel [dizionario dei dati](dizionario_dati.md).

Il lavoro segue le cinque fasi di un progetto di analisi dei dati:

1. comprensione del problema e definizione dei KPI;
2. raccolta dei dati;
3. esplorazione e analisi descrittiva;
4. pre-elaborazione e modellazione;
5. documentazione.

## 1. Problema e KPI

DomiGo, startup fittizia di servizi a domicilio on-demand, vuole smettere di comunicare con tutti i clienti allo stesso modo. Il prototipo deve rispondere a quattro domande:

1. Esistono gruppi di clienti con comportamenti simili? Quanti?
2. Come si descrive ogni gruppo?
3. Quale azione di marketing conviene per ogni gruppo?
4. A quale gruppo appartiene un cliente nuovo?

Il problema è di **apprendimento non supervisionato**: nessun cliente ha un'etichetta di gruppo, e l'algoritmo deve scoprire da solo la struttura dei dati.

Il comportamento si descrive con lo schema **RFM** del marketing (Hughes, 1994):

| Dimensione | Variabile | Significato |
|---|---|---|
| Recency | `Giorni_Ultima_Richiesta` | quanto è recente l'ultima richiesta |
| Frequency | `Num_Richieste` | quante richieste in 12 mesi |
| Monetary | `Importo_Medio` | spesa media per richiesta |

## 2. Pipeline

```
genera_dati.py   ->  data/clienti_grezzi.csv, data/profili_simulati.csv
prepara_dati.py  ->  data/clienti_puliti.csv, output/report_pulizia.csv
segmenta.py      ->  data/clienti_segmentati.csv, output/*.csv, output/*.png,
                     output/modello_segmentazione.joblib
dashboard.py     <-  legge i dati segmentati e il modello salvato
```

`esegui_tutto.py` esegue le prime tre fasi in ordine. Ogni modulo raccoglie le trasformazioni in funzioni e ha un `main()` eseguibile da solo. I nomi dei file seguono la fase dei dati: grezzi, puliti, del modello, di analisi.

## 3. Generazione dei dati sintetici

`genera_dati.py` imposta `np.random.seed(42)` e genera 500 clienti divisi in quattro profili. Per ogni profilo cambiano le distribuzioni:

| Profilo | Quota | Iscrizione (giorni dal lancio) | Richieste in 12 mesi | Giorni dall'ultima richiesta | Importo per richiesta |
|---|---|---|---|---|---|
| Molto attivo | 15% | uniforme 0–150 | `binomial(40, 0.55)`, circa 22 | `randint(0, 16)` | `normal(48, 8)` € |
| Occasionale | 40% | uniforme 0–300 | `binomial(10, 0.45)`, circa 4–5 | `randint(20, 121)` | `normal(95, 20)` € |
| Recente | 20% | uniforme 320–364 | `randint(1, 4)` | da 0 all'anzianità | `normal(55, 15)` € |
| Inattivo | 25% | uniforme 0–180 | `randint(1, 5)` | da 150 all'anzianità | `normal(60, 18)` € |

**Regole comuni**
- Ogni cliente ha almeno una richiesta.
- L'ultima richiesta non può precedere l'iscrizione.
- L'importo per richiesta è di almeno 20 €.
- `Importo_Totale` è il prodotto di numero di richieste e importo per richiesta.
- Zona e categoria preferita si estraggono con `np.random.choice`: la zona con probabilità fisse, la categoria con probabilità che dipendono dal profilo (per esempio, i clienti molto attivi preferiscono le pulizie).

**Difetti introdotti di proposito**, per mostrare la pulizia richiesta dalla traccia:
- 2% di categorie mancanti;
- 1% di importi mancanti;
- 4 righe duplicate.

**Profilo di generazione.** Il profilo di ogni cliente si salva in `profili_simulati.csv`. Il clustering non lo legge mai: serve solo per la validazione (§8).

## 4. Pulizia e variabili derivate

`prepara_dati.py` applica questi passi, nell'ordine:

| Passo | Metodo | Righe |
|---|---|---|
| Dati grezzi | — | 504 |
| Rimozione dei duplicati | `drop_duplicates` | 500 |
| Categoria mancante (10 casi) | sostituzione con la costante `"Non indicata"` | 500 |
| Importo mancante | rimozione del record (`dropna`): l'importo non si può ricostruire | 495 |
| Data di iscrizione | conversione con `pd.to_datetime` | 495 |
| Controlli di coerenza | almeno una richiesta, importi non negativi, ultima richiesta non precedente all'iscrizione | 495 |

Variabili derivate:
- `Importo_Medio` = `Importo_Totale` / `Num_Richieste`;
- `Anzianita_Giorni`: giorni dall'iscrizione al 31/10/2026;
- `Fascia_Spesa`: tre fasce di spesa totale di uguale numerosità, ottenute con `pd.qcut`.

## 5. Scelta delle variabili e normalizzazione

**Variabili usate da K-Means:** `Num_Richieste`, `Importo_Medio`, `Giorni_Ultima_Richiesta`, una per ogni dimensione RFM.

**Variabili escluse**
- `Importo_Totale`: è il prodotto di frequenza e importo medio, ed è molto correlato con `Num_Richieste` (0,92). `Importo_Medio` lo è invece poco (−0,25). Includere l'importo totale conterebbe due volte la frequenza.
- `Anzianita_Giorni`: serve solo dopo il clustering, per dare un nome ai gruppi.
- `Zona` e `Categoria_Preferita`: sono categoriche, mentre K-Means lavora con distanze euclidee. Si usano per i filtri della dashboard e per descrivere i gruppi.

**Normalizzazione z-score**

`z = (x − media) / deviazione standard`, con `StandardScaler` di scikit-learn.

Le tre variabili hanno scale molto diverse: decine di richieste, decine di euro, centinaia di giorni. Senza normalizzazione, la distanza euclidea sarebbe dominata dai giorni.

Lo scaler memorizza media e deviazione standard dei dati di addestramento. In questo modo un cliente nuovo si normalizza con gli stessi valori. Il notebook verifica che il risultato coincida con la formula calcolata a mano in Pandas. Lo scaler usa la deviazione standard della popolazione (`ddof=0`).

## 6. K-Means

K-Means (MacQueen, 1967; Lloyd, 1982) divide *n* punti in *k* gruppi e minimizza l'**inerzia**, cioè la somma delle distanze al quadrato di ogni punto dal centroide del suo gruppo. L'algoritmo procede così:

1. sceglie *k* centroidi iniziali con il metodo *k-means++* (Arthur e Vassilvitskii, 2007), che li distribuisce lontani fra loro;
2. assegna ogni cliente al centroide più vicino;
3. ricalcola ogni centroide come media dei clienti assegnati;
4. ripete i passi 2 e 3 finché le assegnazioni non cambiano più.

Il risultato dipende dai centroidi iniziali. Per questo l'algoritmo si esegue **10 volte** (`n_init=10`) e si tiene la soluzione con l'inerzia più bassa. Il seme è fisso (`random_state=42`), quindi i risultati sono riproducibili.

**Implementazione:** `sklearn.cluster.KMeans` (Pedregosa et al., 2011).

## 7. Scelta del numero di gruppi

Per k da 2 a 8 si calcolano due misure.

**Inerzia e metodo del gomito** (Thorndike, 1953)
- L'inerzia diminuisce sempre all'aumentare di k.
- Il "gomito" è il punto in cui la curva smette di scendere rapidamente.
- Si individua in modo automatico: si riportano k e inerzia fra 0 e 1 e si sceglie il punto della curva più lontano dalla retta che unisce il primo e l'ultimo punto. È un approccio simile a *Kneedle* (Satopää et al., 2011).

**Indice di silhouette** (Rousseeuw, 1987)
- Per ogni cliente *i*:
  - *a(i)* è la distanza media dai clienti del suo gruppo;
  - *b(i)* è la distanza media dai clienti del gruppo più vicino;
  - `s(i) = (b(i) − a(i)) / max(a(i), b(i))`.
- L'indice va da −1 a 1: vicino a 1 il cliente è ben assegnato, vicino a 0 è al confine fra due gruppi, negativo è probabilmente nel gruppo sbagliato.
- La silhouette del modello è la media su tutti i clienti.

**Regola di scelta.** Fra i valori ammessi dalla traccia (3, 4 e 5) si sceglie il k con la silhouette più alta, e lo si confronta con il gomito. Il valore si può anche forzare con `--k`.

| k | Inerzia | Silhouette |
|---|---|---|
| 2 | 899,21 | 0,5085 |
| 3 | 511,01 | 0,4934 |
| **4** | **271,74** | **0,5359** |
| 5 | 222,84 | 0,4693 |
| 6 | 183,84 | 0,4552 |
| 7 | 155,45 | 0,4694 |
| 8 | 138,08 | 0,4303 |

Il gomito e la silhouette massima indicano entrambi **k = 4**.

**Confronto fra le tre configurazioni ammesse** (i profili sono in `output/profili_k3.csv`, `profili_k4.csv` e `profili_k5.csv`):
- **k = 3:** nuovi clienti e occasionali finiscono in un unico gruppo di 295 clienti, e si perde il segmento dei clienti nuovi.
- **k = 4:** quattro gruppi con comportamenti distinti.
- **k = 5:** gli occasionali si dividono in due gruppi che differiscono quasi solo per l'importo, e la silhouette scende.

## 8. Profili, nomi e validazione

**Ordine dei gruppi.** Le etichette di K-Means (0, 1, 2…) sono arbitrarie. I gruppi si rinumerano da 1 a k in ordine di spesa totale media decrescente, così la numerazione resta stabile.

**Nomi di marketing.** Il nome di ogni gruppo viene dal suo centroide normalizzato. Un valore di +0,75 significa tre quarti di deviazione standard sopra la media. Si applica la prima regola vera, in questo ordine:

| Regola sul centroide | Nome |
|---|---|
| Giorni dall'ultima richiesta > +0,75 | Inattivi |
| Numero di richieste > +0,75 | Clienti fedeli |
| Importo medio > +0,75 | Occasionali alto valore |
| Anzianità media del gruppo < 90 giorni | Nuovi clienti |
| Altrimenti | Occasionali |

Se due gruppi ricevono lo stesso nome, si distinguono con un numero. Ogni nome ha una descrizione e un'azione di marketing suggerita, mostrate nella dashboard.

**Validazione con i profili simulati.** Una tabella di contingenza (`pd.crosstab`) confronta i gruppi trovati con i profili di generazione, che il modello non ha mai visto. La **purezza** è la quota di clienti che appartiene al profilo più frequente del proprio gruppo.

| Gruppo trovato | Molto attivo | Occasionale | Recente | Inattivo |
|---|---|---|---|---|
| 1. Clienti fedeli | 73 | 0 | 0 | 0 |
| 2. Occasionali alto valore | 0 | 168 | 3 | 4 |
| 3. Inattivi | 0 | 4 | 0 | 121 |
| 4. Nuovi clienti | 0 | 25 | 97 | 0 |

La purezza è del **92,7%**. Gli errori si concentrano fra occasionali e clienti recenti: alcuni occasionali hanno poche richieste recenti e importi bassi, e con le sole tre variabili RFM non si distinguono dai clienti nuovi.

## 9. Classificazione di un cliente nuovo

`segmenta.classifica_cliente()` riceve tre valori: numero di richieste, importo totale e giorni dall'ultima richiesta. La funzione:

1. calcola l'importo medio;
2. normalizza i valori con lo scaler salvato;
3. assegna il cliente al centroide più vicino (`KMeans.predict`).

Il modello salvato in `modello_segmentazione.joblib` contiene:
- scaler, K-Means e variabili usate;
- mappa e nomi dei gruppi;
- k scelto e motivo della scelta;
- silhouette, seme e data di addestramento.

## 10. Riproducibilità

- I parametri sono tutti in `src/config.py`.
- Il seme 42 fissa sia i dati sia K-Means.
- `requirements.txt` riporta le versioni esatte dei pacchetti.
- Rieseguire la pipeline produce file identici. Fa eccezione solo la data di addestramento nel modello salvato.
- Il notebook verifica di ottenere gli stessi gruppi della pipeline.
- `tests/verifica_prototipo.py` controlla tre cose: lo z-score è uguale al calcolo a mano, quattro clienti di esempio finiscono nel gruppo atteso, la dashboard si avvia senza errori (con `AppTest` di Streamlit).

**Prove di robustezza** (27/11/2026, eseguite su una copia del progetto):

| Prova | Risultato |
|---|---|
| Dati generati con 5 semi diversi (1, 7, 42, 123, 2024) | Sempre k = 4 e gli stessi quattro gruppi; silhouette fra 0,516 e 0,543; purezza fra 90,7% e 93,1% |
| K-Means con `n_init=10` e 10 valori di `random_state` | Sempre la stessa suddivisione (indice di Rand corretto = 1) |
| K-Means con `n_init=1` e 20 valori di `random_state` | Solo 4 volte su 20 la suddivisione del modello finale |
| K-Means senza normalizzazione | Purezza all'80,6%: i giorni dominano la distanza, gli inattivi si dividono in due gruppi e i clienti fedeli si uniscono ai nuovi |

## Limiti e sviluppi

| Limite | Possibile sviluppo |
|---|---|
| Dati simulati: la struttura in gruppi è stata decisa dal generatore | Applicare la pipeline ai dati reali del gestionale, con le stesse colonne |
| Solo variabili numeriche | Includere zona e categoria con la codifica one-hot o usare K-Prototypes, adatto a dati misti |
| K-Means presuppone gruppi compatti e di forma circa sferica | Confrontare con DBSCAN o con un modello a misture gaussiane |
| Fotografia a una data fissa | Riaddestramento periodico, per esempio mensile, e monitoraggio dei clienti che cambiano gruppo |
| Soglie dei nomi fissate a mano | Validarle con il team marketing e misurare l'effetto delle campagne per gruppo |

## Fonti

- Arthur, D., Vassilvitskii, S. (2007). *k-means++: the advantages of careful seeding*. Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms, 1027–1035.
- Hughes, A. M. (1994). *Strategic Database Marketing*. Chicago: Probus Publishing.
- Lloyd, S. P. (1982). *Least squares quantization in PCM*. IEEE Transactions on Information Theory, 28(2), 129–137.
- MacQueen, J. (1967). *Some methods for classification and analysis of multivariate observations*. Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability, 1, 281–297.
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
- Rousseeuw, P. J. (1987). *Silhouettes: a graphical aid to the interpretation and validation of cluster analysis*. Journal of Computational and Applied Mathematics, 20, 53–65.
- Satopää, V., Albrecht, J., Irwin, D., Raghavan, B. (2011). *Finding a "Kneedle" in a haystack: detecting knee points in system behavior*. 31st International Conference on Distributed Computing Systems Workshops, 166–171.
- Thorndike, R. L. (1953). *Who belongs in the family?* Psychometrika, 18(4), 267–276.
- Documentazione di scikit-learn: *Clustering – K-means* e *Silhouette Coefficient*, https://scikit-learn.org/stable/modules/clustering.html
