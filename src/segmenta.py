"""
Fase 4b - Modellazione: segmentazione dei clienti con K-Means.

Passi:
    1. selezione delle variabili numeriche e normalizzazione z-score
       (ogni variabile ha media 0 e deviazione standard 1);
    2. esecuzione di K-Means per k = 2...8, calcolo dell'inerzia (metodo del gomito)
       e dell'indice di silhouette;
    3. scelta motivata del numero di gruppi fra 3, 4 e 5 e confronto delle configurazioni;
    4. addestramento del modello finale, profilo e nome di ogni gruppo;
    5. validazione: confronto fra i gruppi trovati e i profili usati per generare i dati;
    6. salvataggio di risultati (CSV), grafici (PNG) e modello (per la dashboard).

Uso:
    python src/segmenta.py          sceglie k automaticamente
    python src/segmenta.py --k 4    forza il numero di gruppi
"""

import argparse
from datetime import date

import joblib
import matplotlib

matplotlib.use("Agg")  # salva i grafici su file senza aprire finestre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler

import config

sns.set(style="ticks")
COLORI = sns.color_palette("colorblind")
# Colori dei gruppi scelti fra quelli della palette per daltonici ben distinguibili fra loro
COLORI_GRUPPI = [COLORI[i] for i in (0, 1, 2, 4, 9)]


def colore_gruppo(gruppo):
    """Colore fisso di un gruppo (numerato da 1), uguale in tutti i grafici."""
    return COLORI_GRUPPI[(gruppo - 1) % len(COLORI_GRUPPI)]

# Interpretazione di marketing di ogni tipo di gruppo, usata da report e dashboard
DESCRIZIONI_GRUPPI = {
    "Clienti fedeli": (
        "Richiedono il servizio molto spesso e di recente, con importi per intervento contenuti.",
        "Programma fedeltà, abbonamenti, richiesta di recensioni e passaparola.",
    ),
    "Occasionali alto valore": (
        "Poche richieste ma di importo elevato (interventi impegnativi), ultima richiesta da qualche mese.",
        "Offerte su servizi complementari e promemoria stagionali per aumentare la frequenza.",
    ),
    "Nuovi clienti": (
        "Iscritti da poco, una o due richieste molto recenti.",
        "Percorso di benvenuto e sconto sulla seconda richiesta per trasformarli in clienti abituali.",
    ),
    "Inattivi": (
        "Nessuna richiesta da molti mesi: clienti a rischio di abbandono.",
        "Campagna di riattivazione con offerta dedicata e breve sondaggio sui motivi dell'abbandono.",
    ),
    "Occasionali": (
        "Uso saltuario del servizio, con valori nella media.",
        "Comunicazioni periodiche e promozioni mirate sulla categoria preferita.",
    ),
}


# --- 1. Preparazione --------------------------------------------------------

def carica_puliti():
    """Legge i dati puliti prodotti da prepara_dati.py."""
    return pd.read_csv(config.FILE_PULITI, parse_dates=["Data_Iscrizione"])


def normalizza(clienti):
    """Restituisce (scaler, matrice normalizzata) delle variabili usate dal clustering.

    La normalizzazione z-score (x - media) / deviazione standard rende confrontabili
    grandezze con scale diverse (numero di richieste, euro, giorni): senza di essa
    K-Means, che usa la distanza euclidea, sarebbe dominato dalle variabili più grandi.
    """
    scaler = StandardScaler()
    matrice = scaler.fit_transform(clienti[config.VARIABILI_CLUSTERING])
    return scaler, matrice


# --- 2. Gomito e silhouette ------------------------------------------------

def esegui_kmeans(matrice, k):
    """Esegue K-Means con k gruppi, seme fisso e più inizializzazioni."""
    modello = KMeans(n_clusters=k, n_init=config.N_INIZIALIZZAZIONI, random_state=config.SEME)
    modello.fit(matrice)
    return modello


def valuta_numero_gruppi(matrice):
    """Calcola inerzia e silhouette per ogni k fra K_MIN e K_MAX."""
    righe = []
    for k in range(config.K_MIN, config.K_MAX + 1):
        modello = esegui_kmeans(matrice, k)
        righe.append({
            "k": k,
            "Inerzia": round(modello.inertia_, 2),
            "Silhouette": round(silhouette_score(matrice, modello.labels_), 4),
        })
    return pd.DataFrame(righe)


def trova_gomito(confronto):
    """Individua il 'gomito' della curva dell'inerzia.

    Metodo della distanza massima: si traccia la retta fra il primo e l'ultimo punto
    della curva (con valori riportati fra 0 e 1) e si sceglie il k il cui punto e'
    più lontano da quella retta, cioè dove la curva smette di scendere rapidamente.
    """
    x = (confronto["k"] - confronto["k"].min()) / (confronto["k"].max() - confronto["k"].min())
    y = (confronto["Inerzia"] - confronto["Inerzia"].min()) / (
        confronto["Inerzia"].max() - confronto["Inerzia"].min())
    # retta dal primo punto (0, 1) all'ultimo (1, 0): x + y - 1 = 0
    distanza = (x + y - 1).abs() / np.sqrt(2)
    return int(confronto.loc[distanza.idxmax(), "k"])


def scegli_k(confronto, k_gomito):
    """Sceglie k fra quelli ammessi dalla traccia (3-5) con la silhouette più alta."""
    ammessi = confronto[confronto["k"].isin(config.K_AMMESSI)]
    k_silhouette = int(ammessi.loc[ammessi["Silhouette"].idxmax(), "k"])
    if k_silhouette == k_gomito:
        motivo = f"k = {k_silhouette}: gomito e silhouette massima concordano"
    else:
        motivo = (f"k = {k_silhouette}: silhouette massima fra i valori ammessi "
                  f"(il gomito indica k = {k_gomito})")
    return k_silhouette, motivo


def grafico_gomito(confronto, k_scelto):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(confronto["k"], confronto["Inerzia"], marker="o", color=COLORI[0])
    riga = confronto[confronto["k"] == k_scelto].iloc[0]
    ax.scatter([k_scelto], [riga["Inerzia"]], s=160, facecolors="none", edgecolors=COLORI[3], linewidths=2,
               label=f"k scelto = {k_scelto}")
    ax.set_title("Metodo del gomito")
    ax.set_xlabel("Numero di gruppi (k)")
    ax.set_ylabel("Inerzia (somma delle distanze al quadrato)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def grafico_silhouette(confronto, k_scelto):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colori = [COLORI[3] if k == k_scelto else COLORI[0] for k in confronto["k"]]
    ax.bar(confronto["k"], confronto["Silhouette"], color=colori)
    for k, valore in zip(confronto["k"], confronto["Silhouette"]):
        ax.text(k, valore + 0.005, f"{valore:.3f}", ha="center", fontsize=9)
    ax.set_title("Indice di silhouette al variare di k")
    ax.set_xlabel("Numero di gruppi (k)")
    ax.set_ylabel("Silhouette media (da -1 a 1)")
    ax.set_ylim(0, max(confronto["Silhouette"]) * 1.15)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


# --- 3-4. Modello finale, profili e nomi ------------------------------------

def ordina_gruppi(modello, clienti):
    """Rinumera i gruppi da 1 a k in ordine di spesa totale media decrescente.

    Le etichette di K-Means (0, 1, 2...) sono arbitrarie: ordinarle rende i risultati
    stabili e più facili da leggere.
    """
    spesa = clienti.groupby(modello.labels_)["Importo_Totale"].mean().sort_values(ascending=False)
    return {int(etichetta): posizione + 1 for posizione, etichetta in enumerate(spesa.index)}


def assegna_nomi(modello, mappa_gruppi, clienti):
    """Assegna a ogni gruppo un nome di marketing in base al suo centroide.

    I centroidi sono nello spazio normalizzato: un valore di +0.75 significa
    "tre quarti di deviazione standard sopra la media di tutti i clienti".
    """
    nomi = {}
    anzianita = clienti.groupby(modello.labels_)["Anzianita_Giorni"].mean()
    for etichetta, centro in enumerate(modello.cluster_centers_):
        z = dict(zip(config.VARIABILI_CLUSTERING, centro))
        if z["Giorni_Ultima_Richiesta"] > 0.75:
            nome = "Inattivi"
        elif z["Num_Richieste"] > 0.75:
            nome = "Clienti fedeli"
        elif z["Importo_Medio"] > 0.75:
            nome = "Occasionali alto valore"
        elif anzianita[etichetta] < 90:
            nome = "Nuovi clienti"
        else:
            nome = "Occasionali"
        nomi[mappa_gruppi[etichetta]] = nome

    # Se due gruppi ricevono lo stesso nome, li si distingue con un numero
    visti = {}
    for gruppo in sorted(nomi):
        nome = nomi[gruppo]
        visti[nome] = visti.get(nome, 0) + 1
        if list(nomi.values()).count(nome) > 1:
            nomi[gruppo] = f"{nome} {visti[nome]}"
    return nomi


def profila_gruppi(clienti):
    """Profilo medio, numerosità e categoria più frequente di ogni gruppo."""
    profili = clienti.groupby(["Gruppo", "Nome_Gruppo"]).agg(
        Clienti=("Id_Cliente", "count"),
        Num_Richieste=("Num_Richieste", "mean"),
        Importo_Medio=("Importo_Medio", "mean"),
        Importo_Totale=("Importo_Totale", "mean"),
        Giorni_Ultima_Richiesta=("Giorni_Ultima_Richiesta", "mean"),
        Anzianita_Giorni=("Anzianita_Giorni", "mean"),
        Categoria_Prevalente=("Categoria_Preferita", lambda s: s.mode().iloc[0]),
    ).reset_index()
    profili.insert(3, "Quota_%", (profili["Clienti"] / profili["Clienti"].sum() * 100).round(1))
    return profili.round(1)


def grafico_dispersione(clienti, modello_completo, x, y, ax=None):
    """Grafico a dispersione dei clienti colorati per gruppo, con i centroidi."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 5))
    else:
        fig = ax.figure
    nomi = modello_completo["nomi"]
    for gruppo in sorted(nomi):
        dati = clienti[clienti["Gruppo"] == gruppo]
        ax.scatter(dati[x], dati[y], s=22, alpha=0.75, color=colore_gruppo(gruppo),
                   label=f"{gruppo}. {nomi[gruppo]} ({len(dati)})")
    centroidi = centroidi_originali(modello_completo)
    if x in centroidi.columns and y in centroidi.columns:
        ax.scatter(centroidi[x], centroidi[y], marker="X", s=220, color="black", edgecolors="white",
                   linewidths=1.5, label="Centroidi")
    ax.set_xlabel(config.ETICHETTE.get(x, x))
    ax.set_ylabel(config.ETICHETTE.get(y, y))
    ax.set_title("Gruppi di clienti")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def grafico_silhouette_per_cliente(matrice, gruppi, nomi):
    """Diagramma della silhouette di ogni cliente, raggruppato per gruppo."""
    valori = silhouette_samples(matrice, gruppi)
    media = valori.mean()
    fig, ax = plt.subplots(figsize=(9, 5))
    y_inferiore = 10
    for gruppo in sorted(nomi):
        valori_gruppo = np.sort(valori[gruppi == gruppo])
        y_superiore = y_inferiore + len(valori_gruppo)
        ax.fill_betweenx(np.arange(y_inferiore, y_superiore), 0, valori_gruppo,
                         color=colore_gruppo(gruppo), alpha=0.85,
                         label=f"{gruppo}. {nomi[gruppo]}")
        y_inferiore = y_superiore + 10
    ax.axvline(media, color="black", linestyle="--", label=f"Media = {media:.3f}")
    ax.set_title("Silhouette di ogni cliente per gruppo")
    ax.set_xlabel("Valore di silhouette")
    ax.set_ylabel("Clienti (per gruppo)")
    ax.set_xlim(min(-0.1, valori.min() - 0.05), 1)
    ax.set_yticks([])
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)  # fuori dal grafico
    fig.tight_layout()
    return fig


# --- 5. Validazione ----------------------------------------------------------

def valida_con_profili(clienti):
    """Confronta i gruppi trovati con i profili usati per generare i dati.

    Restituisce la tabella di contingenza e la 'purezza': la quota di clienti che
    appartiene al profilo più frequente del proprio gruppo (1 = corrispondenza perfetta).
    """
    profili = pd.read_csv(config.FILE_PROFILI_SIMULATI)
    unione = clienti.merge(profili, on="Id_Cliente", how="left")
    # righe nell'ordine dei gruppi (1, 2, ...) e colonne in un ordine leggibile
    unione["Gruppo_Trovato"] = unione["Gruppo"].astype(str) + ". " + unione["Nome_Gruppo"]
    tabella = pd.crosstab(unione["Gruppo_Trovato"], unione["Profilo_Simulato"])
    ordine_profili = [p for p in ["Molto attivo", "Occasionale", "Recente", "Inattivo"] if p in tabella.columns]
    tabella = tabella[ordine_profili]
    purezza = tabella.max(axis=1).sum() / tabella.values.sum()
    return tabella, purezza


# --- 6. Uso del modello (anche dalla dashboard) -----------------------------

def centroidi_originali(modello_completo):
    """Centroidi riportati nelle unità di misura originali (richieste, euro, giorni)."""
    valori = modello_completo["scaler"].inverse_transform(modello_completo["kmeans"].cluster_centers_)
    centroidi = pd.DataFrame(valori, columns=modello_completo["variabili"])
    centroidi.index = [modello_completo["mappa_gruppi"][i] for i in range(len(centroidi))]
    return centroidi.sort_index()


def classifica_cliente(modello_completo, num_richieste, importo_totale, giorni_ultima_richiesta):
    """Restituisce (numero del gruppo, nome del gruppo) per un nuovo cliente."""
    if num_richieste < 1:
        raise ValueError("Il cliente deve avere almeno una richiesta.")
    nuovo = pd.DataFrame([{
        "Num_Richieste": num_richieste,
        "Importo_Medio": importo_totale / num_richieste,
        "Giorni_Ultima_Richiesta": giorni_ultima_richiesta,
    }])[modello_completo["variabili"]]
    etichetta = int(modello_completo["kmeans"].predict(modello_completo["scaler"].transform(nuovo))[0])
    gruppo = modello_completo["mappa_gruppi"][etichetta]
    return gruppo, modello_completo["nomi"][gruppo]


def carica_modello():
    return joblib.load(config.FILE_MODELLO)


# --- Programma principale ----------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Segmentazione dei clienti con K-Means")
    parser.add_argument("--k", type=int, choices=config.K_AMMESSI, help="forza il numero di gruppi")
    argomenti = parser.parse_args()

    config.CARTELLA_OUTPUT.mkdir(parents=True, exist_ok=True)
    clienti = carica_puliti()
    scaler, matrice = normalizza(clienti)

    # Gomito e silhouette per k = 2...8
    confronto = valuta_numero_gruppi(matrice)
    k_gomito = trova_gomito(confronto)
    if argomenti.k:
        k, motivo = argomenti.k, f"k = {argomenti.k}: scelto manualmente"
    else:
        k, motivo = scegli_k(confronto, k_gomito)
    confronto.to_csv(config.FILE_CONFRONTO_K, index=False)
    grafico_gomito(confronto, k).savefig(config.CARTELLA_OUTPUT / "gomito.png", dpi=150)
    grafico_silhouette(confronto, k).savefig(config.CARTELLA_OUTPUT / "silhouette.png", dpi=150)

    # Confronto fra le configurazioni ammesse (almeno due, come chiede la traccia)
    for k_alternativo in config.K_AMMESSI:
        modello = esegui_kmeans(matrice, k_alternativo)
        mappa = ordina_gruppi(modello, clienti)
        nomi_alternativi = assegna_nomi(modello, mappa, clienti)
        alternativa = clienti.assign(Gruppo=[mappa[e] for e in modello.labels_])
        alternativa["Nome_Gruppo"] = alternativa["Gruppo"].map(nomi_alternativi)
        profila_gruppi(alternativa).to_csv(config.CARTELLA_OUTPUT / f"profili_k{k_alternativo}.csv", index=False)

    # Modello finale
    kmeans = esegui_kmeans(matrice, k)
    mappa_gruppi = ordina_gruppi(kmeans, clienti)
    nomi = assegna_nomi(kmeans, mappa_gruppi, clienti)
    clienti["Gruppo"] = [mappa_gruppi[e] for e in kmeans.labels_]
    clienti["Nome_Gruppo"] = clienti["Gruppo"].map(nomi)
    silhouette_finale = silhouette_score(matrice, kmeans.labels_)

    modello_completo = {
        "scaler": scaler,
        "kmeans": kmeans,
        "variabili": config.VARIABILI_CLUSTERING,
        "mappa_gruppi": mappa_gruppi,
        "nomi": nomi,
        "k": k,
        "k_gomito": k_gomito,
        "motivo_scelta": motivo,
        "silhouette": round(float(silhouette_finale), 4),
        "data_addestramento": date.today().isoformat(),
        "seme": config.SEME,
    }
    joblib.dump(modello_completo, config.FILE_MODELLO)

    # Risultati e grafici
    clienti.to_csv(config.FILE_SEGMENTATI, index=False, date_format="%Y-%m-%d")
    profili = profila_gruppi(clienti)
    profili.to_csv(config.FILE_PROFILI_GRUPPI, index=False)
    grafico_dispersione(clienti, modello_completo, "Num_Richieste", "Giorni_Ultima_Richiesta").savefig(
        config.CARTELLA_OUTPUT / "dispersione_richieste_recency.png", dpi=150)
    grafico_dispersione(clienti, modello_completo, "Num_Richieste", "Importo_Medio").savefig(
        config.CARTELLA_OUTPUT / "dispersione_richieste_importo.png", dpi=150)
    grafico_silhouette_per_cliente(matrice, clienti["Gruppo"].to_numpy(), nomi).savefig(
        config.CARTELLA_OUTPUT / "silhouette_per_cliente.png", dpi=150)
    plt.close("all")

    tabella, purezza = valida_con_profili(clienti)
    tabella.to_csv(config.FILE_VALIDAZIONE)

    print("Confronto fra i valori di k:")
    print(confronto.to_string(index=False))
    print(f"\nGomito: k = {k_gomito}. Scelta: {motivo}")
    print(f"Silhouette del modello finale: {silhouette_finale:.4f}\n")
    print("Profili dei gruppi:")
    print(profili.to_string(index=False))
    print("\nValidazione - gruppi trovati / profili simulati:")
    print(tabella.to_string())
    print(f"Purezza: {purezza:.1%}")


if __name__ == "__main__":
    main()
