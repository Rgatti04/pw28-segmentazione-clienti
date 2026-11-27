"""
Dashboard interattiva della segmentazione dei clienti (Streamlit).

Avvio:
    streamlit run src/dashboard.py

Richiede che la pipeline sia già stata eseguita (python src/esegui_tutto.py),
perché legge i dati segmentati e il modello salvati nelle cartelle data/ e output/.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # per importare i moduli del progetto

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import config
import segmenta

st.set_page_config(page_title="Segmentazione clienti", page_icon="📊", layout="wide")

VARIABILI_GRAFICO = ["Num_Richieste", "Importo_Medio", "Importo_Totale",
                     "Giorni_Ultima_Richiesta", "Anzianita_Giorni"]


# --- Caricamento dei dati (una sola volta, poi in cache) --------------------

@st.cache_data
def carica_clienti():
    return pd.read_csv(config.FILE_SEGMENTATI, parse_dates=["Data_Iscrizione"])


@st.cache_data
def carica_confronto():
    return pd.read_csv(config.FILE_CONFRONTO_K)


@st.cache_data
def carica_validazione():
    return pd.read_csv(config.FILE_VALIDAZIONE, index_col=0)


@st.cache_resource
def carica_modello():
    return segmenta.carica_modello()


def euro(valore):
    """Formatta un importo all'italiana: 1.234 EUR."""
    return f"{valore:,.0f} €".replace(",", ".")


def descrizione(nome_gruppo):
    """Descrizione e azione di marketing di un gruppo (ignora l'eventuale numero finale)."""
    nome_base = re.sub(r" \d+$", "", nome_gruppo)
    return segmenta.DESCRIZIONI_GRUPPI.get(nome_base, ("", ""))


def mostra(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


# --- Controllo che la pipeline sia stata eseguita --------------------------

if not (config.FILE_SEGMENTATI.exists() and config.FILE_MODELLO.exists()):
    st.error("Risultati non trovati. Esegui prima la pipeline con:  python src/esegui_tutto.py")
    st.stop()

clienti = carica_clienti()
modello = carica_modello()
nomi = modello["nomi"]

# --- Filtri (barra laterale) -----------------------------------------------

st.sidebar.header("Filtri")
zone = st.sidebar.multiselect("Zona", config.ZONE, default=config.ZONE)
data_min = clienti["Data_Iscrizione"].min().date()
data_max = clienti["Data_Iscrizione"].max().date()
periodo = st.sidebar.slider("Periodo di iscrizione", min_value=data_min, max_value=data_max,
                            value=(data_min, data_max), format="DD/MM/YYYY")
categorie_presenti = sorted(clienti["Categoria_Preferita"].unique())
categorie = st.sidebar.multiselect("Categoria di servizio preferita", categorie_presenti,
                                   default=categorie_presenti)
etichette_gruppi = {g: f"{g}. {nomi[g]}" for g in sorted(nomi)}
gruppi = st.sidebar.multiselect("Gruppi", list(etichette_gruppi), default=list(etichette_gruppi),
                                format_func=etichette_gruppi.get)

filtro = (
    clienti["Zona"].isin(zone)
    & clienti["Data_Iscrizione"].dt.date.between(*periodo)
    & clienti["Categoria_Preferita"].isin(categorie)
    & clienti["Gruppo"].isin(gruppi)
)
filtrati = clienti[filtro]

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Modello: K-Means con k = {modello['k']} · silhouette {modello['silhouette']:.3f} · "
    f"seme {modello['seme']} · addestrato il {modello['data_addestramento']}"
)

# --- Intestazione e indicatori ---------------------------------------------

st.title("Segmentazione automatica della clientela")
st.caption(f"{config.NOME_AZIENDA} · servizi a domicilio on-demand · dati sintetici al "
           f"{config.DATA_RIFERIMENTO:%d/%m/%Y}")

if filtrati.empty:
    st.warning("Nessun cliente corrisponde ai filtri selezionati.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Clienti selezionati", f"{len(filtrati)} su {len(clienti)}")
c2.metric("Spesa totale", euro(filtrati["Importo_Totale"].sum()))
c3.metric("Richieste medie per cliente", f"{filtrati['Num_Richieste'].mean():.1f}".replace(".", ","))
c4.metric("Giorni medi dall'ultima richiesta", f"{filtrati['Giorni_Ultima_Richiesta'].mean():.0f}")

scheda_gruppi, scheda_profili, scheda_nuovo, scheda_qualita, scheda_dati = st.tabs(
    ["Gruppi", "Profili dei gruppi", "Nuovo cliente", "Qualità del modello", "Dati"])

# --- Scheda: gruppi (grafico a dispersione) --------------------------------

with scheda_gruppi:
    col_x, col_y = st.columns(2)
    x = col_x.selectbox("Asse orizzontale", VARIABILI_GRAFICO, index=0, format_func=config.ETICHETTE.get)
    y = col_y.selectbox("Asse verticale", VARIABILI_GRAFICO, index=3, format_func=config.ETICHETTE.get)

    sinistra, destra = st.columns([2, 1])
    with sinistra:
        mostra(segmenta.grafico_dispersione(filtrati, modello, x, y))
    with destra:
        conteggi = filtrati["Gruppo"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(4.5, 4.2))
        ax.barh([etichette_gruppi[g] for g in conteggi.index], conteggi.values,
                color=[segmenta.colore_gruppo(g) for g in conteggi.index])
        for i, valore in enumerate(conteggi.values):
            ax.text(valore, i, f" {valore}", va="center")
        ax.invert_yaxis()
        ax.set_xlim(0, conteggi.max() * 1.18)  # spazio per le etichette numeriche
        ax.set_title("Clienti per gruppo")
        ax.set_xlabel("Numero di clienti")
        ax.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        mostra(fig)
    st.caption("Le croci nere sono i centroidi dei gruppi (calcolati su tutti i clienti). "
               "Il clustering usa tre variabili: numero di richieste, importo medio e giorni "
               "dall'ultima richiesta; i grafici ne mostrano due alla volta.")

# --- Scheda: profili --------------------------------------------------------

with scheda_profili:
    profili = segmenta.profila_gruppi(filtrati)
    st.subheader("Profilo medio di ogni gruppo")
    tabella_profili = profili.assign(Nome_Gruppo=profili["Gruppo"].astype(str) + ". " + profili["Nome_Gruppo"])
    st.dataframe(
        tabella_profili.drop(columns="Gruppo").rename(columns={
            "Nome_Gruppo": "Gruppo", "Quota_%": "Quota %",
            "Num_Richieste": "Richieste", "Importo_Medio": "Importo medio €",
            "Importo_Totale": "Spesa totale €", "Giorni_Ultima_Richiesta": "Giorni dall'ultima",
            "Anzianita_Giorni": "Anzianità (giorni)", "Categoria_Prevalente": "Categoria",
        }),
        hide_index=True, width="stretch",
    )
    st.caption("Valori medi per cliente di ogni gruppo. Giorni dall'ultima = giorni dall'ultima richiesta; "
               "anzianità = giorni dall'iscrizione; categoria = servizio preferito più frequente.")

    st.subheader("Quanto ogni gruppo si discosta dalla media")
    centroidi = pd.DataFrame(modello["kmeans"].cluster_centers_, columns=modello["variabili"])
    centroidi.index = [modello["mappa_gruppi"][i] for i in range(len(centroidi))]
    centroidi = centroidi.sort_index()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    larghezza = 0.8 / len(centroidi)
    posizioni = np.arange(len(modello["variabili"]))
    for i, (gruppo, riga) in enumerate(centroidi.iterrows()):
        ax.bar(posizioni + i * larghezza, riga.values, larghezza, color=segmenta.colore_gruppo(gruppo),
               label=etichette_gruppi[gruppo])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(posizioni + larghezza * (len(centroidi) - 1) / 2)
    ax.set_xticklabels([config.ETICHETTE[v] for v in modello["variabili"]])
    ax.set_ylabel("Deviazioni standard dalla media")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    mostra(fig)
    st.caption("Centroidi normalizzati (z-score): 0 = cliente medio, +1 = una deviazione standard sopra la media.")

    st.subheader("Interpretazione per il marketing")
    for gruppo, nome in sorted(nomi.items()):
        if gruppo in profili["Gruppo"].values:
            testo, azione = descrizione(nome)
            with st.expander(f"{gruppo}. {nome}", expanded=True):
                st.markdown(f"**Chi sono:** {testo}  \n**Azione suggerita:** {azione}")

# --- Scheda: nuovo cliente ---------------------------------------------------

with scheda_nuovo:
    st.subheader("A quale gruppo appartiene un nuovo cliente?")
    with st.form("nuovo_cliente"):
        a, b, c = st.columns(3)
        num_richieste = a.number_input("Numero di richieste (12 mesi)", min_value=1, max_value=200, value=3)
        importo_totale = b.number_input("Importo totale speso (€)", min_value=0.0, max_value=50000.0,
                                        value=180.0, step=10.0)
        giorni_ultima = c.number_input("Giorni dall'ultima richiesta", min_value=0, max_value=730, value=30)
        inviato = st.form_submit_button("Classifica il cliente")

    if inviato:
        gruppo, nome = segmenta.classifica_cliente(modello, num_richieste, importo_totale, giorni_ultima)
        testo, azione = descrizione(nome)
        st.success(f"Il cliente appartiene al gruppo **{gruppo}. {nome}**")
        st.markdown(f"**Chi sono:** {testo}  \n**Azione suggerita:** {azione}")
        st.caption(f"Importo medio per richiesta calcolato: {importo_totale / num_richieste:.2f} €".replace(".", ","))

        fig = segmenta.grafico_dispersione(clienti, modello, "Num_Richieste", "Giorni_Ultima_Richiesta")
        fig.axes[0].scatter([num_richieste], [giorni_ultima], marker="*", s=500, color="red",
                            edgecolors="black", label="Nuovo cliente", zorder=5)
        fig.axes[0].legend(fontsize=8)
        grafico, _ = st.columns([2, 1])
        with grafico:
            mostra(fig)

# --- Scheda: qualità del modello ---------------------------------------------

with scheda_qualita:
    confronto = carica_confronto()
    st.markdown(f"**Scelta del numero di gruppi:** {modello['motivo_scelta']}.")
    sinistra, destra = st.columns(2)
    with sinistra:
        mostra(segmenta.grafico_gomito(confronto, modello["k"]))
    with destra:
        mostra(segmenta.grafico_silhouette(confronto, modello["k"]))
    st.dataframe(confronto, hide_index=True)

    immagine = config.CARTELLA_OUTPUT / "silhouette_per_cliente.png"
    if immagine.exists():
        st.image(str(immagine), width=800,
                 caption="Silhouette di ogni cliente: valori vicini a 1 = cliente ben assegnato")

    st.subheader("Verifica con i profili usati per generare i dati")
    validazione = carica_validazione()
    purezza = validazione.max(axis=1).sum() / validazione.values.sum()
    testo_purezza = f"{purezza:.1%}".replace(".", ",")
    st.markdown(f"Il generatore ha creato i clienti con 4 profili, che il clustering **non vede**. "
                f"La tabella mostra quanti clienti di ogni profilo finiscono in ogni gruppo. "
                f"**Purezza: {testo_purezza}** (quota di clienti che appartiene al profilo "
                f"prevalente del proprio gruppo).")
    st.dataframe(validazione, width="stretch")

# --- Scheda: dati --------------------------------------------------------------

with scheda_dati:
    st.dataframe(filtrati, hide_index=True, width="stretch", column_config={
        "Data_Iscrizione": st.column_config.DateColumn("Data_Iscrizione", format="DD/MM/YYYY")})
    st.download_button("Scarica i clienti filtrati (CSV)", filtrati.to_csv(index=False).encode("utf-8"),
                       file_name="clienti_segmentati_filtrati.csv", mime="text/csv")
