import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="VaR / ES – Marché US", page_icon="📉", layout="wide")

BASE = Path(__file__).parent

st.title("📉 Prévision de la VaR et de l'Expected Shortfall")
st.caption("Régression quantile linéaire + correction CQR glissante (500 jours) · "
           "rendement du marché Mkt-RF (en %) · données Fama-French / FRED")


@st.cache_resource
def charger_params():
    return json.load(open(BASE / "params_qr.json"))


@st.cache_data
def charger_donnees():
    return pd.read_csv(BASE / "df_clean.csv", index_col=0, parse_dates=True).sort_index()


def construire_variables(df, colonnes):
    # Mêmes étapes que la section 4 du notebook (variables du jour J calculées avec J-1)
    f = df.copy()
    f["Mkt_RF_lag1"] = f["Mkt-RF"].shift(1)
    f["Mkt_RF_lag2"] = f["Mkt-RF"].shift(2)
    f["Mkt_RF_lag5"] = f["Mkt-RF"].shift(5)
    f["SMB_lag1"] = f["SMB"].shift(1)
    f["HML_lag1"] = f["HML"].shift(1)
    f["slope_lag1"] = (f["DGS10"] - f["DGS3MO"]).shift(1)
    for w in [5, 10, 22]:
        f[f"vol_{w}d_lag1"] = f["Mkt-RF"].shift(1).rolling(w).std()
    f["target_ret"] = f["Mkt-RF"]
    return f[colonnes]


try:
    params = charger_params()
    df = charger_donnees()
except FileNotFoundError as e:
    st.error(f"Fichier manquant : {e.filename}. Exécute la cellule d'export du notebook "
             "et envoie les fichiers sur GitHub à côté de app.py.")
    st.stop()

quantiles = params["quantiles"]
quantiles_es = params["quantiles_es"]
noms_x = params["variables"]
fenetre = params["fenetre_cqr"]
coef = {q: np.array([params["coefficients"][str(q)][n] for n in ["const"] + noms_x]) for q in quantiles}


def prevision_brute(X):
    # Quantiles du modèle linéaire : constante + variables x coefficients
    M = np.column_stack([np.ones(len(X)), X[noms_x].to_numpy(dtype=float)])
    return pd.DataFrame({q: M @ coef[q] for q in quantiles}, index=X.index)


# ---- Correction CQR glissante : écarts (prévision - réel) sur les 500 derniers jours observés ----
hist = construire_variables(df, params["colonnes"]).dropna()
if len(hist) < fenetre:
    st.error(f"Pas assez de données ({len(hist)} jours) pour la CQR glissante ({fenetre} jours nécessaires).")
    st.stop()
base_hist = prevision_brute(hist[noms_x])
y_hist = hist["target_ret"]
c = {q: float(np.quantile((base_hist[q].iloc[-fenetre:] - y_hist.iloc[-fenetre:]).to_numpy(), 1 - q))
     for q in quantiles}

# ---- Variables du lendemain ----
lendemain = df.index[-1] + pd.offsets.BDay(1)
df_etendu = pd.concat([df, pd.DataFrame(index=[lendemain])])
x_auto = construire_variables(df_etendu, params["colonnes"]).drop(columns=["target_ret"]).iloc[[-1]]

with st.sidebar:
    st.header("Paramètres")
    montant = st.number_input("Valeur du portefeuille", value=1_000_000, step=100_000, min_value=0)
    nb_jours = st.slider("Jours affichés sur le graphique", 30, min(250, len(df)), 120)

zone_resultats = st.container()

st.subheader("Variables utilisées pour la prévision")
manuel = st.toggle("Modifier les variables manuellement (simulation)", value=False)
x = x_auto.copy()
if manuel:
    st.caption("Les valeurs de départ sont celles calculées avec les vraies données. "
               "Change-les pour simuler un scénario (rendements en %, volatilités >= 0).")
    colonnes_ui = st.columns(3)
    for i, nom in enumerate(x_auto.columns):
        val = round(float(x_auto[nom].iloc[0]), 4)
        est_vol = nom.startswith("vol_")
        x[nom] = colonnes_ui[i % 3].number_input(
            nom, value=val, step=0.1, format="%.4f",
            min_value=0.0 if est_vol else None, key=nom)
    if st.button("Réinitialiser les valeurs"):
        for nom in x_auto.columns:
            st.session_state.pop(nom, None)
        st.rerun()
else:
    st.dataframe(x_auto.T.rename(columns={x_auto.index[0]: "valeur"}))

# ---- Prévision : modèle linéaire - correction CQR ----
brut = prevision_brute(x).iloc[0]
prev = {q: float(brut[q]) - c[q] for q in quantiles}
es = {q: prev[q] * params["ratio_es"][str(q)] for q in quantiles_es}

with zone_resultats:
    st.subheader(f"Prévision pour le {lendemain.date()}" + ("  (scénario simulé)" if manuel else ""))
    cols = st.columns(5)
    cols[0].metric("VaR 1 %", f"{prev[0.01]:.2f} %", f"{montant * prev[0.01] / 100:,.0f}", delta_color="off")
    cols[1].metric("VaR 5 %", f"{prev[0.05]:.2f} %", f"{montant * prev[0.05] / 100:,.0f}", delta_color="off")
    cols[2].metric("ES 1 %", f"{es[0.01]:.2f} %", f"{montant * es[0.01] / 100:,.0f}", delta_color="off")
    cols[3].metric("ES 5 %", f"{es[0.05]:.2f} %", f"{montant * es[0.05] / 100:,.0f}", delta_color="off")
    cols[4].metric("Quantile 95 %", f"{prev[0.95]:.2f} %")
    st.info("Lecture : avec 99 % de confiance, la perte du lendemain ne devrait pas dépasser la VaR 1 %. "
            "L'ES est la perte moyenne les jours où la VaR est dépassée. "
            "Le quantile 95 % est le seuil de gain extrême (queue droite).")

with st.expander("Coefficients du modèle et corrections CQR"):
    st.write("Coefficients de la régression quantile linéaire (appris sur 1981-2002)")
    st.dataframe(pd.DataFrame({q: params["coefficients"][str(q)] for q in quantiles}).round(4))
    st.write("Correction CQR glissante du jour (soustraite à la prévision brute)")
    st.dataframe(pd.Series({f"Quantile {q}": round(c[q], 4) for q in quantiles}, name="correction"))

st.subheader("Derniers rendements du marché (%)")
st.line_chart(df["Mkt-RF"].tail(nb_jours))

st.caption(f"Dernière donnée disponible : {df.index[-1].date()}. "
           "Outil pédagogique, ne constitue pas un conseil financier.")
