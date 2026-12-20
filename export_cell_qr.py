# ===== À COLLER EN DERNIÈRE CELLULE DU NOTEBOOK (après la section 16) puis exécuter =====
# Modèle retenu : 3. Régression quantile linéaire + CQR glissante (500 jours)
import json

nom = "3. Régression quantile"

# 1) Coefficients du modèle (appris sur le Train, comme évalué sur le Test)
coefs = {str(q): {k: float(v) for k, v in modeles[nom][q].params.items()} for q in quantiles}

# 2) Ratio ES/VaR calculé sur la Validation (même formule que es_par_ratio)
y_va = decouper(y)[1]
ratio_es = {}
for q in quantiles_es:
    var_va = preds[nom].loc[y_va.index, q]
    jours = (y_va < var_va) & (var_va < 0)
    k = (y_va[jours] / var_va[jours]).mean() if jours.sum() > 0 else 1.0
    ratio_es[str(q)] = float(max(k, 1.0))

params = {
    "modele": "Régression quantile linéaire + CQR glissante",
    "quantiles": quantiles,
    "quantiles_es": quantiles_es,
    "colonnes": colonnes,
    "variables": list(X.columns),
    "fenetre_cqr": 500,
    "coefficients": coefs,
    "ratio_es": ratio_es,
}

Path("deploy_qr").mkdir(exist_ok=True)
json.dump(params, open("deploy_qr/params_qr.json", "w"), indent=2)
df_clean.tail(700).to_csv("deploy_qr/df_clean.csv")      # 700 jours : fenêtre CQR (500) + variables (27)

# 3) Valeurs de contrôle : l'app doit afficher les mêmes chiffres
lendemain = df_clean.index[-1] + pd.offsets.BDay(1)
x_dem = construire_variables(pd.concat([df_clean, pd.DataFrame(index=[lendemain])])).drop(columns=["target_ret"]).iloc[[-1]]
x_c = sm.add_constant(x_dem, has_constant="add")
p_hist = preds[nom]
controle = {}
for q in quantiles:
    brut = float(modeles[nom][q].predict(x_c).iloc[0])
    c = correction_cqr(y.loc[p_hist.index].iloc[-500:], p_hist[q].iloc[-500:], q)
    controle[f"Quantile {q}"] = brut - c
for q in quantiles_es:
    controle[f"ES {q}"] = controle[f"Quantile {q}"] * ratio_es[str(q)]
print(f"Export terminé. Valeurs de contrôle pour le {lendemain.date()} (rendements en %) :")
print(pd.Series(controle).round(3))
