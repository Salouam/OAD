"""Application d'aide à la décision multicritère.
Lancer avec :  python -m streamlit run app.py
"""
from itertools import combinations

import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------------------- Méthodes
# X : matrice (alternatives x critères), w : poids (somme = 1),
# benef : True si le critère est à maximiser.

def normaliser_ratio(X, benef):
    return np.where(benef, X / X.max(axis=0), X.min(axis=0) / X)


def somme_ponderee(X, w, benef):
    return normaliser_ratio(X, benef) @ w


def produit_pondere(X, w, benef):
    return np.prod(normaliser_ratio(X, benef) ** w, axis=1)


def topsis(X, w, benef):
    V = X / np.sqrt((X ** 2).sum(axis=0)) * w
    ideal = np.where(benef, V.max(axis=0), V.min(axis=0))
    pire = np.where(benef, V.min(axis=0), V.max(axis=0))
    d_plus = np.sqrt(((V - ideal) ** 2).sum(axis=1))
    d_moins = np.sqrt(((V - pire) ** 2).sum(axis=1))
    total = d_plus + d_moins
    return np.divide(d_moins, total, out=np.ones_like(total), where=total > 0)


def vikor(X, w, benef, v=0.5):
    """Retourne S, R, Q. Le meilleur est le Q le plus PETIT."""
    f_best = np.where(benef, X.max(axis=0), X.min(axis=0))
    f_worst = np.where(benef, X.min(axis=0), X.max(axis=0))
    ecart = f_best - f_worst
    D = w * np.divide(f_best - X, ecart, out=np.zeros_like(X), where=ecart != 0)
    S, R = D.sum(axis=1), D.max(axis=1)

    def etendre(a):
        e = a.max() - a.min()
        return (a - a.min()) / e if e > 1e-12 else np.zeros_like(a)

    return S, R, v * etendre(S) + (1 - v) * etendre(R)


def electre1(X, w, benef, seuil_c=0.6, seuil_d=0.4):
    """Retourne les matrices de concordance, discordance et surclassement."""
    Y = np.where(benef, X, -X)
    etendue = np.ptp(Y, axis=0)
    etendue[etendue == 0] = 1
    n = len(X)
    C, D = np.zeros((n, n)), np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            if a != b:
                C[a, b] = w[Y[a] >= Y[b]].sum()
                D[a, b] = max(0, ((Y[b] - Y[a]) / etendue).max())
    S = (C >= seuil_c - 1e-9) & (D <= seuil_d + 1e-9)
    np.fill_diagonal(S, False)
    return C, D, S


def promethee2(X, w, benef, fonction="Usuelle"):
    """Retourne les flux positif, négatif et net."""
    Y = np.where(benef, X, -X)
    d = Y[:, None, :] - Y[None, :, :]
    if fonction == "Usuelle":
        P = (d > 0).astype(float)
    else:  # linéaire, seuil p = étendue du critère
        p = np.ptp(Y, axis=0)
        p[p == 0] = 1
        P = np.clip(d / p, 0, 1)
    pi = P @ w
    n = len(X)
    plus = pi.sum(axis=1) / (n - 1)
    moins = pi.sum(axis=0) / (n - 1)
    return plus, moins, plus - moins


def ahp_poids(M):
    """Poids et ratio de cohérence d'une matrice de comparaison par paires."""
    n = len(M)
    valeurs, vecteurs = np.linalg.eig(M)
    i = np.argmax(valeurs.real)
    w = np.abs(vecteurs[:, i].real)
    w /= w.sum()
    if n <= 2:
        return w, 0.0
    RI = {3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
    ci = (valeurs[i].real - n) / (n - 1)
    return w, max(0.0, ci / RI.get(n, 1.49))


def rang(scores, croissant=False):
    return pd.Series(np.round(scores, 9)).rank(ascending=croissant, method="min").astype(int).values


# ---------------------------------------------------------------- Interface

def lire_csv(fichier):
    df = pd.read_csv(fichier, sep=None, engine="python", encoding="utf-8-sig")
    df = df.rename(columns={df.columns[0]: "Alternative"})
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "."), errors="coerce")
    return df


def initialiser(matrice, criteres):
    st.session_state.base = matrice
    st.session_state.criteres0 = criteres
    st.session_state.version = st.session_state.get("version", 0) + 1


def exemple():
    initialiser(
        pd.DataFrame({"Alternative": ["Fournisseur A", "Fournisseur B", "Fournisseur C"],
                      "Prix": [100.0, 120.0, 90.0],
                      "Qualité": [7.0, 9.0, 6.0],
                      "Délai": [5.0, 4.0, 8.0]}),
        pd.DataFrame({"Critère": ["Prix", "Qualité", "Délai"],
                      "Sens": ["Min", "Max", "Min"],
                      "Poids": [50.0, 30.0, 20.0]}),
    )


def afficher_classement(noms, colonnes, rangs):
    df = pd.DataFrame({"Alternative": noms, **colonnes, "Rang": rangs}).sort_values("Rang")
    st.dataframe(df, hide_index=True, width="stretch")
    meilleurs = ", ".join(df.loc[df["Rang"] == 1, "Alternative"])
    st.success(f"Meilleur choix : {meilleurs}")


def main():
    st.set_page_config(page_title="Choix multicritères", layout="wide")
    st.title("Aide à la décision multicritère")

    if "base" not in st.session_state:
        exemple()

    with st.sidebar:
        st.header("Données")
        fichier = st.file_uploader("Importer un CSV", type="csv",
                                   help="1re colonne : alternatives. Autres colonnes : critères.")
        if fichier is not None and st.session_state.get("fichier") != fichier.file_id:
            df = lire_csv(fichier)
            crits = list(df.columns[1:])
            initialiser(df, pd.DataFrame({"Critère": crits, "Sens": "Max",
                                          "Poids": round(100 / max(len(crits), 1), 2)}))
            st.session_state.fichier = fichier.file_id
        if st.button("Recharger l'exemple"):
            exemple()

    version = st.session_state.version

    st.subheader("1. Critères")
    criteres = st.data_editor(
        st.session_state.criteres0, key=f"crit{version}", num_rows="dynamic", hide_index=True,
        column_config={"Sens": st.column_config.SelectboxColumn(options=["Max", "Min"], required=True),
                       "Poids": st.column_config.NumberColumn(min_value=0.0)},
    )
    criteres = criteres.dropna(subset=["Critère"])
    noms_c = [str(c).strip() for c in criteres["Critère"]]
    if len(noms_c) < 2 or len(set(noms_c)) != len(noms_c) or "" in noms_c or "Alternative" in noms_c:
        st.warning("Il faut au moins 2 critères, avec des noms différents.")
        return

    st.subheader("2. Matrice de décision")
    # Si la liste des critères change, on reconstruit le tableau en gardant les valeurs saisies.
    signature = (version, tuple(noms_c))
    if st.session_state.get("signature") != signature:
        ancien = st.session_state.get("matrice")
        if ancien is None or st.session_state.get("signature", (None,))[0] != version:
            ancien = st.session_state.base
        nouveau = ancien.reindex(columns=["Alternative", *noms_c])
        nouveau[noms_c] = nouveau[noms_c].astype(float)
        st.session_state.affichee = nouveau.reset_index(drop=True)
        st.session_state.signature = signature
    matrice = st.data_editor(st.session_state.affichee, key=f"mat{signature}",
                             num_rows="dynamic", hide_index=True, width="stretch")
    st.session_state.matrice = matrice

    matrice = matrice.dropna(how="all")
    if len(matrice) < 2 or matrice.isna().any().any():
        st.warning("Saisissez au moins 2 alternatives et remplissez toutes les cases.")
        return
    X = matrice[noms_c].to_numpy(dtype=float)
    if (X <= 0).any():
        st.warning("Toutes les valeurs doivent être strictement positives.")
        return
    noms = matrice["Alternative"].astype(str).tolist()
    benef = (criteres["Sens"] != "Min").to_numpy()

    st.subheader("3. Poids")
    mode = st.radio("Méthode de pondération", ["Saisie directe", "AHP (comparaison par paires)"],
                    horizontal=True)
    if mode == "Saisie directe":
        w = criteres["Poids"].fillna(0).to_numpy(dtype=float)
        if w.sum() <= 0:
            st.warning("Donnez des poids positifs dans le tableau des critères.")
            return
        w = w / w.sum()
    else:
        echelle = [f"1/{k}" for k in range(9, 1, -1)] + [str(k) for k in range(1, 10)]
        M = np.ones((len(noms_c), len(noms_c)))
        st.caption("1 = même importance, 9 = le premier est extrêmement plus important, "
                   "1/9 = le second est extrêmement plus important.")
        for i, j in combinations(range(len(noms_c)), 2):
            v = st.select_slider(f"{noms_c[i]}  par rapport à  {noms_c[j]}", echelle, value="1",
                                 key=f"ahp_{noms_c[i]}_{noms_c[j]}")
            val = 1 / int(v[2:]) if "/" in v else int(v)
            M[i, j], M[j, i] = val, 1 / val
        w, rc = ahp_poids(M)
        if len(noms_c) > 10:
            st.warning("Au-delà de 10 critères, le ratio de cohérence est approximatif.")
        if rc <= 0.10:
            st.info(f"Ratio de cohérence = {rc:.3f} (acceptable)")
        else:
            st.error(f"Ratio de cohérence = {rc:.3f} > 0,10 : revoyez vos comparaisons.")
    st.dataframe(pd.DataFrame([w * 100], columns=noms_c).round(2).add_suffix(" (%)"), hide_index=True)

    st.subheader("4. Résultats")
    onglets = st.tabs(["Somme pondérée", "Produit pondéré", "TOPSIS", "VIKOR",
                       "ELECTRE I", "PROMETHEE II", "Comparaison"])
    rangs = {}

    with onglets[0]:
        s = somme_ponderee(X, w, benef)
        rangs["Somme pondérée"] = rang(s)
        afficher_classement(noms, {"Score": s.round(4)}, rangs["Somme pondérée"])
    with onglets[1]:
        s = produit_pondere(X, w, benef)
        rangs["Produit pondéré"] = rang(s)
        afficher_classement(noms, {"Score": s.round(4)}, rangs["Produit pondéré"])
    with onglets[2]:
        s = topsis(X, w, benef)
        rangs["TOPSIS"] = rang(s)
        afficher_classement(noms, {"Proximité à l'idéal": s.round(4)}, rangs["TOPSIS"])
    with onglets[3]:
        v = st.slider("Paramètre de compromis v", 0.0, 1.0, 0.5, 0.05)
        S, R, Q = vikor(X, w, benef, v)
        rangs["VIKOR"] = rang(Q, croissant=True)
        afficher_classement(noms, {"S": S.round(4), "R": R.round(4), "Q": Q.round(4)}, rangs["VIKOR"])
        st.caption("Le plus petit Q est le meilleur. Les conditions d'acceptabilité du "
                   "compromis (avantage et stabilité) ne sont pas vérifiées ici.")
    with onglets[4]:
        sc = st.slider("Seuil de concordance", 0.5, 1.0, 0.6, 0.05)
        sd = st.slider("Seuil de discordance", 0.0, 1.0, 0.4, 0.05)
        C, D, S = electre1(X, w, benef, sc, sd)
        for titre, M_ in [("Concordance", C), ("Discordance", D)]:
            st.write(titre)
            st.dataframe(pd.DataFrame(M_, index=noms, columns=noms).round(3))
        st.write("Surclassement (ligne surclasse colonne)")
        st.dataframe(pd.DataFrame(np.where(S, "Oui", ""), index=noms, columns=noms))
        noyau = [noms[i] for i in range(len(noms)) if not S[:, i].any()]
        st.info("Alternatives non surclassées : " + (", ".join(noyau) if noyau else "aucune (cycle)"))
        net = S.sum(axis=1) - S.sum(axis=0)
        rangs["ELECTRE I (indicatif)"] = rang(net)
        st.caption("ELECTRE I sert à sélectionner. Le rang du tableau Comparaison "
                   "(surclassements donnés moins reçus) est seulement indicatif.")
    with onglets[5]:
        f = st.selectbox("Fonction de préférence", ["Usuelle", "Linéaire"])
        plus, moins, net = promethee2(X, w, benef, f)
        rangs["PROMETHEE II"] = rang(net)
        afficher_classement(noms, {"Φ+": plus.round(4), "Φ−": moins.round(4), "Φ net": net.round(4)},
                            rangs["PROMETHEE II"])
    with onglets[6]:
        comp = pd.DataFrame({"Alternative": noms, **rangs})
        st.dataframe(comp, hide_index=True, width="stretch")
        st.bar_chart(comp.set_index("Alternative"), stack=False)
        st.caption("Dans le graphique, la barre la plus basse correspond au meilleur rang.")
        st.download_button("Télécharger les rangs (CSV)",
                           comp.to_csv(index=False, sep=";").encode("utf-8-sig"),
                           "comparaison.csv", "text/csv")


if __name__ == "__main__":
    main()
