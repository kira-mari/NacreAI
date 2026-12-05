"""
Etape 1 du data challenge nacre : exploration des donnees + folds sans fuite.


Sorties dans artifacts/step1/ :
    rapport_step1.txt        
    individus_folds.csv      1 ligne par individu + folds figes
    images_etudiants.csv     CSV nettoye, 1 ligne par image
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# ----------------------------------------------------------------------
# Parametres
# ----------------------------------------------------------------------
ROOT = Path(".")
DATA_DIR = ROOT / "dataset_etudiants"
CSV_NAME = "dataset_nacre_train.csv"
OUT = ROOT / "artifacts" / "step1"

NIVEAUX = ["classe", "ordre", "famille", "genre", "espece_complete"]
NIVEAUX_FOLDS = ["classe", "ordre", "famille", "genre"]
MIN_IND = 5      # nb minimal d'individus pour garder une classe dans les folds
N_SPLITS = 5
SEED = 0
INCONNU = {"inconnu", "unknown", "", "nan", "na", "none"}

COLONNES_ATTENDUES = [
    "classe", "ordre", "famille", "genre", "espece", "lot", "individu",
    "piece", "dossier", "sous_dossier", "nom_image", "grossissement",
    "angle_illumination", "ouverture",
]


# ----------------------------------------------------------------------
# Utilitaires
# ----------------------------------------------------------------------
class Tee:
    """Ecrit a l'ecran ET dans un fichier."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def titre(t):
    print("\n" + "=" * 64)
    print(t)
    print("=" * 64)


def trouver_csv():
    for p in (DATA_DIR / CSV_NAME, ROOT / CSV_NAME):
        if p.exists():
            return p
    trouves = list(ROOT.rglob(CSV_NAME))
    if not trouves:
        raise SystemExit(f"Introuvable : {CSV_NAME}")
    return trouves[0]


def nettoyer_texte(s):
    """Texte propre ; 'Inconnu' et valeurs vides deviennent des NA."""
    s = s.astype("string").str.strip()
    return s.mask(s.str.lower().isin(INCONNU))


def chemin_image(r):
    parts = [DATA_DIR, str(r["dossier"]).strip()]
    if pd.notna(r["sous_dossier"]) and str(r["sous_dossier"]).strip():
        parts.append(str(r["sous_dossier"]).strip())
    parts.append(str(r["nom_image"]).strip())
    return Path(*parts)


# ----------------------------------------------------------------------
# Chargement
# ----------------------------------------------------------------------
OUT.mkdir(parents=True, exist_ok=True)
rapport = open(OUT / "rapport_step1.txt", "w", encoding="utf-8")
sys.stdout = Tee(sys.stdout, rapport)

csv_path = trouver_csv()
try:
    df = pd.read_csv(csv_path, sep=None, engine="python", encoding="utf-8-sig")
except UnicodeDecodeError:
    df = pd.read_csv(csv_path, sep=None, engine="python", encoding="latin-1")

df.columns = [c.strip() for c in df.columns]
df = df.rename(columns={"vitesse_obturation_(s)": "obturation"})

titre("CHARGEMENT")
print("Fichier :", csv_path, "| lignes :", len(df))
print("Colonnes :", df.columns.tolist())
manquantes = [c for c in COLONNES_ATTENDUES if c not in df.columns]
if manquantes:
    raise SystemExit(f"Colonnes manquantes : {manquantes}")
if "obturation" not in df.columns:
    print("[!] colonne d'obturation absente")
    df["obturation"] = pd.NA

# Nettoyage : 'Inconnu' = valeur manquante, jamais une classe
for c in ["classe", "ordre", "famille", "genre", "espece"]:
    df[c] = nettoyer_texte(df[c])
# Une espece s'identifie par genre + espece (ex. deux 'margaritifera' differents)
df["espece_complete"] = df["genre"] + " " + df["espece"]

df["modalite"] = df["dossier"].astype(str).str.strip().str.lower()
df["id_individu"] = df["lot"].astype(str) + "_" + df["individu"].astype(str)

micro = df[df["modalite"] == "micro"]
macro = df[df["modalite"] == "macro"]

# ----------------------------------------------------------------------
# 1. Vue d'ensemble
# ----------------------------------------------------------------------
titre("1. VUE D'ENSEMBLE")
print("Images par modalite :\n", df["modalite"].value_counts().to_string())
print("Lots :", df["lot"].nunique(), "| Individus :", df["id_individu"].nunique())
ids_micro, ids_macro = set(micro["id_individu"]), set(macro["id_individu"])
print("Individus avec micro :", len(ids_micro))
print("Individus avec macro :", len(ids_macro))
print("Individus avec les deux :", len(ids_micro & ids_macro))
print("Lots avec macro :", sorted(macro["lot"].unique().tolist()))

# Table d'individus (1 ligne par individu)
ind = (
    df.drop_duplicates("id_individu")[["id_individu", "lot", "individu"] + NIVEAUX]
    .reset_index(drop=True)
)
ind["n_micro"] = ind["id_individu"].map(micro.groupby("id_individu").size()).fillna(0).astype(int)
ind["n_macro"] = ind["id_individu"].map(macro.groupby("id_individu").size()).fillna(0).astype(int)
ind["n_pieces"] = ind["id_individu"].map(df.groupby("id_individu")["piece"].nunique()).fillna(0).astype(int)

# Un individu doit avoir une seule etiquette par niveau
conflits = False
for n in NIVEAUX:
    g = df.groupby("id_individu")[n].nunique()
    mauvais = g[g > 1]
    if len(mauvais):
        conflits = True
        print(f"[!] etiquettes {n} contradictoires pour un meme individu :", mauvais.index.tolist())
if not conflits:
    print("Etiquettes coherentes au sein de chaque individu : OK")

# ----------------------------------------------------------------------
# 2. Individus par niveau taxonomique
# ----------------------------------------------------------------------
titre("2. INDIVIDUS PAR NIVEAU TAXONOMIQUE (inconnu = manquant)")
for n in NIVEAUX:
    vc = ind[n].value_counts()
    print(f"\n--- {n} : {len(vc)} classes, {int(ind[n].isna().sum())} individus sans etiquette ---")
    print(vc.to_string())

# ----------------------------------------------------------------------
# 3. Conditions de prise de vue
# ----------------------------------------------------------------------
titre("3. CONDITIONS DE PRISE DE VUE")
print("Micro, grossissements :\n", micro["grossissement"].value_counts().to_string())
print("\nMicro, images par individu :\n", micro.groupby("id_individu").size().describe().round(1).to_string())
print("\nMacro, angles :\n", macro["angle_illumination"].value_counts().sort_index().to_string())
print("\nMacro, expositions :\n", macro["obturation"].value_counts().to_string())
print("\nMacro, images par individu :\n", macro.groupby("id_individu").size().describe().round(1).to_string())
if len(macro):
    print("\nMacro, nb d'expositions par individu et par angle :")
    print(macro.groupby(["id_individu", "angle_illumination"]).size().unstack().to_string())

# ----------------------------------------------------------------------
# 4. Coherence taxonomique
# ----------------------------------------------------------------------
titre("4. COHERENCE TAXONOMIQUE")
trouve = False
for parent, enfant in zip(NIVEAUX[:-1], NIVEAUX[1:]):
    g = df.dropna(subset=[parent, enfant]).groupby(enfant)[parent].nunique()
    mauvais = g[g > 1]
    if len(mauvais):
        trouve = True
        print(f"[!] {enfant} rattache a plusieurs {parent} :\n{mauvais.to_string()}")
if not trouve:
    print("Aucune incoherence hierarchique detectee (inconnus exclus).")
g = df.dropna(subset=["genre", "espece"]).groupby("espece")["genre"].nunique()
homonymes = g[g > 1]
if len(homonymes):
    print("\nNoms d'espece partages par plusieurs genres (homonymes, pas une erreur) :")
    for e in homonymes.index:
        print(f"  {e} :", sorted(df.loc[df['espece'] == e, 'genre'].dropna().unique()))

# ----------------------------------------------------------------------
# 5. Fichiers presents ?
# ----------------------------------------------------------------------
titre("5. FICHIERS")
df["existe"] = df.apply(lambda r: chemin_image(r).exists(), axis=1)
print("Images introuvables :", int((~df["existe"]).sum()), "sur", len(df))
if (~df["existe"]).any():
    print(df.loc[~df["existe"], ["dossier", "sous_dossier", "nom_image"]].head(10).to_string())

# ----------------------------------------------------------------------
# 6. Folds figes (au niveau individu, classes avec >= MIN_IND individus)
# ----------------------------------------------------------------------
titre(f"6. FOLDS (classes avec au moins {MIN_IND} individus)")
for n in NIVEAUX_FOLDS:
    sub = ind.dropna(subset=[n])
    vc = sub[n].value_counts()
    exclus = vc[vc < MIN_IND]
    sub = sub[sub[n].isin(vc[vc >= MIN_IND].index)]
    print(f"\n--- {n} ---")
    print("Classes retenues :", sub[n].value_counts().to_dict())
    print("Classes exclues (trop rares) :", exclus.to_dict())
    if len(sub) == 0:
        continue
    for nom, groupe in [("ind", "id_individu"), ("lot", "lot")]:
        col = f"fold_{n}_{nom}"
        ind[col] = -1
        k = min(N_SPLITS, int(sub[n].value_counts().min()), int(sub[groupe].nunique()))
        if k < 2:
            print(f"[{nom}] impossible de faire des folds (k={k})")
            continue
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
        try:
            for f, (_, te) in enumerate(sgkf.split(sub, sub[n].astype(str), groups=sub[groupe])):
                ind.loc[sub.index[te], col] = f
        except ValueError as e:
            print(f"[{nom}] erreur : {e}")
            continue
        print(f"\nFolds par {nom} (k={k}) : individus par fold et par classe")
        print(pd.crosstab(ind.loc[sub.index, col], sub[n]).to_string())

# ----------------------------------------------------------------------
# 7. Les lots sont-ils purs ? (risque de fuite par le lot)
# ----------------------------------------------------------------------
titre("7. LOTS x TAXONOMIE")
print("Lots x classe :\n", pd.crosstab(ind["lot"], ind["classe"].fillna("manquant")).to_string())
print("\nLots x ordre :\n", pd.crosstab(ind["lot"], ind["ordre"].fillna("manquant")).to_string())
print("\nLots x genre :\n", pd.crosstab(ind["lot"], ind["genre"].fillna("manquant")).to_string())
n_classes_par_lot = ind.groupby("lot")["classe"].nunique()
print("\nLots avec une seule classe :", int((n_classes_par_lot == 1).sum()), "sur", len(n_classes_par_lot))

# ----------------------------------------------------------------------
# Sauvegarde
# ----------------------------------------------------------------------
titre("SAUVEGARDE")
ind.to_csv(OUT / "individus_folds.csv", index=False)
df.to_csv(OUT / "images_etudiants.csv", index=False)
print("Ecrit dans", OUT.resolve())
rapport.close()
sys.stdout = sys.__stdout__
print("Terminé:", OUT / "rapport_step1.txt")
