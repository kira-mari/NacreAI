
"""
ETAPE 2 - CLASSIFICATION DES CLASSES A PARTIR DES IMAGES MACRO

Objectif :
    Classifier les individus en Bivalve ou Gastéropode.

Méthode :
    1. Charger uniquement les images macro.
    2. Extraire les features avec DINOv2-small pré-entraîné.
    3. Entraîner une régression logistique sur les features.
    4. Evaluer avec une validation croisée par individu.
    5. Calculer Balanced Accuracy et Macro-F1.
    6. Générer les matrices de confusion.
    7. Identifier les individus mal classés et leurs images.

Important :
    Toutes les images d'un même individu restent dans le même pli.
    On ne réentraîne pas DINOv2.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Matplotlib est facultatif : les matrices seront aussi sauvegardées en CSV.
try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_DISPONIBLE = True
except ImportError:
    MATPLOTLIB_DISPONIBLE = False


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CSV_DATA = ROOT / "artifacts" / "step1" / "images_etudiants.csv"

OUT = ROOT / "artifacts" / "step2_macro"
OUT.mkdir(parents=True, exist_ok=True)

CACHE = OUT / "features_dinov2s_macro.npz"

MODEL_NAME = "facebook/dinov2-small"

BATCH_SIZE = 8

N_FOLDS_MAX = 5
N_REPETITIONS = 3

SEED = 42

C_LOGISTIC = 0.1

DEVICE = torch.device("cpu")

print("=" * 65)
print("CLASSIFICATION BIVALVE / GASTEROPODE - IMAGES MACRO")
print("=" * 65)

print("Appareil utilisé :", DEVICE)
print("Modèle :", MODEL_NAME)


# ============================================================
# 2. CHARGEMENT DU DATASET
# ============================================================

def charger_dataset():

    print("\nChargement du fichier CSV...")

    if not CSV_DATA.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {CSV_DATA}"
        )

    df = pd.read_csv(CSV_DATA)

    colonnes_requises = [
        "modalite",
        "existe",
        "classe",
        "id_individu",
        "lot",
        "dossier",
        "sous_dossier",
        "nom_image",
    ]

    for col in colonnes_requises:
        if col not in df.columns:
            raise ValueError(
                f"Colonne manquante dans le CSV : {col}"
            )

    # Garder uniquement les images macro.
    df = df[
        df["modalite"].astype(str).str.lower() == "macro"
    ].copy()

    # Interprétation robuste de la colonne existe.
    existe = (
        df["existe"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "oui", "yes"])
    )

    df = df[existe].copy()

    # Garder les images avec une classe connue.
    df = df.dropna(
        subset=[
            "classe",
            "id_individu",
            "lot",
            "nom_image",
        ]
    ).copy()

    df["classe"] = df["classe"].astype(str).str.strip()
    df["id_individu"] = df["id_individu"].astype(str)
    df["lot"] = df["lot"].astype(str)

    # Construire le chemin des images.
    df["chemin"] = df.apply(
    lambda row: str(
        ROOT
        / "dataset_etudiants"
        / str(row["dossier"])
        / str(row["sous_dossier"])
        / str(row["nom_image"])
    ),
    axis=1,
)

    # Vérifier que les images existent réellement.
    df["fichier_existe"] = df["chemin"].apply(
        lambda p: Path(p).is_file()
    )

    nb_absentes = (~df["fichier_existe"]).sum()

    if nb_absentes > 0:
        print(
            f"Attention : {nb_absentes} images introuvables."
        )

    df = df[df["fichier_existe"]].copy()

    if df.empty:
        raise ValueError(
            "Aucune image macro valide trouvée."
        )

    # Vérifier qu'un individu possède une seule classe.
    classes_par_individu = (
        df.groupby("id_individu")["classe"].nunique()
    )

    individus_incoherents = classes_par_individu[
        classes_par_individu > 1
    ]

    if len(individus_incoherents) > 0:
        raise ValueError(
            "Certains individus ont plusieurs classes : "
            f"{individus_incoherents.index.tolist()}"
        )

    # Vérifier qu'un individu appartient à un seul lot.
    lots_par_individu = (
        df.groupby("id_individu")["lot"].nunique()
    )

    lots_incoherents = lots_par_individu[
        lots_par_individu > 1
    ]

    if len(lots_incoherents) > 0:
        raise ValueError(
            "Certains individus apparaissent dans plusieurs lots : "
            f"{lots_incoherents.index.tolist()}"
        )

    # Vérifier les doublons de chemins.
    df = df.drop_duplicates(subset="chemin").copy()

    print("\nInformations du dataset macro :")
    print("Nombre d'images :", len(df))
    print("Nombre d'individus :", df["id_individu"].nunique())

    print("\nRépartition des classes par individu :")

    individus = df.drop_duplicates("id_individu")

    print(
        individus["classe"].value_counts().to_string()
    )

    print("\nNombre d'images par classe :")
    print(df["classe"].value_counts().to_string())

    print("\nNombre d'images par individu :")
    print(
        df.groupby("id_individu").size().to_string()
    )

    return df.reset_index(drop=True)


# ============================================================
# 3. CHARGEMENT DE DINOV2
# ============================================================

def charger_modele():

    print("\nChargement de DINOv2-small...")

    processor = AutoImageProcessor.from_pretrained(
        MODEL_NAME
    )

    model = AutoModel.from_pretrained(
        MODEL_NAME
    )

    model.to(DEVICE)
    model.eval()

    print("DINOv2 chargé !")

    return processor, model


# ============================================================
# 4. EXTRACTION DES FEATURES
# ============================================================

def extraire_features(df, processor, model):

    chemins = df["chemin"].tolist()

    # Vérifier si un cache compatible existe.
    if CACHE.exists():

        print("\nRecherche d'un cache existant...")

        try:
            with np.load(CACHE, allow_pickle=False) as data:

                anciens_chemins = data["paths"].astype(str)
                ancien_modele = str(data["model_name"].item())

                if (
                    np.array_equal(
                        anciens_chemins,
                        np.array(chemins, dtype=str),
                    )
                    and ancien_modele == MODEL_NAME
                ):

                    print("Cache compatible trouvé !")

                    features = data["features"]

                    if len(features) == len(df):
                        print(
                            "Features chargées depuis le cache :",
                            features.shape,
                        )
                        return features

        except Exception as e:
            print("Cache inutilisable :", e)

    print("\nExtraction des caractéristiques DINOv2...")

    toutes_features = []

    for debut in range(0, len(df), BATCH_SIZE):

        fin = min(debut + BATCH_SIZE, len(df))

        batch_paths = chemins[debut:fin]

        images = []

        for chemin in batch_paths:

            with Image.open(chemin) as img:
                images.append(img.convert("RGB"))

        inputs = processor(
            images=images,
            return_tensors="pt",
        )

        inputs = {
            k: v.to(DEVICE)
            for k, v in inputs.items()
        }

        with torch.no_grad():

            outputs = model(**inputs)

            tokens = outputs.last_hidden_state

            # Feature 1 : token CLS.
            cls_features = tokens[:, 0, :]

            # Feature 2 : moyenne des tokens des patches.
            patch_features = tokens[:, 1:, :].mean(dim=1)

            # Concaténation :
            # 384 dimensions CLS + 384 dimensions patches.
            features = torch.cat(
                [cls_features, patch_features],
                dim=1,
            )

        features = features.cpu().numpy()

        toutes_features.append(features)

        print(
            f"Images traitées : {fin}/{len(df)}"
        )

    X = np.vstack(toutes_features)

    print("\nExtraction terminée.")
    print("Dimension des features :", X.shape)

    # Sauvegarder le cache.
    np.savez_compressed(
        CACHE,
        features=X,
        paths=np.array(chemins, dtype=str),
        model_name=np.array(MODEL_NAME),
    )

    print("Cache sauvegardé :", CACHE)

    return X


# ============================================================
# 5. POIDS DES IMAGES
# ============================================================

def calculer_poids(df_train):

    """
    Chaque individu reçoit le même poids total.
    Les deux classes reçoivent également le même poids total.

    Cela évite qu'un individu avec beaucoup d'images
    influence davantage l'apprentissage.
    """

    nb_individus_par_classe = (
        df_train[["id_individu", "classe"]]
        .drop_duplicates()
        ["classe"]
        .value_counts()
    )

    poids = np.zeros(len(df_train), dtype=float)

    for classe in df_train["classe"].unique():

        indices_classe = np.where(
            df_train["classe"].values == classe
        )[0]

        individus_classe = (
            df_train.iloc[indices_classe]["id_individu"]
            .nunique()
        )

        for individu in (
            df_train.iloc[indices_classe]["id_individu"].unique()
        ):

            indices_individu = np.where(
                (
                    df_train["id_individu"].values == individu
                )
                & (
                    df_train["classe"].values == classe
                )
            )[0]

            # Chaque individu de la classe a le même poids.
            poids[indices_individu] = (
                1.0 / (
                    nb_individus_par_classe[classe]
                    * len(indices_individu)
                )
            )

    # Normaliser pour avoir une moyenne de 1.
    poids = poids / poids.mean()

    return poids


# ============================================================
# 6. VALIDATION CROISEE PAR INDIVIDU
# ============================================================

def evaluer(X, df):

    print("\n" + "=" * 65)
    print("VALIDATION CROISEE PAR INDIVIDU")
    print("=" * 65)

    classes = sorted(df["classe"].unique())

    if len(classes) != 2:
        raise ValueError(
            f"Le script attend deux classes, mais trouve : {classes}"
        )

    # Une ligne par individu pour créer les plis.
    individus = (
        df[["id_individu", "classe", "lot"]]
        .drop_duplicates("id_individu")
        .reset_index(drop=True)
    )

    print("\nNombre d'individus :", len(individus))
    print("Classes :", classes)

    effectifs = individus["classe"].value_counts()

    print("\nEffectifs par classe :")
    print(effectifs.to_string())

    nombre_min = int(effectifs.min())

    if nombre_min < 2:
        raise ValueError(
            "Il faut au moins 2 individus dans chaque classe "
            "pour faire une validation croisée."
        )

    n_folds = min(N_FOLDS_MAX, nombre_min)

    print("\nNombre de folds :", n_folds)
    print("Nombre de répétitions :", N_REPETITIONS)

    toutes_predictions = []
    resultats = []

    for repetition in range(1, N_REPETITIONS + 1):

        print("\n" + "-" * 55)
        print(f"REPETITION {repetition}")
        print("-" * 55)

        skf = StratifiedKFold(
            n_splits=n_folds,
            shuffle=True,
            random_state=SEED + repetition,
        )

        predictions_repetition = []

        for fold, (train_idx, test_idx) in enumerate(
            skf.split(
                individus["id_individu"],
                individus["classe"],
            ),
            start=1,
        ):

            print(f"\nFold {fold}/{n_folds}")

            individus_train = set(
                individus.iloc[train_idx]["id_individu"]
            )

            individus_test = set(
                individus.iloc[test_idx]["id_individu"]
            )

            # Récupérer toutes les images des individus
            # d'entraînement et de test.
            masque_train = df["id_individu"].isin(
                individus_train
            )

            masque_test = df["id_individu"].isin(
                individus_test
            )

            indices_train = np.where(masque_train)[0]
            indices_test = np.where(masque_test)[0]

            X_train = X[indices_train]
            X_test = X[indices_test]

            df_train = df.iloc[indices_train].copy()
            df_test = df.iloc[indices_test].copy()

            y_train = df_train["classe"].values

            # Poids des individus et des classes.
            poids = calculer_poids(df_train)

            # Normalisation.
            scaler = StandardScaler()

            scaler.fit(
                X_train,
                sample_weight=poids,
            )

            X_train_scaled = scaler.transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Classificateur.
            clf = LogisticRegression(
                C=C_LOGISTIC,
                max_iter=3000,
                class_weight=None,
                random_state=SEED,
            )

            clf.fit(
                X_train_scaled,
                y_train,
                sample_weight=poids,
            )

            # Probabilités par image.
            probabilites_images = clf.predict_proba(
                X_test_scaled
            )

            classes_modele = clf.classes_

            # Agrégation des probabilités par individu.
            for individu in sorted(individus_test):

                indices_locaux = np.where(
                    df_test["id_individu"].values == individu
                )[0]

                probas_individu = probabilites_images[
                    indices_locaux
                ].mean(axis=0)

                indice_max = np.argmax(probas_individu)

                prediction = classes_modele[indice_max]

                confiance = float(
                    probas_individu[indice_max]
                )

                vrai = df_test.iloc[
                    indices_locaux[0]
                ]["classe"]

                lot = df_test.iloc[
                    indices_locaux[0]
                ]["lot"]

                ligne = {
                    "repetition": repetition,
                    "fold": fold,
                    "id_individu": individu,
                    "lot": lot,
                    "vrai": vrai,
                    "pred": prediction,
                    "confiance": confiance,
                    "nombre_images": len(indices_locaux),
                }

                # Conserver la probabilité de chaque classe.
                for i, classe in enumerate(classes_modele):

                    ligne[f"proba_{classe}"] = float(
                        probas_individu[i]
                    )

                predictions_repetition.append(ligne)

                print(
                    f"  Individu {individu} : "
                    f"réel={vrai}, "
                    f"prédit={prediction}, "
                    f"confiance={confiance:.3f}"
                )

        predictions_rep = pd.DataFrame(
            predictions_repetition
        )

        y_true = predictions_rep["vrai"]
        y_pred = predictions_rep["pred"]

        ba = balanced_accuracy_score(
            y_true,
            y_pred,
        )

        macro_f1 = f1_score(
            y_true,
            y_pred,
            labels=classes,
            average="macro",
            zero_division=0,
        )

        print("\nRésultats de la répétition :")
        print(f"Balanced Accuracy : {ba:.4f}")
        print(f"Macro-F1           : {macro_f1:.4f}")

        resultats.append({
            "repetition": repetition,
            "balanced_accuracy": ba,
            "macro_f1": macro_f1,
        })

        toutes_predictions.append(predictions_rep)

    predictions = pd.concat(
        toutes_predictions,
        ignore_index=True,
    )

    resume = pd.DataFrame(resultats)

    print("\n" + "=" * 65)
    print("RESULTATS FINAUX")
    print("=" * 65)

    print(resume.to_string(index=False))

    print("\nMoyenne et écart-type :")

    for metrique in [
        "balanced_accuracy",
        "macro_f1",
    ]:

        moyenne = resume[metrique].mean()
        ecart_type = resume[metrique].std(ddof=1)

        print(
            f"{metrique} : "
            f"{moyenne:.4f} +/- {ecart_type:.4f}"
        )

    # Sauvegarder les résultats.
    resume.to_csv(
        OUT / "resume_classe_macro.csv",
        index=False,
    )

    predictions.to_csv(
        OUT / "predictions_individus_macro.csv",
        index=False,
    )

    return resume, predictions


# ============================================================
# 7. MATRICES DE CONFUSION
# ============================================================

def generer_matrices_confusion(predictions, classes):

    print("\n" + "=" * 65)
    print("MATRICES DE CONFUSION")
    print("=" * 65)

    for repetition, p in predictions.groupby("repetition"):

        cm = confusion_matrix(
            p["vrai"],
            p["pred"],
            labels=classes,
        )

        print(f"\nMatrice de confusion - répétition {repetition}")

        tableau = pd.DataFrame(
            cm,
            index=[f"Réel {c}" for c in classes],
            columns=[f"Prédit {c}" for c in classes],
        )

        print(tableau.to_string())

        # Sauvegarder les valeurs numériques.
        tableau.to_csv(
            OUT / f"matrice_confusion_macro_rep{repetition}.csv"
        )

        # Sauvegarder aussi une image si matplotlib est installé.
        if MATPLOTLIB_DISPONIBLE:

            fig, ax = plt.subplots(figsize=(6, 5))

            ax.imshow(cm, cmap="Blues")

            ax.set_title(
                f"Matrice de confusion - répétition {repetition}"
            )

            ax.set_xlabel("Classe prédite")
            ax.set_ylabel("Classe réelle")

            ax.set_xticks(range(len(classes)))
            ax.set_yticks(range(len(classes)))

            ax.set_xticklabels(classes, rotation=20)
            ax.set_yticklabels(classes)

            for i in range(len(classes)):
                for j in range(len(classes)):

                    ax.text(
                        j,
                        i,
                        str(cm[i, j]),
                        ha="center",
                        va="center",
                    )

            plt.tight_layout()

            plt.savefig(
                OUT / f"matrice_confusion_macro_rep{repetition}.png",
                dpi=200,
            )

            plt.close(fig)

    if not MATPLOTLIB_DISPONIBLE:
        print(
            "\nMatplotlib n'est pas installé : "
            "les matrices CSV ont été sauvegardées."
        )


# ============================================================
# 8. ANALYSE DES ERREURS
# ============================================================

def analyser_erreurs(predictions, df):

    print("\n" + "=" * 65)
    print("ANALYSE DES ERREURS DE CLASSIFICATION")
    print("=" * 65)

    # Garder uniquement les prédictions incorrectes.
    erreurs = predictions[
        predictions["vrai"] != predictions["pred"]
    ].copy()

    if erreurs.empty:

        print("\nAucune erreur de classification !")

        erreurs.to_csv(
            OUT / "erreurs_classification_macro.csv",
            index=False,
        )

        return erreurs

    # Ajouter les chemins des images de chaque individu.
    chemins = (
        df.groupby("id_individu")["chemin"]
        .apply(lambda x: " | ".join(x.astype(str)))
        .rename("images")
        .reset_index()
    )

    erreurs = erreurs.merge(
        chemins,
        on="id_individu",
        how="left",
    )

    print("\nNombre d'erreurs :", len(erreurs))

    print("\nDétail des individus mal classés :")

    colonnes = [
        "repetition",
        "fold",
        "id_individu",
        "lot",
        "vrai",
        "pred",
        "confiance",
        "nombre_images",
        "images",
    ]

    print(
        erreurs[colonnes].to_string(index=False)
    )

    # Sauvegarder le détail de chaque erreur.
    erreurs.to_csv(
        OUT / "erreurs_classification_macro.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Combien de fois chaque individu est-il mal classé ?
    # --------------------------------------------------------

    bilan = predictions.copy()

    bilan["erreur"] = (
        bilan["vrai"] != bilan["pred"]
    ).astype(int)

    bilan_individus = (
        bilan.groupby(
            ["id_individu", "lot", "vrai"],
            as_index=False,
        )
        .agg(
            nombre_evaluations=("erreur", "count"),
            nombre_erreurs=("erreur", "sum"),
            confiance_moyenne=("confiance", "mean"),
        )
    )

    bilan_individus["taux_erreur"] = (
        bilan_individus["nombre_erreurs"]
        / bilan_individus["nombre_evaluations"]
    )

    bilan_individus = bilan_individus.merge(
        chemins,
        on="id_individu",
        how="left",
    )

    bilan_individus = bilan_individus.sort_values(
        "taux_erreur",
        ascending=False,
    )

    print("\nBilan des erreurs par individu :")

    print(
        bilan_individus[
            [
                "id_individu",
                "vrai",
                "nombre_erreurs",
                "nombre_evaluations",
                "taux_erreur",
            ]
        ].to_string(index=False)
    )

    bilan_individus.to_csv(
        OUT / "bilan_erreurs_par_individu_macro.csv",
        index=False,
    )

    print("\nFichiers d'analyse sauvegardés :")
    print("- erreurs_classification_macro.csv")
    print("- bilan_erreurs_par_individu_macro.csv")

    return erreurs


# ============================================================
# 9. RAPPORT DE CLASSIFICATION
# ============================================================

def generer_rapport(predictions, classes):

    print("\n" + "=" * 65)
    print("RAPPORT DE CLASSIFICATION")
    print("=" * 65)

    for repetition, p in predictions.groupby("repetition"):

        print(f"\nRépétition {repetition} :")

        rapport = classification_report(
            p["vrai"],
            p["pred"],
            labels=classes,
            target_names=classes,
            zero_division=0,
        )

        print(rapport)

        with open(
            OUT / f"rapport_macro_rep{repetition}.txt",
            "w",
            encoding="utf-8",
        ) as f:

            f.write(rapport)


# ============================================================
# 10. PROGRAMME PRINCIPAL
# ============================================================

def main():

    # Etape 1 : charger les images macro.
    df = charger_dataset()

    # Etape 2 : charger DINOv2.
    processor, model = charger_modele()

    # Etape 3 : extraire les caractéristiques.
    X = extraire_features(
        df,
        processor,
        model,
    )

    if len(X) != len(df):
        raise ValueError(
            "Le nombre de features ne correspond pas "
            "au nombre d'images."
        )

    # Etape 4 : validation croisée.
    resume, predictions = evaluer(
        X,
        df,
    )

    classes = sorted(df["classe"].unique())

    # Etape 5 : matrices de confusion.
    generer_matrices_confusion(
        predictions,
        classes,
    )

    # Etape 6 : rapport de classification.
    generer_rapport(
        predictions,
        classes,
    )

    # Etape 7 : analyse des erreurs.
    analyser_erreurs(
        predictions,
        df,
    )

    print("\n" + "=" * 65)
    print("EXPERIENCE TERMINEE")
    print("=" * 65)

    print("\nRésultats enregistrés dans :")
    print(OUT)


if __name__ == "__main__":
    main()
