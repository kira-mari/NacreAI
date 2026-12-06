
"""
Classification DINOv2 au niveau ORDRE — modalité MACRO.

Protocole :
- une observation évaluée = un coquillage (id_individu), pas une image ;
- un même coquillage ne peut jamais être en train et en test ;
- StratifiedKFold : 3 folds, répétés 3 fois ;
- les ordres ayant moins de 3 individus exploitables sont exclus ;
- validation complémentaire Leave-One-Lot-Out ;
- métriques : accuracy, balanced accuracy, macro-F1, matrice de confusion ;
- référence hasard uniforme : 1 / nombre d'ordres (25 % pour 4 ordres).
"""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from PIL import Image, ImageFile
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "facebook/dinov2-small"
EXTRACTION_VERSION = "dinov2_cls_mean_patches_v2_ordre"

TARGET = "ordre"
MODALITE = "macro"

CONFIGURATIONS = [
    "200x200",
    "200x500",
    "200x1500",
    "toutes_les_images",
]

N_SPLITS = 3
N_REPETITIONS = 3
MIN_INDIVIDUS_PAR_ORDRE = N_SPLITS
SEED = 42
VERSION_SKLEARN_REQUISE = "1.9.1"


# ============================================================
# CHEMINS ET CHARGEMENT
# ============================================================

def construire_chemins(df, racine_images):
    chemins = []

    for _, ligne in df.iterrows():
        if (
            "chemin_image" in df.columns
            and pd.notna(ligne["chemin_image"])
            and str(ligne["chemin_image"]).strip()
        ):
            chemin = Path(str(ligne["chemin_image"]))

            if not chemin.is_absolute():
                chemin = racine_images / chemin

        else:
            chemin = (
                racine_images
                / str(ligne["dossier"])
                / str(ligne["sous_dossier"])
                / str(ligne["nom_image"])
            )

        chemins.append(chemin)

    return chemins


def charger_dataset(fichier_csv, racine_images):
    df = pd.read_csv(fichier_csv)

    colonnes_requises = [
        TARGET,
        "lot",
        "individu",
        "dossier",
        "sous_dossier",
        "nom_image",
    ]

    manquantes = [
        c for c in colonnes_requises
        if c not in df.columns
    ]

    if manquantes:
        raise ValueError(
            f"Colonnes manquantes dans le CSV : {manquantes}"
        )

    # Garder uniquement les images macro.
    df = df[
        df["dossier"].astype(str).str.strip().str.lower()
        == MODALITE
    ].copy()

    # Nettoyage des informations.
    df = df[df[TARGET].notna()].copy()

    df[TARGET] = df[TARGET].astype(str).str.strip()
    df["lot"] = df["lot"].astype(str).str.strip()
    df["individu"] = df["individu"].astype(str).str.strip()

    df = df[
        (df[TARGET] != "")
        & (df[TARGET].str.lower() != "nan")
        & (df["lot"] != "")
        & (df["individu"] != "")
    ].copy()

    # Identifiant unique du coquillage.
    df["id_individu"] = (
        df["lot"] + "_" + df["individu"]
    )

    # Vérifier qu'un individu possède un seul ordre.
    incoherences = (
        df.groupby("id_individu")[TARGET].nunique()
    )

    incoherences = incoherences[incoherences > 1]

    if len(incoherences):
        raise ValueError(
            "Certains individus possèdent plusieurs ordres : "
            + ", ".join(incoherences.index.astype(str))
        )

    # Construire les chemins des images.
    df["chemin_image"] = construire_chemins(
        df, racine_images
    )

    # Vérifier l'existence des fichiers.
    df["fichier_existe"] = df["chemin_image"].apply(
        lambda chemin: Path(chemin).is_file()
    )

    nb_absentes = int((~df["fichier_existe"]).sum())

    if nb_absentes:
        print(f"Images macro introuvables : {nb_absentes}")

    df = df[df["fichier_existe"]].copy()

    # Répartition des individus après vérification des fichiers.
    repartition = (
        df.groupby("id_individu")[TARGET]
        .first()
        .value_counts()
        .sort_index()
    )

    ordres_insuffisants = repartition[
        repartition < MIN_INDIVIDUS_PAR_ORDRE
    ]

    if len(ordres_insuffisants):
        print("\nOrdres ayant moins de 3 individus exploitables :")
        print(ordres_insuffisants.to_string())

    print("\nImages macro :", len(df))
    print("Individus :", df["id_individu"].nunique())

    print("\nRépartition des ordres :")
    print(repartition.to_string())

    if len(repartition) < 2:
        raise ValueError(
            "Moins de deux ordres exploitables après filtrage."
        )

    return df.reset_index(drop=True)


# ============================================================
# SIGNATURE ET CACHE DINOv2
# ============================================================

def creer_signature(df, processor):
    fichiers = []

    for chemin in df["chemin_image"]:
        chemin = Path(chemin)

        if chemin.exists():
            stat = chemin.stat()

            fichiers.append({
                "path": str(chemin.resolve()),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            })

        else:
            fichiers.append({
                "path": str(chemin),
                "missing": True,
            })

    signature = {
        "model": MODEL_NAME,
        "extraction_version": EXTRACTION_VERSION,
        "processor": processor.to_dict(),
        "files": fichiers,
    }

    contenu = json.dumps(
        signature,
        sort_keys=True,
        default=str,
    )

    empreinte = hashlib.sha256(
        contenu.encode("utf-8")
    ).hexdigest()

    return signature, empreinte


def extraire_features(
    df,
    processor,
    model,
    device,
    cache_path,
    batch_size,
):
    signature, empreinte = creer_signature(
        df, processor
    )

    # Vérification du cache.
    if cache_path.exists():
        try:
            with np.load(
                cache_path,
                allow_pickle=False,
            ) as cache:

                ancienne_empreinte = str(
                    cache["empreinte"].item()
                )

                if ancienne_empreinte == empreinte:
                    X = cache["X"]
                    indices = cache["indices"]

                    if len(X) == len(indices):
                        print(
                            "Cache valide : "
                            "caractéristiques chargées."
                        )
                        return X, indices

            print(
                "Cache ancien ou incompatible : "
                "nouvelle extraction."
            )

        except Exception as exc:
            print(f"Cache inutilisable : {exc}")

    ImageFile.LOAD_TRUNCATED_IMAGES = False

    toutes_features = []
    tous_indices = []

    model.eval()

    for debut in range(0, len(df), batch_size):
        fin = min(debut + batch_size, len(df))

        images = []
        indices_batch = []

        for index in range(debut, fin):
            chemin = Path(df.loc[index, "chemin_image"])

            try:
                with Image.open(chemin) as image:
                    images.append(
                        image.convert("RGB").copy()
                    )
                    indices_batch.append(index)

            except Exception as exc:
                warnings.warn(
                    f"Image ignorée : {chemin} ({exc})"
                )

        if not images:
            continue

        try:
            inputs = processor(
                images=images,
                return_tensors="pt",
            )

            inputs = {
                nom: valeur.to(device)
                for nom, valeur in inputs.items()
            }

            with torch.no_grad():
                sorties = model(**inputs)

                tokens = sorties.last_hidden_state

                cls = tokens[:, 0, :]

                moyenne_patchs = tokens[:, 1:, :].mean(
                    dim=1
                )

                features = torch.cat(
                    [cls, moyenne_patchs],
                    dim=1,
                )

            toutes_features.append(
                features.cpu().numpy()
            )

            tous_indices.extend(indices_batch)

        except Exception as exc:
            warnings.warn(
                f"Lot d'images ignoré ({debut}:{fin}) : {exc}"
            )

        if fin % (batch_size * 10) == 0 or fin == len(df):
            print(
                f"Extraction : {fin}/{len(df)} images"
            )

    if not toutes_features:
        raise RuntimeError(
            "Aucune image n'a pu être traitée."
        )

    X = np.concatenate(
        toutes_features,
        axis=0,
    )

    indices = np.asarray(
        tous_indices,
        dtype=int,
    )

    cache_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        cache_path,
        X=X,
        indices=indices,
        signature=np.asarray(
            json.dumps(
                signature,
                sort_keys=True,
                default=str,
            )
        ),
        empreinte=np.asarray(empreinte),
    )

    return X, indices


# ============================================================
# POIDS ET CLASSIFICATEUR
# ============================================================

def calculer_poids_individus(df_train):
    informations = (
        df_train.groupby("id_individu")
        .agg(
            ordre=(TARGET, "first"),
            nombre_images=(TARGET, "size"),
        )
    )

    nombre_individus_par_ordre = (
        informations.groupby("ordre").size().to_dict()
    )

    poids = []

    for _, ligne in df_train.iterrows():
        nombre_images = informations.loc[
            ligne["id_individu"],
            "nombre_images",
        ]

        nombre_individus = nombre_individus_par_ordre[
            ligne[TARGET]
        ]

        poids.append(
            1.0 / (
                nombre_images * nombre_individus
            )
        )

    return np.asarray(poids, dtype=float)


def entrainer_modele(
    X_train,
    y_train,
    poids,
    seed=SEED,
):
    scaler = StandardScaler()

    try:
        scaler.fit(
            X_train,
            sample_weight=poids,
        )

    except TypeError:
        scaler.fit(X_train)

    X_train_scaled = scaler.transform(X_train)

    classifier = LogisticRegression(
        C=0.1,
        max_iter=2000,
        random_state=seed,
    )

    classifier.fit(
        X_train_scaled,
        y_train,
        sample_weight=poids,
    )

    return scaler, classifier


# ============================================================
# PREDICTION AU NIVEAU COQUILLAGE
# ============================================================

def predire_individus(
    X,
    df,
    indices_train,
    indices_test,
    seed=SEED,
):
    df_train = df.iloc[indices_train].copy()
    df_test = df.iloc[indices_test].copy()

    individus_train = set(
        df_train["id_individu"]
    )

    individus_test = set(
        df_test["id_individu"]
    )

    if individus_train & individus_test:
        raise RuntimeError(
            "Fuite : un coquillage est présent "
            "dans train et test."
        )

    y_train = df_train[TARGET].to_numpy()

    poids = calculer_poids_individus(
        df_train
    )

    scaler, classifier = entrainer_modele(
        X[indices_train],
        y_train,
        poids,
        seed,
    )

    probabilites = classifier.predict_proba(
        scaler.transform(X[indices_test])
    )

    classes_modele = classifier.classes_

    resultats = []

    ids_test = df_test["id_individu"].to_numpy()

    for individu in pd.unique(ids_test):
        positions = np.where(
            ids_test == individu
        )[0]

        proba_moyennes = probabilites[
            positions
        ].mean(axis=0)

        prediction = classes_modele[
            np.argmax(proba_moyennes)
        ]

        premiere_ligne = df_test.iloc[
            positions[0]
        ]

        resultat = {
            "id_individu": individu,
            "lot": premiere_ligne["lot"],
            "vrai": premiere_ligne[TARGET],
            "prediction": prediction,
        }

        for i, ordre in enumerate(classes_modele):
            resultat[f"proba_{ordre}"] = float(
                proba_moyennes[i]
            )

        resultats.append(resultat)

    return resultats


# ============================================================
# METRIQUES ET MATRICES
# ============================================================

def calculer_metriques(
    y_true,
    y_pred,
    classes,
):
    hasard = 1.0 / len(classes)

    return {
        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred,
        ),

        "precision_macro": precision_score(
            y_true,
            y_pred,
            labels=classes,
            average="macro",
            zero_division=0,
        ),

        "recall_macro": recall_score(
            y_true,
            y_pred,
            labels=classes,
            average="macro",
            zero_division=0,
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=classes,
            average="macro",
            zero_division=0,
        ),

        "reference_hasard": hasard,
        "nombre_ordres": len(classes),
    }


def sauvegarder_matrice(
    y_true,
    y_pred,
    classes,
    chemin,
):
    matrice = confusion_matrix(
        y_true,
        y_pred,
        labels=classes,
    )

    matrice_df = pd.DataFrame(
        matrice,
        index=[f"reel_{c}" for c in classes],
        columns=[f"predit_{c}" for c in classes],
    )

    matrice_df.to_csv(
        chemin,
        index=True,
    )

    print(
        "\nMatrice de confusion "
        "(lignes = réel, colonnes = prédit) :"
    )

    print(
        matrice_df.to_string()
    )

    # Matrice normalisée par ordre réel.
    sommes = matrice.sum(
        axis=1,
        keepdims=True,
    )

    matrice_norm = np.divide(
        matrice,
        sommes,
        out=np.zeros_like(
            matrice,
            dtype=float,
        ),
        where=sommes != 0,
    )

    pd.DataFrame(
        matrice_norm,
        index=[f"reel_{c}" for c in classes],
        columns=[f"predit_{c}" for c in classes],
    ).to_csv(
        chemin.with_name(
            chemin.stem + "_normalisee.csv"
        ),
        index=True,
    )

    return matrice


# ============================================================
# VALIDATION LEAVE-ONE-LOT-OUT
# ============================================================

def evaluer_lolo(
    X,
    df,
    dossier_sortie,
    configuration,
):
    resultats = []

    classes = sorted(
        df[TARGET].unique()
    )

    for lot_test in sorted(
        df["lot"].unique()
    ):
        indices_test = np.where(
            df["lot"].to_numpy() == lot_test
        )[0]

        indices_train = np.where(
            df["lot"].to_numpy() != lot_test
        )[0]

        df_train = df.iloc[indices_train]

        ordres_train = set(
            df_train[TARGET].unique()
        )

        ordres_test = set(
            df.iloc[indices_test][TARGET].unique()
        )

        # Le modèle doit avoir vu les ordres du lot test.
        ordres_absents = (
            ordres_test - ordres_train
        )

        if ordres_absents:
            print(
                f"LOLO ignoré pour le lot {lot_test} : "
                f"ordre(s) absent(s) de train : "
                f"{sorted(ordres_absents)}"
            )
            continue

        if len(ordres_train) < 2:
            print(
                f"LOLO ignoré pour le lot {lot_test} : "
                "moins de 2 ordres en train."
            )
            continue

        predictions = predire_individus(
            X,
            df,
            indices_train,
            indices_test,
            seed=SEED,
        )

        for prediction in predictions:
            prediction["lot_test"] = lot_test
            prediction["evaluation"] = "LOLO"

        resultats.extend(predictions)

    if not resultats:
        return [], None

    pred_df = pd.DataFrame(resultats)

    metriques = calculer_metriques(
        pred_df["vrai"],
        pred_df["prediction"],
        classes,
    )

    sauvegarder_matrice(
        pred_df["vrai"],
        pred_df["prediction"],
        classes,
        dossier_sortie
        / f"matrice_lolo_{configuration}.csv",
    )

    pred_df.to_csv(
        dossier_sortie
        / f"predictions_lolo_{configuration}.csv",
        index=False,
    )

    return resultats, metriques


# ============================================================
# VALIDATION CROISEE : SPLIT AU NIVEAU INDIVIDU
# ============================================================

def evaluer_cv(
    X,
    df,
    dossier_sortie,
    configuration,
):
    individus = (
        df.groupby("id_individu")
        .agg(
            ordre=(TARGET, "first"),
            lot=("lot", "first"),
        )
        .reset_index()
    )

    effectifs = individus[TARGET].value_counts()

    classes = sorted(
        individus[TARGET].unique()
    )

    if len(classes) != 4:
        print(
            f"Attention : {len(classes)} ordres présents "
            f"(la référence hasard sera "
            f"{1 / len(classes):.1%})."
        )

    if effectifs.min() < N_SPLITS:
        print(
            f"CV impossible pour {configuration} : "
            f"un ordre a moins de {N_SPLITS} individus."
        )
        return [], []

    predictions_globales = []
    metriques_repetitions = []

    for repetition in range(N_REPETITIONS):
        cv = StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=SEED + repetition,
        )

        predictions_repetition = []

        for train_ind, test_ind in cv.split(
            individus["id_individu"],
            individus[TARGET],
        ):
            ids_train = set(
                individus.iloc[train_ind]["id_individu"]
            )

            ids_test = set(
                individus.iloc[test_ind]["id_individu"]
            )

            if ids_train & ids_test:
                raise RuntimeError(
                    "Fuite entre coquillages train et test."
                )

            indices_train = np.where(
                df["id_individu"].isin(ids_train)
            )[0]

            indices_test = np.where(
                df["id_individu"].isin(ids_test)
            )[0]

            predictions = predire_individus(
                X,
                df,
                indices_train,
                indices_test,
                seed=SEED + repetition,
            )

            for prediction in predictions:
                prediction["repetition"] = repetition + 1
                prediction["evaluation"] = "CV"

            predictions_repetition.extend(
                predictions
            )

        pred_df = pd.DataFrame(
            predictions_repetition
        )

        metriques = calculer_metriques(
            pred_df["vrai"],
            pred_df["prediction"],
            classes,
        )

        metriques["repetition"] = repetition + 1

        metriques_repetitions.append(
            metriques
        )

        # Matrice de confusion de cette répétition.
        sauvegarder_matrice(
            pred_df["vrai"],
            pred_df["prediction"],
            classes,
            dossier_sortie
            / f"matrice_cv_{configuration}_rep{repetition + 1}.csv",
        )

        pred_df.to_csv(
            dossier_sortie
            / f"predictions_cv_{configuration}_rep{repetition + 1}.csv",
            index=False,
        )

        predictions_globales.extend(
            predictions_repetition
        )

        print(
            f"Répétition {repetition + 1}/{N_REPETITIONS} — "
            f"Accuracy : {metriques['accuracy']:.3f} | "
            f"Balanced accuracy : "
            f"{metriques['balanced_accuracy']:.3f} | "
            f"Macro-F1 : {metriques['macro_f1']:.3f} | "
            f"hasard : {metriques['reference_hasard']:.3f}"
        )

    # Matrice cumulée des 3 répétitions.
    pred_global_df = pd.DataFrame(
        predictions_globales
    )

    sauvegarder_matrice(
        pred_global_df["vrai"],
        pred_global_df["prediction"],
        classes,
        dossier_sortie
        / f"matrice_cv_{configuration}_cumulee.csv",
    )

    return (
        predictions_globales,
        metriques_repetitions,
    )


# ============================================================
# REENTRAINEMENT ET SAUVEGARDE DU MODELE FINAL
# ============================================================

def sauvegarder_modele(
    X,
    df,
    configuration,
    dossier_sortie,
    processor,
):
    version = sklearn.__version__

    if version != VERSION_SKLEARN_REQUISE:
        raise RuntimeError(
            f"Enregistrement refusé : scikit-learn "
            f"{VERSION_SKLEARN_REQUISE} est demandé, "
            f"mais la version active est {version}.\n"
            f"Lance : python -m pip install --upgrade "
            f"scikit-learn=={VERSION_SKLEARN_REQUISE}\n"
            "Puis vérifie avec : python -c "
            "\"import sklearn; print(sklearn.__version__)\""
        )

    poids = calculer_poids_individus(df)

    y = df[TARGET].to_numpy()

    scaler, classifier = entrainer_modele(
        X,
        y,
        poids,
        seed=SEED,
    )

    modele = {
        "scaler": scaler,
        "classifier": classifier,
        "model_name": MODEL_NAME,
        "processor_config": processor.to_dict(),
        "extraction_version": EXTRACTION_VERSION,
        "configuration": configuration,
        "feature_dimension": int(X.shape[1]),
        "target": TARGET,
        "classes": classifier.classes_.tolist(),
        "modalite": MODALITE,
        "sklearn_version": sklearn.__version__,
        "n_individus_entrainement": int(
            df["id_individu"].nunique()
        ),
    }

    chemin = (
        dossier_sortie
        / f"modele_macro_ordre_{configuration}.joblib"
    )

    joblib.dump(
        modele,
        chemin,
    )

    print(
        f"Modèle réentraîné et sauvegardé : {chemin}"
    )

    print(
        f"Version scikit-learn enregistrée : "
        f"{sklearn.__version__}"
    )


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(
            "dataset_etudiants/dataset_nacre_train.csv"
        ),
    )

    parser.add_argument(
        "--images",
        type=Path,
        default=Path("dataset_etudiants"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/step2_ordre_macro"),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--sauver",
        choices=CONFIGURATIONS,
        default=None,
    )

    args = parser.parse_args()

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("CLASSIFICATION DES ORDRES - MACRO")
    print("=" * 65)

    print("Scikit-learn :", sklearn.__version__)
    print("Device :", device)

    print(
        "Protocole CV :",
        N_SPLITS,
        "folds ×",
        N_REPETITIONS,
        "répétitions",
    )

    print(
        "Référence hasard attendue avec 4 ordres : 25 %"
    )

    # --------------------------------------------------------
    # Chargement du dataset
    # --------------------------------------------------------

    print("\nChargement du dataset...")

    df = charger_dataset(
        args.csv,
        args.images,
    )

    print("\nModalité :", MODALITE)
    print("Cible :", TARGET)
    print("Images macro :", len(df))
    print("Individus :", df["id_individu"].nunique())

    print("\nRépartition des ordres :")

    repartition = (
        df.groupby("id_individu")[TARGET]
        .first()
        .value_counts()
        .sort_index()
    )

    print(repartition.to_string())

    print("Nombre d'ordres :", df[TARGET].nunique())

    # --------------------------------------------------------
    # Chargement de DINOv2
    # --------------------------------------------------------

    print("\nChargement de DINOv2...")

    processor = AutoImageProcessor.from_pretrained(
        MODEL_NAME
    )

    model = AutoModel.from_pretrained(
        MODEL_NAME
    )

    model.to(device)
    model.eval()

    # Sauvegarde de la configuration de prétraitement.
    configuration_processor = {
        "taille": processor.size,
        "redimensionnement": processor.do_resize,
        "recadrage_central": processor.do_center_crop,
        "taille_recadrage": processor.crop_size,
        "normalisation": processor.do_normalize,
        "moyenne": processor.image_mean,
        "ecart_type": processor.image_std,
    }

    with open(
        args.output / "configuration_pretraitement.json",
        "w",
        encoding="utf-8",
    ) as fichier:
        json.dump(
            configuration_processor,
            fichier,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    # --------------------------------------------------------
    # Extraction des caractéristiques
    # --------------------------------------------------------

    cache_path = (
        args.output
        / "cache_features_macro_ordre.npz"
    )

    print("\nExtraction des caractéristiques...")

    X_complet, indices_valides = extraire_features(
        df,
        processor,
        model,
        device,
        cache_path,
        args.batch_size,
    )

    df = df.iloc[indices_valides].reset_index(
        drop=True
    )

    # --------------------------------------------------------
    # Exclusion des ordres avec moins de 3 individus
    # après extraction réelle des images
    # --------------------------------------------------------

    effectifs_valides = (
        df.groupby("id_individu")[TARGET]
        .first()
        .value_counts()
        .sort_values()
    )

    ordres_insuffisants = effectifs_valides[
        effectifs_valides < MIN_INDIVIDUS_PAR_ORDRE
    ]

    if len(ordres_insuffisants):
        print(
            "\nOrdres exclus (moins de "
            f"{MIN_INDIVIDUS_PAR_ORDRE} "
            "individus exploitables) :"
        )

        print(
            ordres_insuffisants.to_string()
        )

        ordres_insuffisants.rename(
            "nombre_individus"
        ).to_csv(
            args.output / "ordres_exclus_macro.csv"
        )

        masque = ~df[TARGET].isin(
            ordres_insuffisants.index
        )

        df = df.loc[masque].reset_index(
            drop=True
        )

        X_complet = X_complet[
            masque.to_numpy()
        ]

    else:
        print("\nAucun ordre exclu.")

    print("\nImages exploitables :", len(df))
    print(
        "Dimension des features :",
        X_complet.shape[1],
    )

    print(
        "Individus exploitables :",
        df["id_individu"].nunique(),
    )

    print("\nRépartition finale des ordres :")

    print(
        df.groupby("id_individu")[TARGET]
        .first()
        .value_counts()
        .sort_index()
        .to_string()
    )

    if "grossissement" not in df.columns:
        raise ValueError(
            "La colonne 'grossissement' est absente du CSV."
        )

    # --------------------------------------------------------
    # Évaluation des configurations
    # --------------------------------------------------------

    resume_global = []
    toutes_predictions = []

    for configuration in CONFIGURATIONS:

        print("\n" + "=" * 65)
        print("CONFIGURATION :", configuration)
        print("=" * 65)

        if configuration == "toutes_les_images":
            masque = np.ones(
                len(df),
                dtype=bool,
            )

        else:
            masque = (
                df["grossissement"]
                .astype(str)
                .str.lower()
                == configuration.lower()
            ).to_numpy()

        df_config = df.loc[masque].reset_index(
            drop=True
        )

        X_config = X_complet[masque]

        print("Images :", len(df_config))
        print(
            "Individus :",
            df_config["id_individu"].nunique(),
        )
        print(
            "Ordres :",
            df_config[TARGET].nunique(),
        )

        if (
            df_config.empty
            or df_config[TARGET].nunique() < 2
        ):
            print(
                "Configuration ignorée : "
                "données insuffisantes."
            )
            continue

        dossier_config = (
            args.output / configuration
        )

        dossier_config.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ----------------------------------------------------
        # Validation Leave-One-Lot-Out
        # ----------------------------------------------------

        predictions_lolo, metriques_lolo = evaluer_lolo(
            X_config,
            df_config,
            dossier_config,
            configuration,
        )

        if metriques_lolo is not None:

            resume_global.append({
                "configuration": configuration,
                "evaluation": "LOLO",
                **metriques_lolo,
            })

            print(
                "\nRésultats LOLO :",
                metriques_lolo,
            )

        else:
            print("\nAucun fold LOLO valide.")

        # ----------------------------------------------------
        # Validation croisée par individu
        # ----------------------------------------------------

        predictions_cv, metriques_cv = evaluer_cv(
            X_config,
            df_config,
            dossier_config,
            configuration,
        )

        for metriques in metriques_cv:
            resume_global.append({
                "configuration": configuration,
                "evaluation": "CV",
                **metriques,
            })

        if metriques_cv:

            tableau_cv = pd.DataFrame(
                metriques_cv
            )

            colonnes = [
                "repetition",
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "reference_hasard",
            ]

            print("\nRésultats CV :")

            print(
                tableau_cv[colonnes].to_string(
                    index=False
                )
            )

            print("\nMoyenne CV :")

            print(
                tableau_cv[
                    [
                        "accuracy",
                        "balanced_accuracy",
                        "macro_f1",
                    ]
                ].mean().to_string()
            )

            print(
                "Référence hasard uniforme : "
                f"{tableau_cv['reference_hasard'].iloc[0]:.1%}"
            )

        # ----------------------------------------------------
        # Regroupement des prédictions
        # ----------------------------------------------------

        toutes_predictions.extend(
            predictions_lolo
        )

        toutes_predictions.extend(
            predictions_cv
        )

        # ----------------------------------------------------
        # Sauvegarde du modèle final si demandée
        # ----------------------------------------------------

        if args.sauver == configuration:

            sauvegarder_modele(
                X_config,
                df_config,
                configuration,
                args.output,
                processor,
            )

    # --------------------------------------------------------
    # Sauvegarde des résultats globaux
    # --------------------------------------------------------

    pd.DataFrame(
        resume_global
    ).to_csv(
        args.output / "resultats_resume.csv",
        index=False,
    )

    if toutes_predictions:

        predictions_df = pd.DataFrame(
            toutes_predictions
        )

        predictions_df.to_csv(
            args.output / "predictions_individus.csv",
            index=False,
        )

    print("\n" + "=" * 65)
    print("TERMINÉ")
    print("=" * 65)

    print(
        "Résultats :",
        args.output.resolve(),
    )


if __name__ == "__main__":
    main()
