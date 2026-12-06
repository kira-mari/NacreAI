
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageFile
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel


MODEL_NAME = "facebook/dinov2-small"
EXTRACTION_VERSION = "dinov2_cls_mean_patches_v2"
CONFIGURATIONS = ["200x200", "200x500", "200x1500", "toutes_les_images"]
CLASSES = ["Bivalve", "Gasteropode"]


def construire_chemins(df, racine_images):
    chemins = []

    for _, ligne in df.iterrows():
        if "chemin_image" in df.columns and pd.notna(ligne["chemin_image"]):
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
        "classe",
        "lot",
        "individu",
        "dossier",
        "sous_dossier",
        "nom_image",
    ]

    manquantes = [c for c in colonnes_requises if c not in df.columns]

    if manquantes:
        raise ValueError(f"Colonnes manquantes dans le CSV : {manquantes}")

    df = df[df["dossier"].astype(str).str.lower() == "micro"].copy()

    df["classe"] = df["classe"].astype(str).str.strip()
    df["lot"] = df["lot"].astype(str).str.strip()
    df["individu"] = df["individu"].astype(str).str.strip()

    df["id_individu"] = df["lot"] + "_" + df["individu"]

    df = df[df["classe"].isin(CLASSES)].copy()

    incoherences = df.groupby("id_individu")["classe"].nunique()
    incoherences = incoherences[incoherences > 1]

    if len(incoherences):
        raise ValueError(
            "Certains individus possèdent plusieurs classes : "
            + ", ".join(incoherences.index.astype(str))
        )

    df["chemin_image"] = construire_chemins(df, racine_images)
    df = df.reset_index(drop=True)

    return df


def creer_signature(df, processor):
    fichiers = []

    for chemin in df["chemin_image"]:
        chemin = Path(chemin)

        if chemin.exists():
            stat = chemin.stat()
            fichiers.append(
                {
                    "path": str(chemin.resolve()),
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            )
        else:
            fichiers.append(
                {
                    "path": str(chemin),
                    "missing": True,
                }
            )

    signature = {
        "model": MODEL_NAME,
        "extraction_version": EXTRACTION_VERSION,
        "processor": processor.to_dict(),
        "files": fichiers,
    }

    contenu = json.dumps(signature, sort_keys=True, default=str)
    empreinte = hashlib.sha256(contenu.encode("utf-8")).hexdigest()

    return signature, empreinte


def extraire_features(df, processor, model, device, cache_path, batch_size):
    signature, empreinte = creer_signature(df, processor)

    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as cache:
                ancienne_signature = str(cache["signature"].item())
                ancienne_empreinte = str(cache["empreinte"].item())

                if ancienne_empreinte == empreinte:
                    X = cache["X"]
                    indices = cache["indices"]

                    if len(X) == len(indices):
                        print("Cache valide : caractéristiques chargées.")
                        return X, indices

            print("Cache ancien ou incompatible : nouvelle extraction.")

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
                    image = image.convert("RGB")
                    images.append(image.copy())
                    indices_batch.append(index)

            except Exception as exc:
                warnings.warn(f"Image ignorée : {chemin} ({exc})")

        if not images:
            continue

        try:
            inputs = processor(images=images, return_tensors="pt")
            inputs = {
                nom: valeur.to(device)
                for nom, valeur in inputs.items()
            }

            with torch.no_grad():
                sorties = model(**inputs)
                tokens = sorties.last_hidden_state

                cls = tokens[:, 0, :]
                moyenne_patchs = tokens[:, 1:, :].mean(dim=1)

                features = torch.cat(
                    [cls, moyenne_patchs],
                    dim=1,
                )

            features = features.cpu().numpy()

            toutes_features.append(features)
            tous_indices.extend(indices_batch)

        except Exception as exc:
            warnings.warn(
                f"Lot d'images ignoré ({debut}:{fin}) : {exc}"
            )

        if (fin % (batch_size * 10) == 0) or fin == len(df):
            print(f"Extraction : {fin}/{len(df)} images")

    if not toutes_features:
        raise RuntimeError("Aucune image n'a pu être traitée.")

    X = np.concatenate(toutes_features, axis=0)
    indices = np.asarray(tous_indices, dtype=int)

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        cache_path,
        X=X,
        indices=indices,
        signature=np.asarray(json.dumps(signature, sort_keys=True, default=str)),
        empreinte=np.asarray(empreinte),
    )

    return X, indices


def calculer_poids_individus(df_train):
    informations = df_train.groupby("id_individu").agg(
        classe=("classe", "first"),
        nombre_images=("classe", "size"),
    )

    nombre_individus_par_classe = (
        informations.groupby("classe").size().to_dict()
    )

    poids = []

    for _, ligne in df_train.iterrows():
        nombre_images = informations.loc[
            ligne["id_individu"], "nombre_images"
        ]

        nombre_individus = nombre_individus_par_classe[
            ligne["classe"]
        ]

        poids.append(
            1.0 / (nombre_images * nombre_individus)
        )

    return np.asarray(poids, dtype=float) / np.mean(poids)


def entrainer_modele(X_train, y_train, poids, seed=42):
    scaler = StandardScaler()

    try:
        scaler.fit(X_train, sample_weight=poids)
    except TypeError:
        scaler.fit(X_train)

    X_train_scaled = scaler.transform(X_train)

    classifier = LogisticRegression(
        C=0.1,
        max_iter=1000,
        random_state=seed,
    )

    classifier.fit(
        X_train_scaled,
        y_train,
        sample_weight=poids,
    )

    return scaler, classifier


def predire_individus(
    X,
    df,
    indices_train,
    indices_test,
    seed=42,
):
    df_train = df.iloc[indices_train].copy()
    df_test = df.iloc[indices_test].copy()

    y_train = df_train["classe"].to_numpy()
    poids = calculer_poids_individus(df_train)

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

    for individu in df_test["id_individu"].unique():
        positions = np.where(
            df_test["id_individu"].to_numpy() == individu
        )[0]

        proba_moyennes = probabilites[positions].mean(axis=0)
        prediction = classes_modele[np.argmax(proba_moyennes)]

        vrai = df_test.iloc[positions[0]]["classe"]
        lot = df_test.iloc[positions[0]]["lot"]

        resultat = {
            "id_individu": individu,
            "lot": lot,
            "vrai": vrai,
            "prediction": prediction,
        }

        for i, classe in enumerate(classes_modele):
            resultat[f"proba_{classe}"] = proba_moyennes[i]

        resultats.append(resultat)

    return resultats


def calculer_metriques(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
    }


def evaluer_lolo(X, df, dossier_sortie, configuration):
    resultats = []
    lots = sorted(df["lot"].unique())

    for lot_test in lots:
        indices_test = np.where(
            df["lot"].to_numpy() == lot_test
        )[0]

        indices_train = np.where(
            df["lot"].to_numpy() != lot_test
        )[0]

        classes_train = df.iloc[indices_train]["classe"].unique()

        if len(classes_train) < 2:
            print(
                f"LOLO ignoré pour le lot {lot_test} : "
                "une seule classe dans l'entraînement."
            )
            continue

        predictions = predire_individus(
            X,
            df,
            indices_train,
            indices_test,
            seed=42,
        )

        for prediction in predictions:
            prediction["lot_test"] = lot_test
            prediction["evaluation"] = "LOLO"
            resultats.append(prediction)

    if not resultats:
        return [], None

    predictions_df = pd.DataFrame(resultats)

    metriques = calculer_metriques(
        predictions_df["vrai"],
        predictions_df["prediction"],
    )

    matrice = confusion_matrix(
        predictions_df["vrai"],
        predictions_df["prediction"],
        labels=CLASSES,
    )

    pd.DataFrame(
        matrice,
        index=CLASSES,
        columns=CLASSES,
    ).to_csv(
        dossier_sortie / f"matrice_lolo_{configuration}.csv",
        index=True,
    )

    return resultats, metriques


def evaluer_cv(X, df, dossier_sortie, configuration, repetitions=3):
    individus = (
        df.groupby("id_individu")
        .agg(
            classe=("classe", "first"),
            lot=("lot", "first"),
        )
        .reset_index()
    )

    compte_classes = individus["classe"].value_counts()
    nombre_folds = min(5, int(compte_classes.min()))

    if nombre_folds < 2:
        print(
            f"CV impossible pour {configuration} : "
            "moins de deux individus dans une classe."
        )
        return [], []

    predictions_globales = []
    metriques_repetitions = []

    for repetition in range(repetitions):
        cv = StratifiedKFold(
            n_splits=nombre_folds,
            shuffle=True,
            random_state=42 + repetition,
        )

        predictions_repetition = []

        for train_ind, test_ind in cv.split(
            individus["id_individu"],
            individus["classe"],
        ):
            individus_train = set(
                individus.iloc[train_ind]["id_individu"]
            )
            individus_test = set(
                individus.iloc[test_ind]["id_individu"]
            )

            indices_train = np.where(
                df["id_individu"].isin(individus_train)
            )[0]

            indices_test = np.where(
                df["id_individu"].isin(individus_test)
            )[0]

            if set(df.iloc[indices_train]["id_individu"]) & set(
                df.iloc[indices_test]["id_individu"]
            ):
                raise RuntimeError("Fuite entre entraînement et test.")

            predictions = predire_individus(
                X,
                df,
                indices_train,
                indices_test,
                seed=42 + repetition,
            )

            for prediction in predictions:
                prediction["repetition"] = repetition + 1
                prediction["evaluation"] = "CV"
                predictions_repetition.append(prediction)

        predictions_df = pd.DataFrame(predictions_repetition)

        metriques = calculer_metriques(
            predictions_df["vrai"],
            predictions_df["prediction"],
        )

        metriques["repetition"] = repetition + 1
        metriques_repetitions.append(metriques)

        matrice = confusion_matrix(
            predictions_df["vrai"],
            predictions_df["prediction"],
            labels=CLASSES,
        )

        pd.DataFrame(
            matrice,
            index=CLASSES,
            columns=CLASSES,
        ).to_csv(
            dossier_sortie
            / f"matrice_cv_{configuration}_rep{repetition + 1}.csv",
            index=True,
        )

        predictions_globales.extend(predictions_repetition)

    return predictions_globales, metriques_repetitions


def sauvegarder_modele(X, df, configuration, dossier_sortie, processor):
    poids = calculer_poids_individus(df)
    y = df["classe"].to_numpy()

    scaler, classifier = entrainer_modele(
        X,
        y,
        poids,
        seed=42,
    )

    modele = {
        "scaler": scaler,
        "classifier": classifier,
        "model_name": MODEL_NAME,
        "processor_config": processor.to_dict(),
        "extraction_version": EXTRACTION_VERSION,
        "configuration": configuration,
        "feature_dimension": int(X.shape[1]),
        "classes": classifier.classes_.tolist(),
    }

    chemin = dossier_sortie / f"modele_micro_{configuration}.joblib"
    Xs = scaler.transform(X)
    centres = np.stack([Xs[y == c].mean(axis=0) for c in classifier.classes_])
    dist = np.linalg.norm(Xs[:, None, :] - centres[None, :, :], axis=2).min(axis=1)
    modele["hors_domaine"] = {"centres": centres, "seuil_distance": float(np.quantile(dist, 0.99))}
    ids = df["id_individu"].to_numpy()
    uniques = list(np.unique(ids))
    modele["voisins"] = {
        "ids": [str(i) for i in uniques],
        "classes": [str(df.loc[ids == i, "classe"].iloc[0]) for i in uniques],
        "vecteurs": np.stack([Xs[ids == i].mean(axis=0) for i in uniques]),
    }
    joblib.dump(modele, chemin)

    print(f"Modèle sauvegardé : {chemin}")


def analyser_erreurs(predictions):
    df_predictions = pd.DataFrame(predictions)

    if df_predictions.empty:
        return pd.DataFrame()

    erreurs = df_predictions[
        df_predictions["vrai"] != df_predictions["prediction"]
    ].copy()

    if erreurs.empty:
        return pd.DataFrame(
            columns=[
                "id_individu",
                "vrai",
                "nombre_erreurs",
                "nombre_evaluations",
                "taux_erreur",
            ]
        )

    resume = (
        df_predictions.groupby(["id_individu", "vrai"])
        .agg(
            nombre_evaluations=("prediction", "size"),
            nombre_erreurs=(
                "prediction",
                lambda valeurs: int(
                    (
                        valeurs
                        != df_predictions.loc[
                            valeurs.index, "vrai"
                        ]
                    ).sum()
                ),
            ),
        )
        .reset_index()
    )

    resume["taux_erreur"] = (
        resume["nombre_erreurs"] / resume["nombre_evaluations"]
    )

    return resume.sort_values(
        "taux_erreur",
        ascending=False,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("dataset_etudiants/dataset_nacre_train.csv"),
    )

    parser.add_argument(
        "--images",
        type=Path,
        default=Path("dataset_etudiants"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/step2_micro_combine"),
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

    args.output.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device :", device)
    print("Chargement du dataset...")

    df = charger_dataset(args.csv, args.images)

    print("Images micro :", len(df))
    print("Individus :", df["id_individu"].nunique())
    print("Répartition des classes :")
    print(df.groupby("id_individu")["classe"].first().value_counts())

    print("\nChargement de DINOv2...")

    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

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

    cache_path = args.output / "cache_features_micro.npz"

    print("\nExtraction des caractéristiques...")

    X_complet, indices_valides = extraire_features(
        df,
        processor,
        model,
        device,
        cache_path,
        args.batch_size,
    )

    df = df.iloc[indices_valides].reset_index(drop=True)

    print("Images exploitables :", len(df))
    print("Dimension des features :", X_complet.shape[1])
    print("Individus exploitables :", df["id_individu"].nunique())

    resume_global = []
    toutes_predictions = []

    for configuration in CONFIGURATIONS:
        print("\n" + "=" * 65)
        print("CONFIGURATION :", configuration)
        print("=" * 65)

        if configuration == "toutes_les_images":
            masque = np.ones(len(df), dtype=bool)
        else:
            masque = (
                df["grossissement"].astype(str).str.lower()
                == configuration.lower()
            )

        if "grossissement" not in df.columns:
            raise ValueError(
                "La colonne 'grossissement' est absente du CSV."
            )

        df_config = df.loc[masque].reset_index(drop=True)
        X_config = X_complet[masque]

        print("Images :", len(df_config))
        print("Individus :", df_config["id_individu"].nunique())

        if df_config.empty:
            print("Aucune image pour cette configuration.")
            continue

        if df_config["classe"].nunique() < 2:
            print("Une seule classe présente : configuration ignorée.")
            continue

        dossier_config = args.output / configuration
        dossier_config.mkdir(parents=True, exist_ok=True)

        predictions_lolo, metriques_lolo = evaluer_lolo(
            X_config,
            df_config,
            dossier_config,
            configuration,
        )

        if metriques_lolo is not None:
            ligne = {
                "configuration": configuration,
                "evaluation": "LOLO",
                **metriques_lolo,
            }
            resume_global.append(ligne)

            print("LOLO :", metriques_lolo)

        predictions_cv, metriques_cv = evaluer_cv(
            X_config,
            df_config,
            dossier_config,
            configuration,
            repetitions=3,
        )

        for metriques in metriques_cv:
            ligne = {
                "configuration": configuration,
                "evaluation": "CV",
                **metriques,
            }
            resume_global.append(ligne)

        if metriques_cv:
            tableau_cv = pd.DataFrame(metriques_cv)

            print("\nRésultats CV :")
            print(
                tableau_cv[
                    [
                        "repetition",
                        "balanced_accuracy",
                        "macro_f1",
                    ]
                ].to_string(index=False)
            )

            print("\nMoyenne CV :")
            print(
                tableau_cv[
                    ["balanced_accuracy", "macro_f1"]
                ].mean()
            )

        toutes_predictions.extend(predictions_lolo)
        toutes_predictions.extend(predictions_cv)

        if args.sauver == configuration:
            sauvegarder_modele(
                X_config,
                df_config,
                configuration,
                args.output,
                processor,
            )

    resume_df = pd.DataFrame(resume_global)
    resume_df.to_csv(
        args.output / "resultats_resume.csv",
        index=False,
    )

    predictions_df = pd.DataFrame(toutes_predictions)

    if not predictions_df.empty:
        predictions_df.to_csv(
            args.output / "predictions_individus.csv",
            index=False,
        )

        erreurs_df = analyser_erreurs(toutes_predictions)

        erreurs_df.to_csv(
            args.output / "erreurs_individus.csv",
            index=False,
        )

    print("\n" + "=" * 65)
    print("TERMINÉ")
    print("=" * 65)
    print("Résultats :", args.output.resolve())


if __name__ == "__main__":
    main()
