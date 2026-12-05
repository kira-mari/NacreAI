
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

import torch
from torch.utils.data import Dataset, DataLoader

from PIL import Image

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

DATA_DIR = Path("dataset_etudiants")
CSV_PATH = DATA_DIR / "dataset_nacre_train.csv"

RESULTS_DIR = Path("experiments/results_robust")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
BATCH_SIZE = 8
N_SPLITS = 3

# On commence avec les deux genres qui ont plusieurs individus
SELECTED_GENRES = ["Haliotis", "Pinctada"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device utilisé :", DEVICE)


# ============================================================
# 2. REPRODUCTIBILITE
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ============================================================
# 3. CHARGEMENT ET PREPARATION DU CSV
# ============================================================

print("\n========== CHARGEMENT DU DATASET ==========")

df = pd.read_csv(CSV_PATH)

print("Nombre initial de lignes :", len(df))

# Suppression des lignes sans genre ou informations nécessaires
df = df.dropna(
    subset=["genre", "lot", "individu",
            "dossier", "sous_dossier", "nom_image"]
).copy()

# Garder uniquement les deux genres sélectionnés
df = df[df["genre"].isin(SELECTED_GENRES)].copy()

# Construire le chemin de chaque image
df["image_path"] = df.apply(
    lambda row:
        DATA_DIR
        / str(row["dossier"])
        / str(row["sous_dossier"])
        / str(row["nom_image"]),
    axis=1
)

# Construire un identifiant d'individu
# Toutes les images d'un même individu auront le même identifiant
df["individual_id"] = (
    df["lot"].astype(str)
    + "_"
    + df["individu"].astype(str)
)

df = df.reset_index(drop=True)

print("Images des genres sélectionnés :", len(df))

print("\nRépartition des genres :")
print(df["genre"].value_counts())

print("\nNombre d'individus par genre :")
print(
    df.groupby("genre")["individual_id"].nunique()
)


# ============================================================
# 4. FONCTION DE LECTURE DES IMAGES TIFF
# ============================================================

def load_nacre_image(path):

    """
    Lit un TIFF avec tifffile et retourne une image RGB.
    """

    image = tifffile.imread(path)

    # Image en niveaux de gris
    if image.ndim == 2:

        image = np.stack(
            [image, image, image],
            axis=-1
        )

    elif image.ndim == 3:

        # Passage CHW -> HWC si nécessaire
        if (
            image.shape[0] in (3, 4)
            and image.shape[-1] not in (3, 4)
        ):
            image = np.transpose(
                image,
                (1, 2, 0)
            )

        # Suppression du canal alpha
        if image.shape[-1] == 4:
            image = image[:, :, :3]

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(
            f"Format non pris en charge : {image.shape}"
        )

    # Conversion des valeurs en uint8
    if image.dtype != np.uint8:

        if np.issubdtype(image.dtype, np.integer):

            max_value = np.iinfo(image.dtype).max

            image = (
                image.astype(np.float32)
                / max_value
                * 255
            )

        else:

            image = np.nan_to_num(image)

            if image.max() <= 1:
                image = image * 255

        image = np.clip(
            image, 0, 255
        ).astype(np.uint8)

    return Image.fromarray(image).convert("RGB")


# ============================================================
# 5. VERIFICATION DES IMAGES
# ============================================================

print("\n========== VERIFICATION DES TIFF ==========")

valid_indices = []
invalid_images = []

for idx, row in df.iterrows():

    path = row["image_path"]

    try:

        if not path.is_file():
            raise FileNotFoundError("Fichier absent")

        # On teste réellement le décodage
        image = load_nacre_image(path)

        valid_indices.append(idx)

    except Exception as e:

        invalid_images.append({
            "image": str(path),
            "genre": row["genre"],
            "individual_id": row["individual_id"],
            "erreur": repr(e)
        })

        print("Image rejetée :", path.name)
        print("Erreur :", repr(e))


df = df.loc[valid_indices].reset_index(drop=True)

print("\nImages conservées :", len(df))
print("Images rejetées :", len(invalid_images))

if invalid_images:

    pd.DataFrame(invalid_images).to_csv(
        RESULTS_DIR / "images_rejetees.csv",
        index=False
    )

    print("Liste des images rejetées sauvegardée.")


# ============================================================
# 6. VERIFICATION DES GROUPES
# ============================================================

print("\n========== VERIFICATION DES INDIVIDUS ==========")

# Un même individu doit correspondre à un seul genre
group_label_counts = (
    df.groupby("individual_id")["genre"].nunique()
)

if (group_label_counts > 1).any():

    raise ValueError(
        "Un même individual_id possède plusieurs genres. "
        "Vérifie la construction de individual_id."
    )

print(
    df.groupby("genre")["individual_id"].nunique()
)

# Vérifier que chaque classe possède assez d'individus
group_counts = (
    df.groupby("genre")["individual_id"].nunique()
)

if group_counts.min() < N_SPLITS:

    raise ValueError(
        "Pas assez d'individus dans une classe "
        "pour effectuer cette validation croisée."
    )


# ============================================================
# 7. DATASET PYTORCH
# ============================================================

class NacreDataset(Dataset):

    def __init__(self, dataframe):

        self.df = dataframe.reset_index(drop=True)

        # Normalisation ImageNet utilisée par DINOv2
        self.mean = torch.tensor(
            [0.485, 0.456, 0.406]
        ).view(3, 1, 1)

        self.std = torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(3, 1, 1)

    def __len__(self):

        return len(self.df)

    def __getitem__(self, idx):

        path = self.df.loc[idx, "image_path"]

        image = load_nacre_image(path)

        # Redimensionnement
        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BICUBIC
        )

        # PIL -> numpy
        image = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        # HWC -> CHW
        image = torch.from_numpy(
            image.transpose(2, 0, 1)
        )

        # Normalisation
        image = (image - self.mean) / self.std

        return image


# ============================================================
# 8. CHARGEMENT DE DINOV2
# ============================================================

print("\n========== CHARGEMENT DE DINOV2 ==========")

dinov2 = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vits14"
)

dinov2 = dinov2.to(DEVICE)

# On gèle les paramètres de DINOv2
dinov2.eval()

for param in dinov2.parameters():
    param.requires_grad = False

print("DINOv2 chargé !")


# ============================================================
# 9. EXTRACTION DES FEATURES
# ============================================================

print("\n========== EXTRACTION DES FEATURES ==========")

dataset = NacreDataset(df)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

all_features = []

with torch.inference_mode():

    for batch_idx, images in enumerate(loader):

        images = images.to(DEVICE)

        features = dinov2(images)

        all_features.append(
            features.cpu().numpy()
        )

        if (batch_idx + 1) % 10 == 0:

            print(
                f"Batch {batch_idx + 1}/{len(loader)} traité"
            )


X = np.concatenate(
    all_features,
    axis=0
)

print("\nExtraction terminée !")
print("Dimension de X :", X.shape)


# ============================================================
# 10. PREPARATION DES LABELS ET DES GROUPES
# ============================================================

# X = caractéristiques extraites par DINOv2
# y = genres corrects
# groups = identifiants des individus

classes = np.array(SELECTED_GENRES)

y = df["genre"].to_numpy()

groups = df["individual_id"].to_numpy()

print("\nNombre d'images :", len(X))
print("Nombre de features par image :", X.shape[1])
print("Nombre d'individus :", len(np.unique(groups)))


# ============================================================
# 11. VALIDATION CROISEE PAR INDIVIDU
# ============================================================

print("\n========== STRATIFIED GROUP K-FOLD ==========")

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=SEED
)

oof_predictions = np.empty(
    len(y),
    dtype=object
)

oof_predictions[:] = None

fold_results = []

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    print(f"\n========== FOLD {fold}/{N_SPLITS} ==========")

    X_train = X[train_idx]
    X_val = X[val_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]

    groups_train = groups[train_idx]
    groups_val = groups[val_idx]

    # Vérification stricte de l'absence de fuite
    overlap = set(groups_train) & set(groups_val)

    if overlap:

        raise RuntimeError(
            f"Fuite de données détectée : {overlap}"
        )

    print(
        "Individus train :",
        len(np.unique(groups_train))
    )

    print(
        "Individus validation :",
        len(np.unique(groups_val))
    )

    print("Répartition train :")
    print(pd.Series(y_train).value_counts())

    print("Répartition validation :")
    print(pd.Series(y_val).value_counts())

    if len(np.unique(y_train)) != len(classes):

        raise ValueError(
            f"Fold {fold} : une classe est absente du train."
        )

    if len(np.unique(y_val)) != len(classes):

        raise ValueError(
            f"Fold {fold} : une classe est absente de la validation. "
            "Il faut revoir la stratégie de découpage."
        )

    # Le scaler est ajusté uniquement sur le train
    # Le classifieur est également entraîné uniquement sur le train
    classifier = Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=SEED
        ))
    ])

    print("\nEntraînement du classifieur...")

    classifier.fit(
        X_train,
        y_train
    )

    # Prédictions sur les individus jamais vus
    y_pred = classifier.predict(X_val)

    oof_predictions[val_idx] = y_pred

    # Métriques du fold
    accuracy = accuracy_score(
        y_val,
        y_pred
    )

    macro_f1 = f1_score(
        y_val,
        y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    print("\nAccuracy :", round(accuracy, 4))
    print("Macro-F1 :", round(macro_f1, 4))

    print("\nRapport de classification :")

    print(
        classification_report(
            y_val,
            y_pred,
            labels=classes,
            zero_division=0
        )
    )

    fold_results.append({
        "fold": fold,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "train_images": len(train_idx),
        "val_images": len(val_idx),
        "train_individuals": len(np.unique(groups_train)),
        "val_individuals": len(np.unique(groups_val))
    })


# ============================================================
# 12. EVALUATION GLOBALE OUT-OF-FOLD
# ============================================================

print("\n========== RESULTATS GLOBAUX ==========")

if any(pred is None for pred in oof_predictions):

    raise RuntimeError(
        "Certaines images n'ont pas reçu de prédiction."
    )

oof_predictions = np.asarray(
    oof_predictions,
    dtype=str
)

global_accuracy = accuracy_score(
    y,
    oof_predictions
)

global_macro_f1 = f1_score(
    y,
    oof_predictions,
    labels=classes,
    average="macro",
    zero_division=0
)

print("\nAccuracy globale :", round(global_accuracy, 4))
print("Macro-F1 global :", round(global_macro_f1, 4))

print("\nRapport global :")

print(
    classification_report(
        y,
        oof_predictions,
        labels=classes,
        zero_division=0
    )
)


# ============================================================
# 13. SAUVEGARDE DES RESULTATS
# ============================================================

fold_df = pd.DataFrame(fold_results)

fold_df.to_csv(
    RESULTS_DIR / "fold_metrics.csv",
    index=False
)

metrics = pd.DataFrame([{
    "accuracy_oof": global_accuracy,
    "macro_f1_oof": global_macro_f1,
    "accuracy_mean_folds": fold_df["accuracy"].mean(),
    "accuracy_std_folds": fold_df["accuracy"].std(),
    "macro_f1_mean_folds": fold_df["macro_f1"].mean(),
    "macro_f1_std_folds": fold_df["macro_f1"].std(),
    "n_images": len(df),
    "n_individuals": len(np.unique(groups)),
    "n_classes": len(classes),
    "n_folds": N_SPLITS
}])

metrics.to_csv(
    RESULTS_DIR / "metrics.csv",
    index=False
)

predictions_df = df.copy()

predictions_df["true_genre"] = y
predictions_df["predicted_genre"] = oof_predictions

predictions_df.to_csv(
    RESULTS_DIR / "predictions.csv",
    index=False
)


# ============================================================
# 14. MATRICE DE CONFUSION
# ============================================================

cm = confusion_matrix(
    y,
    oof_predictions,
    labels=classes
)

fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(cm)

ax.set_xticks(range(len(classes)))
ax.set_yticks(range(len(classes)))

ax.set_xticklabels(classes, rotation=45)
ax.set_yticklabels(classes)

ax.set_xlabel("Genre prédit")
ax.set_ylabel("Vrai genre")

ax.set_title("Matrice de confusion - DINOv2 + Logistic Regression")

for i in range(len(classes)):
    for j in range(len(classes)):

        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

fig.colorbar(im, ax=ax)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()


# ============================================================
# 15. FIN
# ============================================================

print("\n========== EXPERIMENTATION TERMINEE ==========")

print("Résultats sauvegardés dans :", RESULTS_DIR)

print("\nFichiers générés :")
print("- metrics.csv")
print("- fold_metrics.csv")
print("- predictions.csv")
print("- confusion_matrix.png")
print("- images_rejetees.csv")
