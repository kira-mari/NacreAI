"""
Etape 3 - Analyse macro de la nacre selon l'angle d'illumination.

Objectif :
- détecter automatiquement la coquille sur un fond sombre ;
- mesurer les couleurs sur la coquille, sans prendre le fond noir ;
- calculer des statistiques RGB et CIELAB approximatives ;
- comparer les mesures entre les angles d'illumination.

IMPORTANT :
- La segmentation suppose que la coquille se détache du fond (souvent noir).
- Le CIELAB est une approximation : pas de calibration colorimétrique caméra.
- L'analyse mesure la couleur photographiée selon l'angle d'illumination ;
  elle ne mesure pas directement l'angle de réflexion ni l'iridescence physique.
"""

import argparse
import json
import math
import re
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# CHEMINS ET PARAMETRES
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
STEP1_DIR = ROOT / "artifacts" / "step1"
INPUT_CSV = STEP1_DIR / "images_etudiants.csv"
OUTPUT_DIR = ROOT / "artifacts" / "step3"

MAX_SIDE = 1400

# Seuils de contrôle après détection de la coquille.
# Ils ne servent PAS à détecter le fond : celui-ci est détecté par Otsu.
DARK_THRESHOLD = 0.008
SATURATION_THRESHOLD = 0.995

# Une image est rejetée si la segmentation détecte une toute petite zone
# ou si trop peu de pixels de la coquille restent exploitables.
MIN_SHELL_AREA_RATIO = 0.002
MIN_VALID_RATIO_IN_SHELL = 0.20

# Erosion légère du masque pour éviter les pixels de contour/fond.
EROSION_RATIO = 0.008

# Nombre maximum de pixels échantillonnés par image pour calculer
# l'échelle CIELAB commune à toutes les images.
MAX_PIXELS_FOR_GLOBAL_SCALE = 12000

# Paramètres d'affichage
PLOT_DPI = 160


# ---------------------------------------------------------------------
# OUTILS GENERAUX
# ---------------------------------------------------------------------

def convertir_bool(valeur):
    if isinstance(valeur, (bool, np.bool_)):
        return bool(valeur)
    return str(valeur).strip().lower() in {"true", "1", "yes", "oui", "vrai"}


def lire_fraction(valeur):
    """Convertit '1/8', '0.25', etc. en nombre flottant."""
    if pd.isna(valeur):
        return np.nan
    s = str(valeur).strip().replace(",", ".")
    if "/" in s:
        a, b = s.split("/", 1)
        return float(a) / float(b)
    return float(s)


def trouver_colonne(df, choix):
    for nom in choix:
        if nom in df.columns:
            return nom
    raise ValueError(f"Aucune de ces colonnes n'existe : {choix}")


def normaliser_image(image):
    """Convertit une image OpenCV/PIL en RGB flottant dans [0, 1]."""
    if image is None:
        raise ValueError("Image illisible")

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3:
        if image.shape[2] == 4:
            image = image[:, :, :3]
        if image.shape[2] != 3:
            raise ValueError(f"Nombre de canaux non pris en charge : {image.shape}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"Dimensions d'image non prises en charge : {image.shape}")

    if np.issubdtype(image.dtype, np.integer):
        maximum = float(np.iinfo(image.dtype).max)
        rgb = image.astype(np.float32) / maximum
    else:
        rgb = image.astype(np.float32)
        finite = rgb[np.isfinite(rgb)]
        if finite.size == 0:
            raise ValueError("Image sans pixels finis")
        if finite.min() < 0:
            rgb = rgb - finite.min()
        vmax = float(np.nanpercentile(rgb, 99.9))
        if vmax > 1.0:
            rgb = rgb / vmax

    return np.clip(rgb, 0.0, 1.0)


def charger_image(chemin):
    """Lecture TIFF/JPEG/PNG, puis réduction sans modifier le fichier original."""
    chemin = str(chemin)
    image = cv2.imread(chemin, cv2.IMREAD_UNCHANGED)

    if image is None:
        # Deuxième tentative avec Pillow.
        from PIL import Image
        with Image.open(chemin) as im:
            image = np.array(im)

        if image.ndim == 3 and image.shape[2] >= 3:
            image = image[:, :, :3][:, :, ::-1]  # RGB -> BGR pour normaliser_image

    rgb = normaliser_image(image)

    h, w = rgb.shape[:2]
    facteur = min(1.0, MAX_SIDE / max(h, w))
    if facteur < 1.0:
        nouvelle_taille = (max(1, int(round(w * facteur))),
                           max(1, int(round(h * facteur))))
        rgb = cv2.resize(rgb, nouvelle_taille, interpolation=cv2.INTER_AREA)

    return rgb


# ---------------------------------------------------------------------
# DETECTION AUTOMATIQUE DE LA COQUILLE
# ---------------------------------------------------------------------

def detecter_coquille(rgb):
    """
    Détecte le plus grand objet clair sur fond sombre avec Otsu.
    Renvoie un masque booléen de la coquille.

    Cette méthode est adaptée aux images où la coquille est détachée
    d'un fond sombre. Elle doit être vérifiée sur plusieurs individus.
    """
    gris = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

    # Otsu estime automatiquement un seuil séparant le fond sombre
    # de l'objet plus clair.
    _, masque = cv2.threshold(
        gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Nettoyage des petits points isolés.
    h, w = gris.shape
    taille = max(3, int(round(min(h, w) * 0.008)))
    if taille % 2 == 0:
        taille += 1
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (taille, taille))

    masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, noyau)
    masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau)

    # Garder la plus grande composante connexe.
    nombre, etiquettes, stats, _ = cv2.connectedComponentsWithStats(
        (masque > 0).astype(np.uint8), connectivity=8
    )
    if nombre <= 1:
        raise ValueError("Aucune coquille détectée")

    composantes = stats[1:, cv2.CC_STAT_AREA]
    indice = 1 + int(np.argmax(composantes))
    masque = (etiquettes == indice)

    aire_ratio = float(masque.mean())
    if aire_ratio < MIN_SHELL_AREA_RATIO:
        raise ValueError(
            f"Zone détectée trop petite ({aire_ratio:.4f} de l'image)"
        )

    # Erosion légère pour retirer les pixels du bord de la coquille.
    rayon = max(1, int(round(min(h, w) * EROSION_RATIO)))
    noyau_erode = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * rayon + 1, 2 * rayon + 1)
    )
    masque_erode = cv2.erode(
        masque.astype(np.uint8), noyau_erode, iterations=1
    ) > 0

    # Si l'érosion retire presque tout, garder le masque initial.
    if masque_erode.sum() < 0.5 * masque.sum():
        masque_erode = masque

    return masque_erode


# ---------------------------------------------------------------------
# COULEURS ET CIELAB APPROXIMATIF
# ---------------------------------------------------------------------

def srgb_vers_lineaire(rgb):
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4
    )


def rgb_lineaire_vers_xyz(rgb):
    matrice = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)
    return rgb @ matrice.T


def xyz_vers_lab(xyz, echelle_commune):
    """CIELAB D65 approximatif, avec une même échelle pour toutes les images."""
    blanc = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    xyz_n = xyz / max(float(echelle_commune), 1e-12)
    t = xyz_n / blanc

    delta = 6.0 / 29.0
    seuil = delta ** 3
    f = np.where(
        t > seuil,
        np.cbrt(np.maximum(t, 0.0)),
        t / (3 * delta ** 2) + 4.0 / 29.0
    )

    L = 116.0 * f[:, 1] - 16.0
    a = 500.0 * (f[:, 0] - f[:, 1])
    b = 200.0 * (f[:, 1] - f[:, 2])
    return np.column_stack([L, a, b])


def analyser_image(row):
    """Détecte la coquille et extrait les pixels de couleur utilisables."""
    chemin = row["chemin"]
    rgb = charger_image(chemin)
    masque_coquille = detecter_coquille(rgb)

    # Retirer les pixels trop sombres et les pixels proches de la saturation.
    luminance = (
        0.2126 * rgb[:, :, 0]
        + 0.7152 * rgb[:, :, 1]
        + 0.0722 * rgb[:, :, 2]
    )
    maximum = rgb.max(axis=2)

    masque_valide = (
        masque_coquille
        & (luminance > DARK_THRESHOLD)
        & (maximum < SATURATION_THRESHOLD)
    )

    nb_coquille = int(masque_coquille.sum())
    nb_valides = int(masque_valide.sum())
    ratio_valide = nb_valides / max(nb_coquille, 1)

    if ratio_valide < MIN_VALID_RATIO_IN_SHELL:
        raise ValueError(
            f"Trop peu de pixels valides dans la coquille ({ratio_valide:.1%})"
        )

    pixels_rgb = rgb[masque_valide]
    pixels_lineaires = srgb_vers_lineaire(pixels_rgb)

    # Correction d'exposition approximative : t / N².
    temps = lire_fraction(row["obturation"])
    ouverture = float(row["ouverture"])
    if not np.isfinite(temps) or temps <= 0:
        raise ValueError("Temps d'obturation invalide")
    if not np.isfinite(ouverture) or ouverture <= 0:
        raise ValueError("Ouverture invalide")

    facteur_exposition = temps / (ouverture ** 2)
    pixels_corriges = pixels_lineaires / facteur_exposition

    # Echantillon pour calculer ensuite une échelle CIELAB commune.
    if len(pixels_corriges) > MAX_PIXELS_FOR_GLOBAL_SCALE:
        indices = np.linspace(
            0, len(pixels_corriges) - 1,
            MAX_PIXELS_FOR_GLOBAL_SCALE
        ).astype(int)
        echantillon = pixels_corriges[indices]
    else:
        echantillon = pixels_corriges

    # Statistiques RGB corrigées (valeurs relatives, pas des couleurs calibrées).
    rgb_moyen = pixels_corriges.mean(axis=0)
    rgb_med = np.median(pixels_corriges, axis=0)

    return {
        "chemin": str(chemin),
        "id_individu": str(row["id_individu"]),
        "classe": str(row["classe"]),
        "piece": str(row["piece"]),
        "angle": float(row["angle"]),
        "grossissement": row.get("grossissement", np.nan),
        "pixels_valides": ratio_valide,
        "pixels_coquille": nb_coquille,
        "pixels_retenus": nb_valides,
        "facteur_exposition": facteur_exposition,
        "R_moyen_corrige": float(rgb_moyen[0]),
        "G_moyen_corrige": float(rgb_moyen[1]),
        "B_moyen_corrige": float(rgb_moyen[2]),
        "R_mediane_corrige": float(rgb_med[0]),
        "G_mediane_corrige": float(rgb_med[1]),
        "B_mediane_corrige": float(rgb_med[2]),
        "_echantillon_lineaire": echantillon,
        "_pixels_lineaires": pixels_corriges,
    }


# ---------------------------------------------------------------------
# TRAITEMENT ET SORTIES
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="Relancer le traitement (le script recalcule toujours les images).")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Paramètre conservé pour compatibilité ; traitement séquentiel.")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Fichier introuvable : {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)

    # Le CSV step1 ne contient pas de colonne "chemin" : il stocke
    # le chemin en trois morceaux (dossier, sous_dossier, nom_image).
    colonne_modalite = trouver_colonne(df, ["modalite", "modality"])
    colonne_dossier = trouver_colonne(df, ["dossier"])
    colonne_sous_dossier = trouver_colonne(df, ["sous_dossier"])
    colonne_nom_image = trouver_colonne(df, ["nom_image"])
    colonne_id = trouver_colonne(df, ["id_individu"])
    colonne_classe = trouver_colonne(df, ["classe", "class"])
    colonne_piece = trouver_colonne(df, ["piece", "pièce"])
    colonne_angle = trouver_colonne(df, ["angle_illumination", "angle"])
    colonne_obturation = trouver_colonne(df, ["obturation", "temps_exposition"])
    colonne_ouverture = trouver_colonne(df, ["ouverture", "aperture"])

    df = df[df[colonne_modalite].astype(str).str.lower() == "macro"].copy()

    if "existe" in df.columns:
        df = df[df["existe"].apply(convertir_bool)].copy()

    # Reconstruire les chemins absolus depuis la racine du projet.
    df["chemin"] = df.apply(
        lambda r: str(
            ROOT / "dataset_etudiants"
            / str(r[colonne_dossier])
            / str(r[colonne_sous_dossier])
            / str(r[colonne_nom_image])
        ),
        axis=1,
    )

    df = df.rename(columns={
        colonne_id: "id_individu",
        colonne_classe: "classe",
        colonne_piece: "piece",
        colonne_angle: "angle",
        colonne_obturation: "obturation",
        colonne_ouverture: "ouverture",
    })

    df = df.dropna(subset=[
        "chemin", "id_individu", "classe", "piece",
        "angle", "obturation", "ouverture"
    ]).copy()

    df["angle"] = pd.to_numeric(df["angle"], errors="coerce")
    df["ouverture"] = pd.to_numeric(df["ouverture"], errors="coerce")
    df = df.dropna(subset=["angle", "ouverture"])

    # Vérification des fichiers présents.
    df = df[df["chemin"].apply(lambda p: Path(str(p)).is_file())].copy()

    print("=" * 65)
    print("ETAPE 3 - ANALYSE MACRO CIELAB")
    print("=" * 65)
    print("Images macro candidates :", len(df))
    print("Individus :", sorted(df["id_individu"].astype(str).unique()))

    resultats = []
    erreurs = []
    echantillons = []

    for numero, (_, row) in enumerate(df.iterrows(), start=1):
        try:
            resultat = analyser_image(row)
            echantillons.append(resultat.pop("_echantillon_lineaire"))
            resultat["_pixels_lineaires"] = resultat.pop("_pixels_lineaires")
            resultats.append(resultat)
        except Exception as exc:
            erreurs.append({
                "chemin": str(row["chemin"]),
                "id_individu": str(row["id_individu"]),
                "classe": str(row["classe"]),
                "piece": str(row["piece"]),
                "angle": row["angle"],
                "erreur": str(exc),
            })

        if numero % 25 == 0 or numero == len(df):
            print(f"Progression : {numero}/{len(df)}")

    if not resultats:
        raise RuntimeError("Aucune image n'a pu être analysée.")

    # Une échelle commune est calculée à partir des luminances corrigées
    # échantillonnées sur toutes les images retenues.
    luminances = []
    for ech in echantillons:
        xyz = rgb_lineaire_vers_xyz(ech)
        luminances.append(xyz[:, 1])

    echelle_commune = float(np.percentile(np.concatenate(luminances), 99))
    echelle_commune = max(echelle_commune, 1e-12)

    lignes_stats = []
    for r in resultats:
        xyz = rgb_lineaire_vers_xyz(r["_pixels_lineaires"])
        lab = xyz_vers_lab(xyz, echelle_commune)

        ligne = {k: v for k, v in r.items() if not k.startswith("_")}
        ligne.update({
            "L_moyen": float(np.mean(lab[:, 0])),
            "a_moyen": float(np.mean(lab[:, 1])),
            "b_moyen": float(np.mean(lab[:, 2])),
            "L_mediane": float(np.median(lab[:, 0])),
            "a_mediane": float(np.median(lab[:, 1])),
            "b_mediane": float(np.median(lab[:, 2])),
            "echelle_lab_commune": echelle_commune,
        })
        lignes_stats.append(ligne)

    stats = pd.DataFrame(lignes_stats)
    erreurs_df = pd.DataFrame(erreurs)

    # Une ligne par individu / pièce / angle.
    cles = ["id_individu", "classe", "piece", "angle"]
    courbes = (
        stats.groupby(cles, dropna=False)
        .agg(
            nombre_images=("chemin", "count"),
            L_moyen=("L_moyen", "mean"),
            a_moyen=("a_moyen", "mean"),
            b_moyen=("b_moyen", "mean"),
            L_mediane=("L_mediane", "median"),
            a_mediane=("a_mediane", "median"),
            b_mediane=("b_mediane", "median"),
            pixels_valides_moy=("pixels_valides", "mean"),
        )
        .reset_index()
        .sort_values(["id_individu", "piece", "angle"])
    )

    # Amplitude observée entre les angles pour chaque individu et pièce.
    features = []
    for (individu, classe, piece), groupe in courbes.groupby(
        ["id_individu", "classe", "piece"]
    ):
        features.append({
            "id_individu": individu,
            "classe": classe,
            "piece": piece,
            "nombre_angles": groupe["angle"].nunique(),
            "amplitude_L": groupe["L_moyen"].max() - groupe["L_moyen"].min(),
            "amplitude_a": groupe["a_moyen"].max() - groupe["a_moyen"].min(),
            "amplitude_b": groupe["b_moyen"].max() - groupe["b_moyen"].min(),
            "amplitude_couleur_approx": float(np.sqrt(
                (groupe["L_moyen"].max() - groupe["L_moyen"].min()) ** 2
                + (groupe["a_moyen"].max() - groupe["a_moyen"].min()) ** 2
                + (groupe["b_moyen"].max() - groupe["b_moyen"].min()) ** 2
            )),
        })

    features_df = pd.DataFrame(features)

    # Sauvegardes.
    stats.to_csv(OUTPUT_DIR / "stats_images_macro.csv", index=False, encoding="utf-8-sig")
    courbes.to_csv(OUTPUT_DIR / "courbes_cielab.csv", index=False, encoding="utf-8-sig")
    features_df.to_csv(OUTPUT_DIR / "features_macro_cielab.csv", index=False, encoding="utf-8-sig")
    erreurs_df.to_csv(OUTPUT_DIR / "erreurs_lecture_macro.csv", index=False, encoding="utf-8-sig")

    # Graphiques : un panneau par individu, trois courbes L*, a*, b*.
    individus = sorted(courbes["id_individu"].astype(str).unique())
    fig, axes = plt.subplots(
        len(individus), 1,
        figsize=(10, max(4, 3.2 * len(individus))),
        squeeze=False
    )

    for ax, individu in zip(axes[:, 0], individus):
        g = courbes[courbes["id_individu"].astype(str) == individu].sort_values("angle")
        ax.plot(g["angle"], g["L_moyen"], marker="o", label="L*")
        ax.plot(g["angle"], g["a_moyen"], marker="o", label="a*")
        ax.plot(g["angle"], g["b_moyen"], marker="o", label="b*")
        ax.set_title(f"Individu {individu}")
        ax.set_xlabel("Angle d'illumination (degrés)")
        ax.set_ylabel("Valeur CIELAB approximative")
        ax.grid(True, alpha=0.25)
        ax.legend()

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "courbes_cielab_macro.png", dpi=PLOT_DPI)
    plt.close(fig)

    # Résumé textuel.
    total = len(df)
    nb_ok = len(stats)
    nb_erreurs = len(erreurs_df)
    rapport = [
        "RAPPORT - ETAPE 3 : ANALYSE MACRO CIELAB",
        "=" * 55,
        f"Images candidates : {total}",
        f"Images analysées : {nb_ok}",
        f"Images rejetées : {nb_erreurs}",
        f"Taux de rejet : {nb_erreurs / max(total, 1):.1%}",
        f"Individus analysés : {', '.join(individus)}",
        f"Echelle CIELAB commune (Y) : {echelle_commune:.6g}",
        "",
        "Méthode : détection du plus grand objet sur fond sombre par seuillage d'Otsu,",
        "nettoyage morphologique, érosion légère, exclusion des pixels sombres/saturés,",
        "correction d'exposition approximative t/N², puis conversion CIELAB D65 approximative.",
        "",
        "Limites : segmentation à contrôler visuellement ; absence de calibration caméra ;",
        "balance des blancs et géométrie d'observation non corrigées ; résultats descriptifs.",
        "Les courbes ne constituent pas à elles seules une preuve d'iridescence physique.",
    ]

    if nb_erreurs:
        rapport.extend(["", "Erreurs par type :"])
        rapport.extend(
            f"- {k} : {v}"
            for k, v in erreurs_df["erreur"].value_counts().items()
        )

    (OUTPUT_DIR / "rapport_macro.txt").write_text(
        "\n".join(rapport), encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("ANALYSE TERMINEE")
    print(f"Images candidates : {total}")
    print(f"Images analysées : {nb_ok}")
    print(f"Erreurs : {nb_erreurs}")
    print(f"Résultats : {OUTPUT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
