"""
Etape 6 : EXPLICABILITE sur la micro. Ou le modele "regarde"-t-il ?

Compatible avec le modele sauvegarde par le script DINOv2 de l'equipe
(fichier .joblib contenant 'scaler' et 'classifier'), et aussi avec un fichier contenant
une chaine scikit-learn 'pipeline'. Le pretraitement des images est celui du processeur
HuggingFace de DINOv2-small, comme a l'entrainement.

DINOv2-small decoupe l'image en une grille de patchs (16x16 pour une image 224x224).
Pour chaque image on produit deux cartes :

  1. ATTENTION : attention du token CLS (derniere couche, moyenne des tetes).
     Elle montre ou le RESEAU regarde ; ce n'est pas forcement ce qui decide la classe.

  2. CONTRIBUTION : decomposition EXACTE de la partie "moyenne des patchs" de la
     regression logistique. Le vecteur d'entree = [CLS, moyenne des patchs] ; le score
     etant lineaire, chaque patch apporte (w_patchs . token) / nombre de patchs.
     La carte montre l'ecart de chaque patch a la moyenne de l'image :
        rouge = pousse vers la 2e classe (ordre alphabetique, ex. Gasteropode)
        bleu  = pousse vers la 1re classe (ex. Bivalve)
     Le texte donne aussi la part du score venant du CLS (non spatial), des patchs, du biais.

Utilite : verifier que le modele ne s'appuie pas sur un raccourci (bord de l'image, barre
d'echelle, annotation, coin sombre). Ces cartes ne prouvent PAS la pertinence biologique.

Pas pour la macro : le classifieur macro n'est pas valide (5 individus) et la macro est
traitee par des courbes de couleur, pas par un reseau sur les images.

Necessite torch, transformers, matplotlib, joblib, pandas.

    python experiments\\step6_explicabilite_micro.py
    python experiments\\step6_explicabilite_micro.py --individu 10_1 --n 4
    python experiments\\step6_explicabilite_micro.py --modele artifacts\\step2_micro_combine\\modele_micro_200x200.joblib

N'utilise JAMAIS dataset_jury. Sorties dans artifacts/step6/ (non versionne).
"""
import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_NAME = "facebook/dinov2-small"
D = 384                      # dimension des tokens de DINOv2-small
BORD = 2                     # largeur (en patchs) de la bande de bord
OUT = Path("artifacts") / "step6"


# ----------------------------------------------------------------------
# Calcul pur numpy (testable sans torch)
# ----------------------------------------------------------------------
def extraire_scaler_classifieur(obj):
    """Accepte {'scaler', 'classifier'} (equipe) ou {'pipeline'} (chaine scikit-learn)."""
    if "pipeline" in obj:
        p = obj["pipeline"]
        return p.named_steps["standardisation"], p.named_steps["regression_logistique"]
    return obj["scaler"], obj["classifier"]


def decomposer(scaler, clf, cls_vec, tokens):
    """cls_vec : (D,) ; tokens : (N, D). Decompose le score de la regression logistique."""
    w = clf.coef_[0] / scaler.scale_                  # poids ramenes a l'echelle brute
    w_cls, w_pat = w[:D], w[D:]
    part_cls = float(w_cls @ cls_vec)
    votes = tokens @ w_pat                            # vote de chaque patch (N,)
    part_pat = float(votes.mean())
    biais = float(clf.intercept_[0] - w @ scaler.mean_)
    score = part_cls + part_pat + biais
    return {
        "score": score, "part_cls": part_cls, "part_patchs": part_pat, "biais": biais,
        "proba_classe2": float(1 / (1 + np.exp(-score))),
        "carte_contribution": votes - votes.mean(),
        "classes": [str(c) for c in clf.classes_],
    }


def part_attention_bord(carte, grille):
    a = np.asarray(carte).reshape(grille, grille)
    centre = a[BORD:grille - BORD, BORD:grille - BORD].sum()
    return float(1 - centre / a.sum())


def aire_bord(grille):
    return 1 - ((grille - 2 * BORD) / grille) ** 2


# ----------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------
def tracer(img, attention, contribution, grille, titre, sous_titre, chemin_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = img.shape[:2]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    axes[0].imshow(img)
    axes[0].set_title("image vue par le reseau")
    axes[1].imshow(img)
    axes[1].imshow(np.asarray(attention).reshape(grille, grille), cmap="inferno", alpha=0.6,
                   extent=(0, w, h, 0), interpolation="bilinear")
    axes[1].set_title("attention du CLS (reseau)")
    c = np.asarray(contribution).reshape(grille, grille)
    vmax = max(np.abs(c).max(), 1e-9)
    axes[2].imshow(img)
    axes[2].imshow(c, cmap="coolwarm", vmin=-vmax, vmax=vmax, alpha=0.6,
                   extent=(0, w, h, 0), interpolation="bilinear")
    axes[2].set_title("contribution au classifieur")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(titre, fontsize=10)
    fig.text(0.5, 0.01, sous_titre, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(chemin_png, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------
# Partie reseau (torch)
# ----------------------------------------------------------------------
def charger_dino():
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel
    except ImportError:
        raise SystemExit("Il manque torch / transformers.")
    torch.set_num_threads(os.cpu_count() or 4)
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    # attention "eager" : necessaire pour recuperer les cartes d'attention
    model = AutoModel.from_pretrained(MODEL_NAME, attn_implementation="eager").eval()
    return torch, processor, model


def passer_image(torch, processor, model, chemin):
    """Renvoie (image affichee, CLS (D,), tokens patchs (N, D), attention CLS (N,), grille)."""
    from PIL import Image
    with Image.open(chemin) as im:
        im = im.convert("RGB")
        entree = processor(images=[im], return_tensors="pt")
    with torch.no_grad():
        out = model(**entree, output_attentions=True)
    h = out.last_hidden_state[0].numpy()               # (1 + N, D)
    att = out.attentions[-1][0].numpy()                # (tetes, 1 + N, 1 + N)
    att_cls = att[:, 0, 1:].mean(axis=0)
    n = h.shape[0] - 1
    grille = int(round(np.sqrt(n)))
    assert grille * grille == n, f"nombre de patchs inattendu : {n}"
    # image telle que vue par le reseau (apres recadrage), pour l'affichage
    mean = np.array(processor.image_mean, dtype=np.float32)
    std = np.array(processor.image_std, dtype=np.float32)
    px = entree["pixel_values"][0].numpy().transpose(1, 2, 0)
    img = np.clip(px * std + mean, 0, 1)
    return img, h[0], h[1:], att_cls, grille


# ----------------------------------------------------------------------
def charger_table(csv, racine):
    df = pd.read_csv(csv)
    df = df[df["dossier"].astype(str).str.lower() == "micro"].copy()
    df["classe"] = df["classe"].astype(str).str.strip()
    df["id_individu"] = df["lot"].astype(str).str.strip() + "_" + df["individu"].astype(str).str.strip()
    df["chemin"] = [str(Path(racine) / str(r["dossier"]) / str(r["sous_dossier"]) / str(r["nom_image"]))
                    for _, r in df.iterrows()]
    return df.reset_index(drop=True)


def choisir_images(df, args):
    d = df[df["grossissement"].astype(str).str.lower() == args.mag.lower()]
    if args.individu:
        d = d[d["id_individu"] == args.individu]
        if d.empty:
            raise SystemExit(f"Individu {args.individu} absent en {args.mag}.")
        return d.sample(min(args.n, len(d)), random_state=args.graine)
    parts = []
    for _, g in d.groupby("classe"):
        individus = g["id_individu"].drop_duplicates().sample(
            min(args.n, g["id_individu"].nunique()), random_state=args.graine)
        for ind in individus:
            parts.append(g[g["id_individu"] == ind].sample(1, random_state=args.graine))
    return pd.concat(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path("dataset_etudiants/dataset_nacre_train.csv"))
    ap.add_argument("--images", type=Path, default=Path("dataset_etudiants"))
    ap.add_argument("--mag", default="200x200", help="grossissement des images analysees")
    ap.add_argument("--modele", type=Path, default=None,
                    help="fichier .joblib (defaut : artifacts/step2_micro_combine/modele_micro_<mag>.joblib)")
    ap.add_argument("--n", type=int, default=3, help="individus par classe (ou images si --individu)")
    ap.add_argument("--individu", default=None, help="n'analyser que cet individu, ex. 10_1")
    ap.add_argument("--graine", type=int, default=0)
    args = ap.parse_args()

    chemin_modele = args.modele or Path("artifacts/step2_micro_combine") / f"modele_micro_{args.mag}.joblib"
    if not chemin_modele.exists():
        raise SystemExit(f"Modele introuvable : {chemin_modele}\n"
                         "Sauvegarde-le d'abord avec l'option --sauver du script d'entrainement.")
    obj = joblib.load(chemin_modele)
    scaler, clf = extraire_scaler_classifieur(obj)
    print("Modele :", chemin_modele.name, "| classes :", list(clf.classes_))
    if obj.get("model_name", MODEL_NAME) != MODEL_NAME:
        print("[!] le modele a ete entraine avec", obj.get("model_name"), "!=", MODEL_NAME)

    df = charger_table(args.csv, args.images)
    sel = choisir_images(df, args)
    OUT.mkdir(parents=True, exist_ok=True)
    torch, processor, model = charger_dino()

    lignes = []
    for _, r in sel.iterrows():
        img, cls_vec, tokens, att, grille = passer_image(torch, processor, model, r["chemin"])
        dec = decomposer(scaler, clf, cls_vec, tokens)
        f = np.concatenate([cls_vec, tokens.mean(axis=0)])[None]
        ecart = abs(float(clf.decision_function(scaler.transform(f))[0]) - dec["score"])
        assert ecart < 1e-3, f"decomposition incoherente ({ecart})"
        c1, c2 = dec["classes"]
        pred = c2 if dec["score"] > 0 else c1
        p_pred = dec["proba_classe2"] if pred == c2 else 1 - dec["proba_classe2"]
        bord = part_attention_bord(att, grille)
        titre = f"individu {r['id_individu']} | vrai : {r['classe']} | predit : {pred} ({p_pred:.2f})"
        sous = (f"score pour {c2} = {dec['score']:+.2f}  (CLS {dec['part_cls']:+.2f} | "
                f"patchs {dec['part_patchs']:+.2f} | biais {dec['biais']:+.2f})   "
                f"attention au bord : {bord:.0%} (aire du bord : {aire_bord(grille):.0%})")
        nom = f"{r['id_individu']}_{Path(r['nom_image']).stem}_{args.mag}.png"
        tracer(img, att, dec["carte_contribution"], grille, titre, sous, OUT / nom)
        lignes.append({"individu": r["id_individu"], "vrai": r["classe"], "predit": pred,
                       "proba_predite": round(p_pred, 3), "part_cls": round(dec["part_cls"], 2),
                       "part_patchs": round(dec["part_patchs"], 2),
                       "attention_bord": round(bord, 3), "figure": nom})
        print(" ", nom)

    t = pd.DataFrame(lignes)
    print("\nResume :")
    print(t.drop(columns="figure").to_string(index=False))
    print(f"\nAttention moyenne au bord : {t['attention_bord'].mean():.0%} "
          f"(attention uniforme : {aire_bord(grille):.0%})")
    print("Lecture : une attention tres concentree sur les bords, un coin, une barre d'echelle ou une "
          "annotation signale un possible raccourci. Ces cartes ne prouvent pas la pertinence biologique.")
    print("Figures dans", OUT.resolve())


if __name__ == "__main__":
    main()