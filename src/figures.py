"""Figures de la présentation des résultats, sans modification des réglages."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from .analyse import intervalles
from .donnees import charger
from .filtres import bruiter
from .protocole import graine, restaurer, NIVEAUX

ENCRE = "#172d46"
TURQUOISE = "#007568"
ORANGE = "#b64523"
GRIS = "#52677b"
POIDS = LinearSegmentedColormap.from_list("lissage", ["#1b2241", "#087f85", "#fadc7a"])


def francais(x, signe=False):
    return (f"{x:+.2f}" if signe else f"{x:.2f}").replace(".", ",").replace("-", "−")


def gains(ecarts):
    """Écarts image par image et intervalles de la moyenne sur la même échelle."""
    bornes = intervalles(ecarts)
    fig = plt.figure(figsize=(11, 4.5), facecolor="white")
    fig.text(.03, .924, "L’apport du lissage adaptatif selon le bruit", color=ENCRE,
             fontsize=17, weight="bold")
    fig.text(.03, .852, "Chaque point représente une photographie. Le losange marque la moyenne et le trait son intervalle à 95 %.",
             color=GRIS, fontsize=10)
    ax = fig.add_axes([.16, .2, .54, .53])
    ax.set_ylim(-.52, 2.52)
    ax.set_xlim(-1, 9.5)
    ax.set_xticks([-1, 0, 1, 3, 5, 7, 9])
    ax.tick_params(labelsize=10, length=0, colors=GRIS)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#dde6eb", lw=.7, zorder=0)
    ax.axvline(0, color=GRIS, lw=1, ls="--")
    ax.set_xlabel("Écart de PSNR en dB   (adaptatif − global)", color=GRIS, labelpad=10)
    for x, etiquette in [(.03, "Bruit σ"), (.75, "Écart moyen"), (.899, "Gains")]:
        fig.text(x, .765, etiquette, color=GRIS, fontsize=10, weight="bold")
    for j, n in enumerate(NIVEAUX):
        y = 2 - j
        e = ecarts[ecarts.niveau == n].delta_psnr.to_numpy()
        bilan = bornes.iloc[j]
        couleur = TURQUOISE if bilan.gain_db >= 0 else ORANGE
        lignes = np.random.default_rng(42 + n).uniform(.01, .31, len(e))
        ax.scatter(e, y + lignes, s=17, alpha=.57,
                   c=np.where(e >= 0, TURQUOISE, ORANGE), linewidth=0, zorder=3)
        ax.plot([bilan.borne_basse, bilan.borne_haute], [y-.2]*2, c=ENCRE, lw=2.2)
        ax.scatter(bilan.gain_db, y-.2, marker="D", s=40, c=ENCRE, zorder=5)
        fy = .2 + .53 * (y + .52) / 3.04
        fig.text(.03, fy, f"{n} / 255", color=ENCRE, va="center", weight="bold", fontsize=12)
        fig.text(.75, fy, francais(bilan.gain_db, True) + " dB", va="center",
                 color=couleur, weight="bold", fontsize=13)
        fig.text(.90, fy, f"{int(bilan.gains_par_image)} / {len(e)}", va="center",
                 color=ENCRE, fontsize=12)
    return fig


def courbes_validation(val):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    g = val[val.methode == "global"].groupby("sigma").psnr.mean()
    axes[0].plot(g.index, g, color=ENCRE, marker="o")
    axes[0].set(xlabel="Écart type du filtre (pixels)", ylabel="PSNR moyen (dB)")
    axes[0].set_title("Filtre global", loc="left", weight="bold", color=ENCRE)
    ax = axes[1]
    table = val[val.methode != "global"].groupby(["methode", "k"]).psnr.mean()
    for nom, serie in table.groupby(level=0):
        serie = serie.droplevel(0)
        label = nom.replace("_", " ").capitalize()
        ax.plot(serie.index, serie, label=label, marker="o", markersize=4,
                color=TURQUOISE if nom.startswith("variance") else ORANGE,
                ls="-" if nom.endswith("5") else "--")
    ax.set_xscale("log", base=2)
    ax.set_xticks(serie.index, [f"{k:g}".replace(".", ",") for k in serie.index])
    ax.set(xlabel="Paramètre k", ylabel="PSNR moyen (dB)")
    ax.set_title("Poids adaptatif", loc="left", weight="bold", color=ENCRE)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower right")
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#dde6eb")
    return fig


def exemple(ident, niveau, reglages, centre=None, cote=152):
    """Recadrer uniquement pour la figure, après filtrage à pleine résolution."""
    image, _ = charger("test", ident)
    entree = bruiter(image, niveau, graine(ident, niveau))
    fixe, _ = restaurer(entree, "global", reglages)
    local, poids = restaurer(entree, reglages["principale"], reglages)
    r, c = centre if centre else (image.shape[0]//2, image.shape[1]//2)
    extrait = np.s_[r-cote//2:r+cote//2, c-cote//2:c+cote//2]
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.8), layout="constrained")
    for ax, vue, titre in zip(axes, [image, entree, fixe, local, poids],
                              ["Référence", "Observation", "Global", "Adaptatif", "Poids local"]):
        m = ax.imshow(vue[extrait], vmin=0, vmax=1, cmap=POIDS if vue is poids else "gray",
                      interpolation="nearest")
        ax.set_title(titre, color=ENCRE, fontsize=11)
        ax.axis("off")
    fig.colorbar(m, ax=axes[-1], shrink=.72, ticks=[0, .5, 1])
    fig.suptitle(f"Image {ident}   /   σ = {niveau} sur 255   /   extrait de {cote} × {cote} pixels",
                 fontsize=12, color=ENCRE, weight="bold")
    return fig


def galerie(cas):
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.5), layout="constrained")
    for ax, row in zip(axes.flat, cas.itertuples()):
        image, _ = charger("test", row.id)
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{row.id}   {francais(row.delta_psnr, True)} dB", fontsize=10, color=ENCRE)
        ax.axis("off")
    return fig
