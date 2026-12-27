"""Step 5 of 5. The six figures of the paper, from the saved test predictions of one MEnKF-ANN fit (seed 1 in the paper).

    python figures.py [results folder] [output folder] [seed]        # defaults: results, rerun/figures, 1

The saved figures of the paper are in figures/; a new drawing goes to rerun/figures unless another folder is given.
reproduce.py and new_run.py call make() below, so the figures seldom need to be drawn by hand.

Scatter plots and residual histograms are 600 dpi at their printed width of 11 cm, the interval plots 600 dpi at the
full page width. Files are plain RGB PNGs named as in the manuscript source.
"""
import io, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.optimize import curve_fit

DPI = 600
W_SMALL, W_FULL = 11.0, 18.5     # printed widths in cm
LAB, TICK = 16, 14               # axis-label and tick-label sizes (points) of the scatter plot and the histogram
# file names as in the manuscript source (the spelling "resisds" is the one used there)
NAMES = {"all": ("scatter_all_feats.PNG", "resisds_all_with_axes_new.PNG", "CIs_all_feats.PNG"),      # Figures 1, 3, 2
         "abl": ("scatter_ablations.PNG", "resids_ablations_with_axes_new.PNG", "CIs_ablations.PNG")}  # Figures 4, 6, 5


def save(fig, path, width_cm):
    """Write fig as an RGB PNG with DPI pixels per inch at a printed width of width_cm."""
    buf = io.BytesIO()
    fig.savefig(buf, bbox_inches="tight", dpi=100, format="png")
    natural_in = Image.open(buf).width / 100
    buf = io.BytesIO()
    fig.savefig(buf, bbox_inches="tight", dpi=DPI * (width_cm / 2.54) / natural_in, format="png")
    im = Image.open(buf).convert("RGBA")
    Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB").save(
        path, format="PNG", dpi=(DPI, DPI), optimize=True)
    plt.close(fig)


def thicken(ax, w=1.5, length=6):
    for sp in ax.spines.values():
        sp.set_linewidth(w)
    ax.tick_params(width=w, length=length)


def gaussian(x, mean, amplitude, sd):
    return amplitude * np.exp(-(x - mean) ** 2 / (2 * sd ** 2))


def scenario_figures(scenario, y, pred, lower, upper, outdir):
    names = NAMES.get(scenario) or (f"scatter_{scenario}.PNG", f"resids_{scenario}.PNG", f"CIs_{scenario}.PNG")
    scat, hist, cis = (f"{outdir}/{n}" for n in names)

    fig = plt.figure()                                   # observed against predicted
    plt.scatter(y, pred, alpha=0.1)
    plt.axline((0, 0), slope=1, c="black", linewidth=2)
    plt.xlabel("Ground Truth Values", fontweight="bold", fontsize=LAB)
    plt.ylabel("MEnKF-ANN Predicted Values", fontweight="bold", fontsize=LAB)
    plt.xticks(fontsize=TICK, fontweight="bold"); plt.yticks(fontsize=TICK, fontweight="bold")
    thicken(plt.gca())
    save(fig, scat, W_SMALL)

    fig = plt.figure()                                   # residuals: counts per bin, and a bell curve fitted to the counts
    heights, borders, _ = plt.hist(y - pred, bins="auto", label="histogram")
    centers = borders[:-1] + np.diff(borders) / 2
    popt, _ = curve_fit(gaussian, centers, heights, p0=[1., 0., 1.])   # start values of the three parameters of gaussian
    xs = np.linspace(borders[0], borders[-1], 10000)
    plt.plot(xs, gaussian(xs, *popt), label="fit", linewidth=2.5)
    plt.xlabel("Residuals", fontweight="bold", fontsize=LAB)
    plt.ylabel("Frequency", fontweight="bold", fontsize=LAB)
    plt.xticks(fontsize=TICK, fontweight="bold"); plt.yticks(fontsize=TICK, fontweight="bold")
    plt.legend(prop={"weight": "bold", "size": TICK})
    thicken(plt.gca())
    save(fig, hist, W_SMALL)

    o = np.argsort(y)                                    # 95 % intervals, test rows sorted by the observed response
    n = len(y)
    fig = plt.figure(figsize=(20, 10))
    plt.plot(range(n), lower[o], c="green", label="Lower and upper limits of the 95% prediction interval")
    plt.plot(range(n), upper[o], c="green")
    plt.scatter(range(n), y[o], c="blue", label="Observed Log(IC50)", zorder=3)
    plt.xlabel("Sample Index", fontsize=32, fontweight="bold")
    plt.ylabel("Log(IC50)", fontsize=32, fontweight="bold")
    plt.xticks(fontsize=26, fontweight="bold"); plt.yticks(fontsize=26, fontweight="bold")
    plt.legend(loc="upper left", prop={"weight": "bold", "size": 24}, markerscale=2.5)
    thicken(plt.gca(), 2.0, 10)
    save(fig, cis, W_FULL)
    return [scat, cis, hist]


def paths(outdir="figures"):
    """The six files in the order of Figures 1 to 6."""
    return [f"{outdir}/{NAMES[sc][k]}" for sc in NAMES for k in (0, 2, 1)]


def make(results="results", outdir="rerun/figures", seed=1, scenarios=None):
    """Draw the six figures from the fits of the given seed; returns the files in the order of Figures 1 to 6.
    scenarios: draw only these (three figures each); default: both scenarios of the paper."""
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for sc in scenarios or NAMES:
        z = np.load(f"{results}/{sc}_seed{seed}.npz")
        paths += scenario_figures(sc, z["y"].astype("float64"), z["pred"], z["lower"], z["upper"], outdir)
    return paths


if __name__ == "__main__":
    a = sys.argv[1:]
    for p in make(a[0] if len(a) > 0 else "results", a[1] if len(a) > 1 else "rerun/figures", int(a[2]) if len(a) > 2 else 1):
        print(p)
