"""
Main-text figures of the paper (Figures 1-6), drawn at their printed size: 6.7 in (170 mm) wide, text 7-8.5 pt.
Vector PDF + 600-dpi PNG in figures/. Every number is read from results/ (or data/); nothing is refitted.

  Figure_1_approach         workflow of the study
  Figure_2_data             (a) the filtered dataset; (b) the clearest evidence of the Mo/Nb interchange
  Figure_3_random_split     (a) test RMSE on random 70/30 splits with the noise floors; (b) parity plot
  Figure_4_noise_floor      (a) achieved error against the floor by data type; (b, c) learning curves
  Figure_5_unseen_alloys    (a) leave-alloy-out error by alloy system; (b-d) k(T) of withheld alloys
  Figure_6_interpretation   (a) Shapley importance; (b) loss of k per at.% solute; (c) resistivity budget
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D
from predstore import p1_predictions, p2_predictions
from evalcore import alloy_system, SYSTEM_ORDER
from literature_benchmarks import kim2014_uzr

SURF, INK, INK2, MUTED, GRID, AXIS = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e6e5df", "#c3c2b7"
C1, C2, C3, C4, C5, C6, C7, C8 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
OTHER = "#a9a79f"
SYS_COLOR = {"U–Zr": C1, "U–Mo": C2, "U–Nb": C3, "U–Pu": C7, "U": INK, "U-free": OTHER}
MODEL_COLOR = {"RFR": OTHER, "XGB": "#77756f", "GP, no prior": "#c9bff0", "PB-np": C4, "GP-FH": C1, "ENS-F": "#14457f"}
W = 6.7                                    # printed width (in) = text width of the manuscript
from plotstyle import use_roboto
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "lines.markersize": 4, "axes.linewidth": 0.7, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.handlelength": 1.6})
use_roboto()
FIG = "figures"
os.makedirs(FIG, exist_ok=True)
KUNIT = "k (W m$^{-1}$ K$^{-1}$)"
RUNIT = "RMSE (W m$^{-1}$ K$^{-1}$)"
N = json.load(open("manuscript/generated/numbers.json"))


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{FIG}/{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def data():
    d = pd.read_csv("data/data_filtered.csv")
    d["system"] = alloy_system(d)
    d["meas"] = d.dtype.values != "Calculation"
    return d


def p1_stats(models):
    P = p1_predictions(); d = data(); y = d.k.values
    out = {}
    for m in models:
        r = [np.sqrt(np.mean((p - y[i]) ** 2)) for _, (i, p) in sorted(P[m].items())]
        out[m] = (np.mean(r), np.std(r, ddof=1))
    return out


# ----------------------------------------------------------------------------------------------- schematic helpers
# Flat, rounded "infographic" elements used by Fig. 1 and the graphical abstract: soft-shadowed cards, colored
# header pills, shaded spheres (radial gradient), donut chart and small line icons. All text is Roboto.
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle, Wedge, PathPatch
from matplotlib.path import Path

BIO = {"blue": "#2f6fd0", "blue_l": "#e8f0fb", "amber": "#e39a12", "amber_l": "#fdf3e1", "green": "#1a9e6e",
       "green_l": "#e6f5ee", "purple": "#6a52d1", "purple_l": "#efecfb", "orange": "#ec7a3b", "slate": "#5c6b82",
       "slate_l": "#eef1f5", "panel": "#f6f8fb", "ink": "#1d2433", "ink2": "#4a5466", "muted": "#7c8597"}


def _shade(c, f):
    """Mix color c with white (f > 0) or black (f < 0)."""
    r = np.array(to_rgb(c))
    return tuple(r + (1 - r) * f) if f >= 0 else tuple(r * (1 + f))


def bio_card(a, x, y, w, h, fc="white", ec=None, r=1.2, shadow=True, lw=0.8, z=1):
    if shadow:
        a.add_patch(FancyBboxPatch((x + 0.35, y - 0.45), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                   fc="#1d2433", ec="none", alpha=0.10, zorder=z))
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc,
                               ec=ec if ec else "none", lw=lw, zorder=z + 0.1))


def bio_pill(a, x, y, text, c, h=3.0, fs=7.4, pad=1.3, z=3):
    """Header pill: saturated rounded label with white bold text; its width is measured from the rendered text."""
    t = a.text(x + pad, y + h / 2, text, ha="left", va="center", fontsize=fs, color="white", fontweight="bold",
               zorder=z + 0.1)
    fig = a.figure
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    x1 = a.transData.inverted().transform((bb.x1, bb.y1))[0]
    w = x1 - x + pad
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}", fc=c, ec="none",
                               zorder=z))
    return w


def bio_lines(a, cx, ytop, lines, dy=1.55, z=5):
    """Stack of centered text lines; each line is (text, size, color, weight) or the string "arrow"."""
    y = ytop
    for ln in lines:
        if ln == "arrow":
            a.annotate("", xy=(cx, y - 0.55), xytext=(cx, y + 0.55),
                       arrowprops=dict(arrowstyle="-|>", color="#9aa3b2", lw=0.7, mutation_scale=5), zorder=z)
            y -= dy * 0.95
            continue
        if ln == "gap":
            y -= dy * 0.45
            continue
        t, fs, c, wgt = ln
        a.text(cx, y, t, ha="center", va="center", fontsize=fs, color=c, fontweight=wgt, zorder=z)
        y -= dy


def bio_sphere(a, x, y, r, c, z=2, n=64):
    """Shaded sphere: radial gradient from a highlight at the upper left to a darker rim."""
    g = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(g, g)
    d = np.sqrt((X + 0.35) ** 2 + (Y - 0.35) ** 2) / 1.35
    base, hi, lo = np.array(to_rgb(c)), np.array(_shade(c, 0.75)), np.array(_shade(c, -0.35))
    t = np.clip(d, 0, 1)[..., None]
    img = np.where(t < 0.5, hi + (base - hi) * (t / 0.5), base + (lo - base) * ((t - 0.5) / 0.5))
    im = a.imshow(img, extent=(x - r, x + r, y - r, y + r), origin="lower", zorder=z, interpolation="bilinear")
    clip = Circle((x, y), r, transform=a.transData)
    im.set_clip_path(clip)
    a.add_patch(Circle((x, y), r, fc="none", ec=_shade(c, -0.25), lw=0.35, zorder=z + 0.05))


def bio_badge(a, x, y, s, c, r=1.05, fs=5.8, z=6):
    a.add_patch(Circle((x, y), r, fc=c, ec="white", lw=0.6, zorder=z))
    a.text(x, y - 0.04, s, ha="center", va="center", fontsize=fs, color="white", fontweight="bold", zorder=z + 0.1)


def bio_chevron(a, x, y, c="#b9c1cf", s=1.3, z=2):
    a.add_patch(Polygon([(x - s * 0.45, y + s), (x + s * 0.55, y), (x - s * 0.45, y - s)], closed=True, fc=c,
                        ec="none", zorder=z))


def icon_database(a, cx, cy, c, s=1.0):
    w, h, e = 5.2 * s, 5.0 * s, 1.5 * s
    a.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc=_shade(c, 0.55), ec="none", zorder=3))
    for k, yy in enumerate([cy - h / 2, cy - h / 6, cy + h / 6]):
        a.add_patch(Ellipse((cx, yy), w, e, fc=_shade(c, 0.55 - 0.08 * k), ec=c, lw=0.7, zorder=3.1 + k * 0.01))
    a.add_patch(Ellipse((cx, cy + h / 2), w, e, fc=_shade(c, 0.85), ec=c, lw=0.7, zorder=3.2))
    a.plot([cx - w / 2, cx - w / 2], [cy - h / 2, cy + h / 2], color=c, lw=0.7, zorder=3.15)
    a.plot([cx + w / 2, cx + w / 2], [cy - h / 2, cy + h / 2], color=c, lw=0.7, zorder=3.15)


def icon_funnel(a, cx, cy, c, s=1.0):
    a.add_patch(Polygon([(cx - 2.2 * s, cy + 2.0 * s), (cx + 2.2 * s, cy + 2.0 * s), (cx + 0.55 * s, cy - 0.2 * s),
                         (cx + 0.55 * s, cy - 2.2 * s), (cx - 0.55 * s, cy - 1.6 * s), (cx - 0.55 * s, cy - 0.2 * s)],
                        closed=True, fc=_shade(c, 0.35), ec=c, lw=0.7, zorder=3))


def icon_curve(a, cx, cy, c, s=1.0):
    """Mini chart: k(T) of a metal leveling off, as the prior describes."""
    a.add_patch(FancyBboxPatch((cx - 3.2 * s, cy - 2.6 * s), 6.4 * s, 5.2 * s, boxstyle="round,pad=0,rounding_size=0.6",
                               fc=_shade(c, 0.85), ec=c, lw=0.7, zorder=3))
    xx = np.linspace(0, 1, 40)
    yy = 0.15 + 0.7 * (1 - np.exp(-3.2 * xx))
    a.plot(cx - 2.5 * s + 5.0 * s * xx, cy - 2.0 * s + 3.8 * s * yy, color=c, lw=1.2, zorder=3.2, solid_capstyle="round")
    a.plot([cx - 2.5 * s, cx - 2.5 * s, cx + 2.6 * s], [cy + 1.9 * s, cy - 2.0 * s, cy - 2.0 * s], color=_shade(c, -0.3),
           lw=0.6, zorder=3.1)


def icon_gp(a, cx, cy, c, s=1.0):
    """Mini Gaussian-process plot: mean, uncertainty band and data points."""
    a.add_patch(FancyBboxPatch((cx - 3.2 * s, cy - 2.6 * s), 6.4 * s, 5.2 * s, boxstyle="round,pad=0,rounding_size=0.6",
                               fc=_shade(c, 0.85), ec=c, lw=0.7, zorder=3))
    xx = np.linspace(-1, 1, 60)
    m = 0.45 * np.sin(2.2 * xx) + 0.15 * xx
    sd = 0.12 + 0.35 * xx ** 2
    X, Y = cx + 2.6 * s * xx, cy + 1.6 * s * m
    a.fill_between(X, Y - 1.6 * s * sd, Y + 1.6 * s * sd, color=_shade(c, 0.55), lw=0, zorder=3.1)
    a.plot(X, Y, color=c, lw=1.1, zorder=3.2)
    for xi in (-0.55, -0.1, 0.3, 0.6):
        a.add_patch(Circle((cx + 2.6 * s * xi, cy + 1.6 * s * (0.45 * np.sin(2.2 * xi) + 0.15 * xi)), 0.32 * s,
                           fc=BIO["ink"], ec="white", lw=0.3, zorder=3.3))


def icon_bars(a, cx, cy, c, s=1.0):
    """Mini bar chart with a dashed noise floor."""
    a.add_patch(FancyBboxPatch((cx - 3.2 * s, cy - 2.6 * s), 6.4 * s, 5.2 * s, boxstyle="round,pad=0,rounding_size=0.6",
                               fc=_shade(c, 0.85), ec=c, lw=0.7, zorder=3))
    for i, hgt in enumerate([3.6, 2.2, 1.0]):
        a.add_patch(Rectangle((cx - 2.3 * s + i * 1.65 * s, cy - 2.0 * s), 1.1 * s, hgt * s,
                              fc=c if i == 2 else _shade(c, 0.45), ec="none", zorder=3.1))
    a.plot([cx - 2.7 * s, cx + 2.7 * s], [cy - 1.25 * s, cy - 1.25 * s], color=BIO["ink2"], lw=0.7, ls=(0, (2, 1.4)),
           zorder=3.2)


def icon_bulb(a, cx, cy, c, s=1.0):
    a.add_patch(Circle((cx, cy + 0.6 * s), 1.9 * s, fc=_shade(c, 0.55), ec=c, lw=0.8, zorder=3))
    a.add_patch(Rectangle((cx - 0.9 * s, cy - 2.2 * s), 1.8 * s, 1.3 * s, fc=_shade(c, 0.2), ec=c, lw=0.7, zorder=3.1))
    a.plot([cx - 0.5 * s, cx, cx + 0.5 * s], [cy + 0.1 * s, cy + 0.9 * s, cy + 0.1 * s], color=c, lw=0.8, zorder=3.2)
    for ang in (90, 30, 150, -10, 190):
        t = np.deg2rad(ang)
        a.plot([cx + 2.4 * s * np.cos(t), cx + 3.0 * s * np.cos(t)],
               [cy + 0.6 * s + 2.4 * s * np.sin(t), cy + 0.6 * s + 3.0 * s * np.sin(t)], color=c, lw=0.8, zorder=3)


def bio_donut(a, cx, cy, r, frac, c, rest="#d6dbe4", w=1.7, z=3):
    a.add_patch(Wedge((cx, cy), r, 90 - 360 * frac, 90, width=w, fc=c, ec="white", lw=0.6, zorder=z))
    a.add_patch(Wedge((cx, cy), r, 90, 90 + 360 * (1 - frac), width=w, fc=rest, ec="white", lw=0.6, zorder=z))


def _smooth(px, py, n=200):
    """Catmull-Rom spline through the points (a smooth electron trajectory)."""
    P = np.c_[px, py]
    P = np.vstack([P[0] - (P[1] - P[0]), P, P[-1] + (P[-1] - P[-2])])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n // (len(P) - 3), endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return np.array(out)


# ----------------------------------------------------------------------------------------------------------- 1
def fig_approach():
    """(a) Why the prior is built on electron transport: electrons carry most of the heat and are scattered by lattice
    vibrations and solute atoms, which sets the resistivity and, through the Wiedemann-Franz law, k.
    (b) Workflow: consistency filtering -> physics prior -> learner of its residual -> tests against a model-free
    noise floor -> interpretation in physical units."""
    ef = json.load(open("results/electron_fraction.json"))["U_rich"]
    Wf, Hf = W, 4.35
    fig = plt.figure(figsize=(Wf, Hf))
    a = fig.add_axes([0, 0, 1, 1]); a.axis("off")
    a.set_xlim(0, 100); a.set_ylim(0, 100 * Hf / Wf); a.set_aspect("equal")
    ink, ink2, muted = BIO["ink"], BIO["ink2"], BIO["muted"]

    def txt(x, y, t, ha="center", fs=6.0, color=ink2, ls=1.22, z=5, **kw):
        a.text(x, y, t, ha=ha, va="center", fontsize=fs, color=color, linespacing=ls, zorder=z, **kw)

    # ------------------------------------------------------------------ (a) electron transport
    bio_card(a, 0.4, 33.6, 99.2, 30.9, fc=BIO["panel"], shadow=False, r=1.6, z=0.5)
    bio_pill(a, 1.4, 60.4, "a   Why electrons: heat transport and the physics prior", BIO["blue"], fs=7.2)
    xs = [5.4 + 4.9 * i for i in range(7)]
    ys = [41.7 + 4.35 * j for j in range(4)]
    solutes, vib, sca = {(1, 0), (4, 1), (5, 3)}, (2, 2), (4, 1)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if (i, j) == vib:
                for sgn in (-1, 1):
                    th = np.linspace(-0.55, 0.55, 20)
                    for rr in (1.95, 2.45):
                        a.plot(x + sgn * rr * np.cos(th), y + rr * np.sin(th), color=BIO["slate"], lw=0.6,
                               alpha=0.8 if rr < 2 else 0.45, zorder=2.5, solid_capstyle="round")
            col = BIO["orange"] if (i, j) in solutes else ("#5f6f88" if (i, j) == vib else "#a7b3c6")
            bio_sphere(a, x, y, 1.42, col, z=2)
    vx, vy, sx, sy = xs[vib[0]], ys[vib[1]], xs[sca[0]], ys[sca[1]]
    a.text(vx, vy, "1", ha="center", va="center", fontsize=5.8, color="white", fontweight="bold", zorder=4)
    a.text(sx, sy, "2", ha="center", va="center", fontsize=5.8, color="white", fontweight="bold", zorder=4)
    tr = _smooth([1.6, 8.0, vx - 0.6, (vx + sx) / 2, sx - 1.5, 30.0, 39.2],
                 [52.1, 52.7, vy + 2.05, 50.1, sy + 1.95, 52.6, 52.4])
    a.plot(tr[:, 0], tr[:, 1], color=BIO["blue"], lw=4.2, alpha=0.18, zorder=2.8, solid_capstyle="round")
    a.plot(tr[:-6, 0], tr[:-6, 1], color=BIO["blue"], lw=1.25, zorder=2.9, solid_capstyle="round")
    a.annotate("", xy=tr[-1], xytext=tr[-8], arrowprops=dict(arrowstyle="-|>", color=BIO["blue"], lw=1.25,
                                                             mutation_scale=8), zorder=2.9)
    bio_sphere(a, 1.9, 52.1, 0.95, BIO["blue"], z=3.5)
    a.text(1.9, 54.5, "e$^{-}$", ha="center", va="center", fontsize=6.6, color=BIO["blue"], fontweight="bold")
    for (bx, by), n in [((vx - 0.6, vy + 2.05), 1), ((sx - 1.5, sy + 1.95), 2)]:
        a.plot(bx, by, marker=(8, 1, 0), ms=6.5, color="#ffc53d", mec="#e39a12", mew=0.4, zorder=3.6)
    bio_badge(a, 2.6, 37.6, "1", "#5f6f88"); txt(4.3, 37.6, "lattice vibration: phonon scattering, $\\rho$ rises with $T$",
                                                   ha="left", fs=5.9)
    bio_badge(a, 2.6, 35.4, "2", BIO["orange"]); txt(4.3, 35.4, "solute atom: disorder scattering (Nordheim rule)",
                                                       ha="left", fs=5.9)
    # donut: electronic share of the heat current
    dcx, dcy = 46.2, 50.4
    bio_donut(a, dcx, dcy, 4.6, ef["mean"], BIO["blue"])
    txt(dcx, dcy + 0.35, f"{100 * ef['mean']:.0f}%", fs=8.0, color=ink, fontweight="bold")
    txt(dcx, dcy - 1.6, "electrons", fs=5.3, color=muted)
    txt(dcx, 42.3, "of the heat is carried\nby electrons in U-rich\nalloys (>"
        f"{100 * ef['T_ge_600_min']:.0f}% above 600 K)", fs=5.5, color=ink2, ls=1.15)
    txt(dcx, 37.2, "so $k$ follows from\nthe resistivity $\\rho$", fs=5.7, color=ink, ls=1.15, fontweight="medium")
    # equations of the prior
    ex, ey, ew, eh = 53.6, 35.3, 45.2, 23.6
    bio_card(a, ex, ey, ew, eh, z=1)
    a.add_patch(FancyBboxPatch((ex, ey + eh - 3.6), ew, 3.6, boxstyle="round,pad=0,rounding_size=1.2",
                               fc=BIO["amber"], ec="none", zorder=1.3))
    a.add_patch(Rectangle((ex, ey + eh - 3.6), ew, 1.4, fc=BIO["amber"], ec="none", zorder=1.31))
    txt(ex + ew / 2, ey + eh - 1.8, "Closed-form physics prior (49 parameters)", fs=6.6, color="white",
        fontweight="bold")
    rows = [(52.9, BIO["blue"], r"$k_\mathrm{PB} = L_0 T/\rho + k_\mathrm{ph}$", "Wiedemann–Franz:\nelectrons + lattice"),
            (49.0, "#5f6f88", r"$\rho_\mathrm{id} = \Sigma_i\, x_i\, \rho_i(T)$", "electron–phonon,\nintrinsic"),
            (45.1, BIO["orange"], r"$\quad + \Sigma_{i<j}\, x_i x_j\, W_{ij}\,[1 + s_{ij}(x_i - x_j)]$",
             "solute disorder\n(Nordheim)"),
            (41.2, BIO["purple"], r"$\quad + \Sigma_p\, \varphi_p\, P_p$", "phases"),
            (37.3, BIO["green"], r"$\rho^{-1} = \rho_\mathrm{id}^{-1} + \rho_\mathrm{sat}^{-1}$",
             "saturation: mean free\npath ~ atomic spacing")]
    for y, c, eq, lab in rows:
        a.add_patch(Circle((ex + 1.7, y), 0.62, fc=c, ec="none", zorder=4))
        txt(ex + 3.0, y, eq, ha="left", fs=6.4, color=ink)
        txt(ex + ew - 1.0, y, lab, ha="right", fs=5.4, color=muted, ls=1.05)
    # ------------------------------------------------------------------ (b) workflow
    bio_card(a, 0.4, 0.4, 99.2, 31.4, fc=BIO["panel"], shadow=False, r=1.6, z=0.5)
    bio_pill(a, 1.4, 27.7, "b   Workflow of this study", BIO["green"], fs=7.2)
    cw, gap, cy0, ch = 17.4, 2.3, 1.7, 24.6
    cards = [("1  Data", BIO["slate"]), ("2  Physics prior", BIO["amber"]), ("3  Residual ML", BIO["blue"]),
             ("4  Evaluation", BIO["green"]), ("5  Interpretation", BIO["purple"])]
    xs0 = [1.6 + i * (cw + gap) for i in range(5)]
    for x0, (t, c) in zip(xs0, cards):
        bio_card(a, x0, cy0, cw, ch, z=1)
        a.add_patch(FancyBboxPatch((x0, cy0 + ch - 3.4), cw, 3.4, boxstyle="round,pad=0,rounding_size=1.2", fc=c,
                                   ec="none", zorder=1.3))
        a.add_patch(Rectangle((x0, cy0 + ch - 3.4), cw, 1.3, fc=c, ec="none", zorder=1.31))
        txt(x0 + cw / 2, cy0 + ch - 1.7, t, fs=6.5, color="white", fontweight="bold")
    for x0 in xs0[:-1]:
        bio_chevron(a, x0 + cw + gap / 2, 14.0)
    cx = [x0 + cw / 2 for x0 in xs0]
    iy = 18.0
    icon_database(a, cx[0] - 2.4, iy, BIO["slate"], s=0.85); icon_funnel(a, cx[0] + 3.6, iy, BIO["orange"], s=0.95)
    icon_curve(a, cx[1], iy, BIO["amber"], s=0.95)
    icon_gp(a, cx[2], iy, BIO["blue"], s=0.95)
    icon_bars(a, cx[3], iy, BIO["green"], s=0.95)
    icon_bulb(a, cx[4], iy - 0.3, BIO["purple"], s=0.95)
    ty = 13.0
    R, B, M = "normal", "bold", "medium"
    bio_lines(a, cx[0], ty, [(f"{N['NRaw']:.0f} compiled records", 5.7, ink2, R), "arrow",
                             ("consistency filtering", 5.7, BIO["orange"], B), "arrow",
                             (f"{N['NFiltered']:.0f} filtered records", 5.7, ink, B),
                             (f"{N['NExp']:.0f} measured, {N['NCalc']:.0f} calculated", 5.5, muted, R)])
    bio_lines(a, cx[1], ty, [("Wiedemann–Franz law", 5.7, ink, M), ("+ Nordheim disorder", 5.7, ink, M),
                             ("+ resistivity saturation", 5.7, ink, M), "gap",
                             ("49 physical parameters,", 5.5, muted, R), ("refitted in every", 5.5, muted, R),
                             ("training fold", 5.5, muted, R)])
    bio_lines(a, cx[2], ty, [(r"$\ln k = \ln k_\mathrm{PB} + g(\mathbf{z}, f)$", 5.9, ink, R), "gap",
                             ("g: Gaussian process,", 5.5, ink2, R), ("boosted trees or PINN", 5.5, ink2, R), "gap",
                             ("f: measured or", 5.5, ink2, R), ("calculated record", 5.5, ink2, R)])
    bio_lines(a, cx[3], ty, [("Known alloys", 5.7, ink, B), ("held-out test records", 5.4, ink2, R), "gap",
                             ("Unseen alloys", 5.7, ink, B), ("whole alloys withheld", 5.4, ink2, R), "gap",
                             ("Benchmark", 5.7, ink, B), ("model-free noise floor", 5.4, ink2, R)])
    bio_lines(a, cx[4], ty, [("Shapley values", 5.6, ink2, R), "gap", ("scattering parameters", 5.6, ink2, R), "gap",
                             ("loss of k per atomic %", 5.6, ink2, R), ("of each solute", 5.6, ink2, R)])
    save(fig, "Figure_1_approach")


# ---------------------------------------------------------------------------------------------------------- 2
def fig_data():
    d = data()
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw=dict(width_ratios=[1.12, 1]))
    a = ax[0]
    for s in SYSTEM_ORDER:
        for meas in (True, False):
            g = d[(d.system == s) & (d.meas == meas)]
            if len(g):
                a.scatter(g["T"], g.k, s=9, lw=0.7, color=SYS_COLOR[s], facecolors=SYS_COLOR[s] if meas else "none",
                          alpha=0.85 if meas else 0.9, zorder=3 if meas else 2)
    a.set_yscale("log"); a.set_yticks([5, 10, 20, 50, 100, 150], ["5", "10", "20", "50", "100", "150"]); a.minorticks_off()
    a.set_xlabel("T (K)"); a.set_ylabel(KUNIT); a.set_title(f"(a) Filtered dataset ({len(d)} records)")
    hs = [Line2D([], [], ls="", marker="o", ms=4, color=SYS_COLOR[s], label=s if s != "U-free" else "Mo, Nb, Zr alloys")
          for s in SYSTEM_ORDER]
    hs += [Line2D([], [], ls="", marker="o", ms=4, color=INK2, label="measured"),
           Line2D([], [], ls="", marker="o", ms=4, color=INK2, mfc="none", label="calculated")]
    a.legend(handles=hs, ncol=2, loc="lower right", columnspacing=0.8, handletextpad=0.3, borderaxespad=0.2)
    a = ax[1]
    for s in SYSTEM_ORDER:
        for meas in (False, True):
            g = d[(d.system == s) & (d.meas == meas)]
            if len(g):
                a.scatter(g.U, g["T"], s=9, lw=0.7, color=SYS_COLOR[s], facecolors=SYS_COLOR[s] if meas else "none",
                          zorder=3 if meas else 2)
    a.set_xlim(-4, 104); a.set_ylim(0, 2800)
    a.set_xlabel("U content (at.%)"); a.set_ylabel("T (K)"); a.set_title("(b) Coverage in composition and temperature")
    kw = dict(fontsize=6.6, color=INK2, ha="center")
    a.text(58, 1990, "U–Nb with more than 10 at.% U and\nU–Mo with more than 25 at.% Mo:\ncalculated records only", **kw)
    a.text(91, 1500, "U–Pu:\none alloy", fontsize=6.6, color=SYS_COLOR["U–Pu"], ha="center")
    a.annotate("Mo, Nb, Zr and Nb-rich U–Nb (measured)", xy=(3, 2000), xytext=(8, 2620), fontsize=6.6, color=INK2,
               ha="left", va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    fig.tight_layout(w_pad=1.5); save(fig, "Figure_2_data")


# ---------------------------------------------------------------------------------------------------------- 3
def fig_random_split():
    S = p1_stats(["MLP", "RFR", "XGB-raw", "PB-np", "GP-noprior", "GP-F-noprior", "GPR-D-np", "GPR-D-np-FH"])
    fv = pd.read_csv("results/floor_vs_achieved.csv").set_index(["model", "scope"])
    blind, fid = fv.loc[("GPR-D-np", "all")], fv.loc[("GPR-D-np-FH", "all")]
    rows = [("MLP, reported (original dataset)", N["LuRMSEMLP"], np.nan, "pub"),
            ("RFR, reported (original dataset)", N["LuRMSERFR"], np.nan, "pub"),
            ("MLP, re-trained", *S["MLP"], "re"),
            ("RFR, re-trained", *S["RFR"], "re"),
            ("XGB, re-trained", *S["XGB-raw"], "re"),
            ("physics prior alone (PB-np)", *S["PB-np"], "pb"),
            ("GP, no prior", *S["GP-noprior"], "np"),
            ("GP + fidelity", *S["GP-F-noprior"], "np"),
            ("GP + physics prior", *S["GPR-D-np"], "gp"),
            ("GP + prior + fidelity (GP-FH)", *S["GPR-D-np-FH"], "fh")]
    col = {"pub": "#d9d8d2", "re": OTHER, "pb": C4, "np": "#c9bff0", "gp": "#8fb8ea", "fh": C1}
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.25), gridspec_kw=dict(width_ratios=[1.42, 1]))
    a = ax[0]
    yy = np.arange(len(rows))[::-1]
    a.axvspan(blind.floor_RMSE_lo, blind.floor_RMSE_hi, color=OTHER, alpha=0.22, lw=0)
    a.axvspan(fid.floor_RMSE_lo, fid.floor_RMSE_hi, color=C3, alpha=0.28, lw=0)
    for y0, (lab, v, sd, kind) in zip(yy, rows):
        a.barh(y0, v, height=0.62, color=col[kind], edgecolor=INK2 if kind == "pub" else "none", lw=0.6,
               hatch="////" if kind == "pub" else None)
        if np.isfinite(sd):
            a.errorbar(v, y0, xerr=sd, fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.8)
        a.text(v + (sd if np.isfinite(sd) else 0) + 0.15, y0, f"{v:.2f}" if v < 5 else f"{v:.1f}", va="center",
               fontsize=7, color=INK)
    a.set_yticks(yy, [r[0] for r in rows]); a.tick_params(axis="y", length=0)
    for t, (_, _, _, kind) in zip(a.get_yticklabels(), rows):
        t.set_fontweight("bold" if kind == "fh" else "normal")
    a.set_xlim(0, 11.6); a.set_xlabel("test " + RUNIT); a.grid(axis="y", visible=False)
    a.set_title("(a) Known alloys: ten random 70/30 splits")
    a.legend(handles=[Patch(color=C3, alpha=0.28, label="noise floor, fidelity known"),
                      Patch(color=OTHER, alpha=0.22, label="noise floor, fidelity ignored")],
             loc="lower right", borderaxespad=0.1)
    a = ax[1]
    d = data(); P = p1_predictions()
    i_r, p_r = P["XGB-raw"][0]; i_g, p_g = P["GPR-D-np-FH"][0]
    a.scatter(d.k.values[i_r], p_r, s=7, color=OTHER, lw=0, alpha=0.75, label="XGB, re-trained")
    m = d.meas.values[i_g]
    a.scatter(d.k.values[i_g][m], p_g[m], s=8, color=C1, lw=0, label="GP-FH, measured")
    a.scatter(d.k.values[i_g][~m], p_g[~m], s=8, facecolors="none", edgecolors=C1, lw=0.6, label="GP-FH, calculated")
    lim = [4.5, 170]
    a.plot(lim, lim, color=INK2, lw=0.8)
    for f in (0.9, 1.1):
        a.plot(lim, [l * f for l in lim], color=INK2, lw=0.5, ls="--")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lim); a.set_ylim(lim)
    t = [5, 10, 20, 50, 100]
    a.set_xticks(t, [str(v) for v in t]); a.set_yticks(t, [str(v) for v in t]); a.minorticks_off()
    a.set_xlabel("reference " + KUNIT); a.set_ylabel("predicted " + KUNIT)
    a.set_title("(b) Test predictions, split 0"); a.legend(loc="upper left", borderaxespad=0.2, handletextpad=0.2)
    a.text(0.97, 0.05, "dashed: ±10 %", transform=a.transAxes, ha="right", fontsize=6.5, color=INK2)
    fig.tight_layout(w_pad=1.2); save(fig, "Figure_3_random_split")


# ---------------------------------------------------------------------------------------------------------- 4
def fig_noise_floor():
    fv = pd.read_csv("results/floor_vs_achieved.csv").set_index(["model", "scope"])
    lc = pd.read_csv("results/learning_curves.csv")
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.55), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.0]))
    a = ax[0]
    groups = [("measured", "exp"), ("calculated", "calc")]
    cols = ["#bfe8d6", C3, "#c9bff0", C1]
    labs = ["floor, lower", "floor, upper", "GP-F, no prior", "GP-FH (prior)"]
    for j, (lab, sc) in enumerate(groups):
        r, q = fv.loc[("GPR-D-np-FH", sc)], fv.loc[("GP-F-noprior", sc)]
        vals = [r.floor_RMSE_lo, r.floor_RMSE_hi, q.RMSE, r.RMSE]
        for k, (v, c) in enumerate(zip(vals, cols)):
            x = j + (k - 1.5) * 0.215
            a.bar(x, v, width=0.2, color=c, label=labs[k] if j == 0 else None)
            a.text(x, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, color=INK, rotation=90)
    a.set_xticks([0, 1], ["measured\nrecords", "calculated\nrecords"]); a.tick_params(axis="x", length=0)
    a.set_ylabel("test " + RUNIT); a.set_ylim(0, 1.55); a.set_yticks([0, 0.4, 0.8, 1.2]); a.grid(axis="x", visible=False)
    a.legend(loc="upper left", borderaxespad=0.1, ncol=2, columnspacing=0.6, handlelength=0.9, handletextpad=0.35,
             fontsize=6.1)
    a.set_title("(a) Error vs. noise floor")
    fl = fv.loc[("GPR-D-np-FH", "all")]
    for k, (proto, xlab, title) in enumerate([("random", "training records", "(b) Known alloys"),
                                              ("group", "training alloys (% of available)", "(c) Unseen alloys")]):
        a = ax[k + 1]
        a.axhspan(fl.floor_RMSE_lo, fl.floor_RMSE_hi, color=C3, alpha=0.25, lw=0)
        for m, lab, c in [("PB-np", "physics prior (PB-np)", C4), ("GPR-D-np-FH", "GP-FH", C1)]:
            g = lc[(lc.protocol == proto) & (lc.model == m)]
            x = g.n.values if proto == "random" else 100 * g.frac.values
            a.plot(x, g.RMSE.values, "o-", color=c, ms=3.0, lw=1.1, label=lab)
        a.set_xlabel(xlab); a.set_ylim(0, 9.6 if proto == "group" else 4.8); a.set_title(title)
        a.set_ylabel("test " + RUNIT, labelpad=1.5)
        a.text(0.03, (fl.floor_RMSE_hi + 0.08) / (9.6 if proto == "group" else 4.8), "noise floor", transform=a.transAxes,
               ha="left", va="bottom", fontsize=6.2, color="#0e7a52")
        if k == 0:
            a.legend(loc="upper right", borderaxespad=0.1)
    fig.tight_layout(w_pad=0.6); save(fig, "Figure_4_noise_floor")


# ---------------------------------------------------------------------------------------------------------- 5
def fig_unseen():
    d = data(); y = d.k.values
    P2 = p2_predictions(len(d))
    tab = pd.read_csv("results/p2_by_system.csv")
    fig = plt.figure(figsize=(W, 4.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.08], hspace=0.55, wspace=0.32)
    a = fig.add_subplot(gs[0, :])
    systems = SYSTEM_ORDER
    models = ["RFR", "GP, no prior", "PB-np", "GP-FH", "ENS-F"]
    labels = {"RFR": "RFR (black box)", "GP, no prior": "GP without prior", "PB-np": "physics prior alone",
              "GP-FH": "GP-FH (GP + prior)", "ENS-F": "ENS-F (ensemble + prior)"}
    ymax = 12
    for j, m in enumerate(models):
        g = tab[tab.model == m].set_index("system").reindex(systems)
        xs = np.arange(len(systems)) + (j - 2) * 0.165
        v = g.RMSE.values
        a.bar(xs, np.minimum(v, ymax), width=0.155, color=MODEL_COLOR[m], label=labels[m])
        for x, vi in zip(xs, v):
            if vi > ymax:
                a.text(x, ymax + 0.2, f"{vi:.0f}", ha="center", va="bottom", fontsize=6.2, color=INK)
    nrec = d.system.value_counts()
    names = {"U": "unalloyed U", "U-free": "Mo, Nb, Zr\nand alloys"}
    a.set_xticks(range(len(systems)), [f"{names.get(s, s)}\n({nrec[s]} rec.)" for s in systems])
    a.tick_params(axis="x", length=0); a.set_ylim(0, 16.2); a.set_yticks([0, 3, 6, 9, 12]); a.grid(axis="x", visible=False)
    a.set_ylabel(RUNIT); a.legend(ncol=5, loc="upper center", borderaxespad=0.0, columnspacing=1.1, fontsize=6.6)
    a.set_title("(a) Unseen alloys: leave-alloy-out RMSE by alloy system (mean of three repeats)")
    ens = P2["ENS-npF"][0]
    panels = [("(b) U–Zr", "Zr", [12.1, 39.5, 85.9], True), ("(c) U–Mo and U–Pu", "Mo", [11.5, 21.6], False),
              ("(d) U–Nb (Nb-rich)", "Nb", [90.0, 91.0, 96.0], False)]
    pal = [C1, C2, C7]
    for k, (title, X, comps, kim) in enumerate(panels):
        a = fig.add_subplot(gs[1, k])
        series = [(X, c) for c in comps] + ([("Pu", 9.8)] if X == "Mo" else [])
        for q, (el, c) in enumerate(series):
            others = [e for e in ["Mo", "Nb", "Zr", "Pu"] if e != el]
            sel = d.meas & (d[el].round(1) == c) & (d[others].sum(axis=1) < 0.05) & (d.U > 0.05)
            g = d[sel].sort_values("T")
            # one source per composition: the longest measured series
            src = g.ref.value_counts().index[0]
            g = g[g.ref == src]
            col = pal[q % 3]
            lab = f"U–{c:g}{el}"
            a.plot(g["T"], g.k, "o", color=col, ms=3.6, label=lab)
            a.plot(g["T"], ens[g.index], "-", color=col, lw=1.2)
            if kim:
                tt = np.linspace(max(300, g["T"].min()), min(1173, g["T"].max()), 50)
                a.plot(tt, kim2014_uzr(np.full_like(tt, c), tt), ls="--", color=col, lw=0.9)
        a.set_xlabel("T (K)"); a.set_title(title)
        if k == 0:
            a.set_ylabel(KUNIT)
        a.legend(loc="upper left", borderaxespad=0.1, handletextpad=0.3)
    hs = [Line2D([], [], ls="", marker="o", color=INK2, ms=3.6, label="measured"),
          Line2D([], [], color=INK2, lw=1.2, label="ENS-F, alloy withheld from training"),
          Line2D([], [], color=INK2, lw=0.9, ls="--", label="correlation of Kim et al. (U–Zr)")]
    fig.legend(handles=hs, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.035), fontsize=7)
    save(fig, "Figure_5_unseen_alloys")


# ---------------------------------------------------------------------------------------------------------- 6
def fig_interpretation():
    S = pd.read_csv("results/xai_shap_ensnp.csv")
    bud = pd.read_csv("results/xai_resistivity_budget.csv")
    fig = plt.figure(figsize=(W, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.82, 0.95, 1.25], left=0.115, right=0.995, top=0.9, bottom=0.33, wspace=0.62)
    ax = [fig.add_subplot(gs[0, j]) for j in range(3)]
    a = ax[0]
    feats = ["T", "Zr", "Mo", "Nb", "Pu"]
    imp = [100 * S[f].abs().mean() for f in feats]
    order = np.argsort(imp)
    cols = {"T": INK2, "Zr": C1, "Mo": C2, "Nb": C3, "Pu": C7}
    a.barh(range(len(feats)), [imp[i] for i in order], color=[cols[feats[i]] for i in order], height=0.6)
    for yi, i in enumerate(order):
        a.text(imp[i] + 0.6, yi, f"{imp[i]:.0f}", va="center", fontsize=6.8)
    a.set_yticks(range(len(feats)), [("temperature" if feats[i] == "T" else feats[i] + " content") for i in order])
    a.tick_params(axis="y", length=0); a.grid(axis="y", visible=False)
    a.set_xlabel("mean |Shapley value|\n(% of k)"); a.set_xlim(0, 34); a.set_title("(a) What sets k (U-rich)")
    a = ax[1]
    C = pd.read_csv("results/solute_costs.csv"); C = C[(C.model == "ENS-g") & (C["range"] == "0-20")]
    D = pd.read_csv("results/solute_costs_data.csv")
    els = ["Zr", "Mo", "Nb", "Pu"]
    for j, (T, shade) in enumerate([(1073, 1.0), (1273, 0.45)]):
        g = C[C["T"] == T].set_index("solute").reindex(els)
        xs = np.arange(len(els)) + (j - 0.5) * 0.36
        a.bar(xs, g.pct_per_at, width=0.34, color=[cols[e] for e in els], alpha=shade)
        a.errorbar(xs, g.pct_per_at, yerr=g.sd, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
    for i, e in enumerate(els):
        g = D[D.solute == e]
        jit = np.linspace(-0.07, 0.07, len(g)) if len(g) > 1 else np.zeros(1)
        for (_, r), dx in zip(g.iterrows(), jit):
            a.plot(i - 0.18 + dx, r.pct_per_at, "o", ms=3.2, mew=0.7, color=INK, mfc=INK if r.measured else SURF, zorder=4)
    a.set_xticks(range(len(els)), els); a.tick_params(axis="x", length=0); a.grid(axis="x", visible=False)
    a.set_ylabel("loss of k per at.% (%)"); a.set_ylim(0, 1.75)
    hs = [Patch(color=INK2, alpha=1.0, label="model, 1073 K"), Patch(color=INK2, alpha=0.45, label="model, 1273 K"),
          Line2D([], [], ls="", marker="o", ms=3.2, color=INK, label="records, measured"),
          Line2D([], [], ls="", marker="o", ms=3.2, color=INK, mfc=SURF, label="records, calculated")]
    a.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2, columnspacing=0.6, handlelength=1.0,
             handletextpad=0.35, fontsize=6.1)
    a.set_title("(b) Loss of k per at.% solute")
    a = ax[2]
    rows = bud[bud.label.str.contains("1073")].reset_index(drop=True)
    names = ["U" if l.split(",")[0] == "U" else "+ " + l.split(",")[0].split("-10")[-1] for l in rows.label]
    parts = [("intr_U", "U matrix", "#c9c7bf"), ("intr_X", "solute, intrinsic", C4), ("nordheim", "disorder (Nordheim)", C8)]
    yy = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for key, lab, c in parts:
        a.barh(yy, rows[key].values, left=left, color=c, height=0.62, label=lab)
        left += rows[key].values
    for y0, l, r in zip(yy, left, rows.itertuples()):
        if r.Index > 0:
            a.text(l + 1.5, y0, f"{100 * r.nordheim / (r.intr_X + r.nordheim):.0f} % disorder", va="center", fontsize=6.3,
                   color=INK2)
    a.set_yticks(yy, names); a.tick_params(axis="y", length=0); a.grid(axis="y", visible=False)
    a.set_xlim(0, 150); a.set_xlabel(r"resistivity before saturation ($\mu\Omega$ cm)")
    a.legend(loc="upper center", bbox_to_anchor=(0.42, -0.25), ncol=2, fontsize=6.1, columnspacing=0.8, handlelength=1.0,
             handletextpad=0.35)
    a.set_title("(c) U + 10 at.% X at 1073 K")
    save(fig, "Figure_6_interpretation")


# ---------------------------------------------------------------------------------------------------------- GA
def fig_graphical_abstract():
    """Graphical abstract at its printed size (13 cm x 5.3 cm; smallest text 6.5 pt), in the style of Fig. 1."""
    Wg, Hg = 13 / 2.54, 5.3 / 2.54
    fig = plt.figure(figsize=(Wg, Hg))
    a = fig.add_axes([0, 0, 0.47, 1]); a.axis("off")
    a.set_xlim(0, 47); a.set_ylim(0, 47 * Hg / (0.47 * Wg)); a.set_aspect("equal")
    ink, ink2, muted = BIO["ink"], BIO["ink2"], BIO["muted"]
    steps = [("Electron-transport prior", "Wiedemann–Franz, Nordheim, saturation", BIO["amber"], icon_curve),
             ("Gaussian process on the prior", "knows measured vs. calculated records", BIO["blue"], icon_gp),
             ("Tested on unseen data", "held-out records and withheld alloys", BIO["green"], icon_bars),
             ("Alloying rules (γ phase)", f"k per atomic %: Zr/Mo −{(N['CostZrMoLo'] + N['CostZrMoHi']) / 2:.1f}%, "
              f"Nb −{(N['CostNbLo'] + N['CostNbHi']) / 2:.1f}%", BIO["purple"], icon_bulb)]
    top = 47 * Hg / (0.47 * Wg)
    ch, gap = (top - 2.0 - 3 * 1.3) / 4, 1.3
    for i, (t1, t2, c, icon) in enumerate(steps):
        y0 = top - 1.0 - (i + 1) * ch - i * gap
        bio_card(a, 1.0, y0, 45.0, ch, z=1, r=1.0)
        a.add_patch(FancyBboxPatch((1.0, y0), 2.2, ch, boxstyle="round,pad=0,rounding_size=1.0", fc=c, ec="none",
                                   zorder=1.3))
        a.add_patch(Rectangle((2.2, y0), 1.0, ch, fc=c, ec="none", zorder=1.31))
        icon(a, 7.6, y0 + ch / 2, c, s=0.62)
        a.text(12.6, y0 + ch * 0.66, t1, ha="left", va="center", fontsize=7.0, color=ink, fontweight="bold", zorder=5)
        a.text(12.6, y0 + ch * 0.30, t2, ha="left", va="center", fontsize=6.5, color=ink2, zorder=5)
        if i < len(steps) - 1:
            bio_chevron(a, 7.6, y0 - gap / 2, s=0.55)
    b = fig.add_axes([0.575, 0.2, 0.41, 0.66])
    fl = pd.read_csv("results/floor_vs_achieved.csv").set_index(["model", "scope"]).loc[("GPR-D-np-FH", "all")]
    bb = [N["PoneRMSERFR"], N["PtwoallRMSEMLP"]]
    pi = [N["PoneRMSEGPRDnpFH"], N["PtwoBestRMSE"]]
    xx = np.arange(2)
    b.fill_between([-0.45, 0.45], fl.floor_RMSE_lo, fl.floor_RMSE_hi, color=BIO["green"], alpha=0.25, lw=0,
                   label="noise floor of the data")
    b.bar(xx - 0.19, bb, width=0.36, color="#b7bfcc", label="published ML, re-trained")
    b.bar(xx + 0.19, pi, width=0.36, color=BIO["blue"], label="this work (physics-informed)")
    for x0, v in list(zip(xx - 0.19, bb)) + list(zip(xx + 0.19, pi)):
        b.text(x0, v * 1.12, f"{v:.1f}" if v >= 2 else f"{v:.2f}", ha="center", va="bottom", fontsize=6.6, color=ink)
    b.set_yscale("log"); b.set_ylim(0.25, 160); b.set_yticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
    b.minorticks_off()
    b.set_xticks(xx, ["known alloys\n(held-out records)", "unseen alloys\n(withheld alloys)"], fontsize=6.6)
    b.tick_params(labelsize=6.6, length=2, pad=1.5)
    b.set_ylabel("test RMSE (W m$^{-1}$ K$^{-1}$)", fontsize=6.8, labelpad=2)
    b.set_title("Thermal conductivity of U alloys", fontsize=7.4, pad=3)
    b.legend(fontsize=6.3, loc="upper left", frameon=False, handlelength=1.1, borderaxespad=0.2, labelspacing=0.25)
    b.grid(axis="x", visible=False)
    fig.savefig(f"{FIG}/graphical_abstract.pdf"); fig.savefig(f"{FIG}/graphical_abstract.png", dpi=600); plt.close(fig)


ALL = {"approach": fig_approach, "data": fig_data, "random_split": fig_random_split, "noise_floor": fig_noise_floor,
       "unseen": fig_unseen, "interpretation": fig_interpretation, "ga": fig_graphical_abstract}

if __name__ == "__main__":
    import sys
    for name in (sys.argv[1:] or ALL):
        ALL[name]()
        print("figure:", name)
