"""Shared typography for every figure of the paper (main text, Supplementary Material and graphical abstract).

Registers the static Roboto instances bundled in fonts/ (SIL Open Font License, fonts/OFL.txt) with matplotlib and
sets Roboto for text and mathematical labels, so that all figures use one typeface. The static instances were cut
from the variable Google Fonts release with fontTools (wght 300/400/500/700, wdth 100), because matplotlib cannot
select weights from a variable font.
"""
import os
import matplotlib
from matplotlib import font_manager

FONT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts")
FAMILY = "Roboto"


def use_roboto():
    for f in sorted(os.listdir(FONT_DIR)):
        if f.endswith(".ttf"):
            font_manager.fontManager.addfont(os.path.join(FONT_DIR, f))
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [FAMILY, "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": FAMILY, "mathtext.it": f"{FAMILY}:italic",
        "mathtext.bf": f"{FAMILY}:bold", "mathtext.sf": FAMILY, "mathtext.fallback": "stixsans", "font.cursive": [FAMILY], "font.fantasy": [FAMILY],
        "pdf.fonttype": 42, "ps.fonttype": 42})
    return FAMILY
