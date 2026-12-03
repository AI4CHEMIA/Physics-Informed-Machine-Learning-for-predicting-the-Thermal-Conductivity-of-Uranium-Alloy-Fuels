"""
Verification of the stored results and of the manuscript built from them.

  1. data integrity      SHA-256 of the input file and of the audited data against data/SHA256SUMS
  2. headline numbers    recomputed from the stored predictions with plain numpy (independently of analyze*.py
                         and make_tables.py) and compared with the values printed in the manuscript
                         (manuscript/generated/numbers.json)
  3. noise estimates     the model-free five-point noise estimates recomputed from the filtered dataset
  4. re-fit              the phase-free physics baseline and GP-FH re-trained on split 0 of P1; their test
                         predictions must equal the stored ones (skipped with --quick)
  5. manuscript          figures of the article and supplement exist, are up to date and numbered in order; citations
                         and references.bib agree; abstract <= 250 words without references; highlights within the
                         journal limits; < 35 pages; no undefined macro/citation/reference in the last LaTeX builds

Usage:  python scripts/verify_results.py [--quick]
Exit status 0 when every check passes, 1 otherwise.
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import os, sys, re, json, glob, time, hashlib, pickle, shutil, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np
import pandas as pd

FAIL = []


def check(ok, label, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAIL.append(label)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ 1
def data_integrity():
    print("1. data integrity")
    sums = {}
    for line in open("data/SHA256SUMS"):
        if line.strip():
            h, name = line.split()
            sums[name] = h
    for name, h in sums.items():
        check(os.path.exists(f"data/{name}") and sha256(f"data/{name}") == h, f"data/{name} checksum")
    d = pd.read_csv("data/data_filtered.csv")
    check(len(d) == 795, "filtered dataset: 795 records", f"{len(d)}")
    check(bool(np.all(np.isfinite(d.k)) and np.all(d.k > 0)), "filtered dataset: k finite and positive")
    return d


# ------------------------------------------------------------------------------------------------ 2
def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def headline_numbers(d, N):
    from predstore import p1_predictions, p2_predictions
    from noise import fidelity
    print("2. headline numbers recomputed from stored predictions")
    y, fid = d.k.values, fidelity(d)
    P1 = p1_predictions()
    tag = lambda m: re.sub(r"[^A-Za-z]", "", m)
    for m in ["GPR-D-np-FH", "GPR-D-np", "STK", "RFR", "MLP", "PB-np"]:
        per = [rmse(p - y[i]) for s, (i, p) in sorted(P1[m].items())]
        check(len(per) == 10 and abs(np.mean(per) - N[f"PoneRMSE{tag(m)}"]) < 5e-4,
              f"P1 RMSE {m} = {np.mean(per):.3f} (manuscript {N[f'PoneRMSE{tag(m)}']:.3f})")
    i_p = sorted(P1["GPR-D-np-FH"].items())
    mae = np.mean([np.mean(np.abs(p - y[i])) for s, (i, p) in i_p])
    mape = np.mean([100 * np.mean(np.abs(p - y[i]) / y[i]) for s, (i, p) in i_p])
    expr = np.mean([rmse((p - y[i])[fid[i] == "exp"]) for s, (i, p) in i_p])
    check(abs(mae - N["PoneMAEGPRDnpFH"]) < 5e-4, f"P1 MAE GP-FH = {mae:.3f}")
    check(abs(mape - N["PoneMAPEGPRDnpFH"]) < 5e-3, f"P1 MAPE GP-FH = {mape:.2f} %")
    check(abs(expr - N["PoneRMSEExpGPRDnpFH"]) < 5e-4, f"P1 RMSE GP-FH, measured records = {expr:.3f}")
    P2 = p2_predictions(len(d))
    isU = d.U.values >= 50
    best = np.mean([rmse(p - y) for r, p in sorted(P2["ENS-npF"].items())])
    bestU = np.mean([rmse((p - y)[isU]) for r, p in sorted(P2["ENS"].items())])
    check(len(P2["ENS-npF"]) == 3 and abs(best - N["PtwoBestRMSE"]) < 5e-4,
          f"P2 RMSE ENS-F, all alloys = {best:.3f} (manuscript {N['PtwoBestRMSE']:.3f})")
    check(abs(bestU - N["PtwoBestURMSE"]) < 5e-4, f"P2 RMSE ENS, U-rich alloys = {bestU:.3f}")
    lu = N["LuRMSEMLP"] / N["PoneRMSEGPRDnpFH"]
    check(abs(lu - N["FactorVsLuMLP"]) < 1e-6, f"improvement over the reported MLP RMSE: x{lu:.1f}")


# ------------------------------------------------------------------------------------------------ 3
def noise_estimates(d, N):
    from noise import pseudo_residuals, sigma, ROUNDING_SIGMA_INT
    print("3. model-free noise estimates")
    r = pseudo_residuals(d, np.log(d.k.values), 5); r = r[r.fid == "exp"]
    check(abs(100 * sigma(r.r, robust=True) - N["SigExpRobust"]) < 1e-6 and abs(100 * sigma(r.r) - N["SigExpMean"]) < 1e-6,
          f"measured series: {100 * sigma(r.r, robust=True):.2f} % (robust) / {100 * sigma(r.r):.2f} % (mean)")
    r = pseudo_residuals(d, d.k.values, 5); r = r[r.fid == "calc"]
    check(abs(sigma(r.r) - N["SigCalcMean"]) < 1e-6 and abs(sigma(r.r, robust=True) - N["SigCalcRobust"]) < 1e-6,
          f"calculated series: {sigma(r.r):.2f} W/m/K (mean) / {sigma(r.r, robust=True):.2f} (robust)")
    check(abs(ROUNDING_SIGMA_INT - N["RoundSigma"]) < 1e-12, "rounding noise of integer values = 1/sqrt(12)")
    check(N["FloorFidRMSELo"] < N["PoneRMSEExpGPRDnpFH"] <= 1.05 * N["FloorFidRMSEHi"] + 0.05,
          f"measured-record error {N['PoneRMSEExpGPRDnpFH']:.2f} at the fidelity-aware floor "
          f"{N['FloorFidRMSELo']:.2f}-{N['FloorFidRMSEHi']:.2f}")


# ------------------------------------------------------------------------------------------------ 3b
def controls_and_costs(d, N):
    from predstore import p1_predictions, p2_predictions
    print("3b. control experiments without the prior, and solute costs")
    y = d.k.values
    P1, P2 = p1_predictions(), p2_predictions(len(d))
    for m, tag in (("GP-F-noprior", "GPFnoprior"), ("XGB-raw-F", "XGBrawF")):
        r1 = np.mean([rmse(p - y[i]) for s_, (i, p) in sorted(P1[m].items())])
        r2 = np.mean([rmse(p - y) for r, p in sorted(P2[m].items())])
        check(len(P1[m]) == 10 and len(P2[m]) == 3 and abs(r1 - N[f"PoneRMSE{tag}"]) < 5e-4 and abs(r2 - N[f"PtwoallRMSE{tag}"]) < 5e-4,
              f"{m}: known alloys {r1:.2f}, unseen alloys {r2:.2f} W/m/K")
    g4 = {m: np.mean([rmse(p - y[i]) for s_, (i, p) in sorted(P1[m].items())])
          for m in ("GP-noprior", "GPR-D-np", "GP-F-noprior", "GPR-D-np-FH")}
    check(g4["GP-noprior"] > g4["GPR-D-np"] > g4["GP-F-noprior"] > g4["GPR-D-np-FH"] and
          all(abs(g4[m] - N[f"PoneRMSE{t}"]) < 5e-4 for m, t in (("GP-noprior", "GPnoprior"), ("GPR-D-np", "GPRDnp"),
                                                                ("GP-F-noprior", "GPFnoprior"), ("GPR-D-np-FH", "GPRDnpFH"))),
          "GP, prior x data type (text: both lower the error, the data type more): "
          + ", ".join(f"{m} {v:.2f}" for m, v in g4.items()))
    scan = pd.read_csv("results/design_binary_scans.csv")
    scan = scan[(scan.model == "ENS-g") & scan["T"].isin([1073, 1273])]
    cost = {}
    for (X, T), g in scan.groupby(["solute", "T"]):
        g = g.set_index("x").k
        cost.setdefault(X, []).append(-100 * (np.log(g[20.0]) - np.log(g[0.0])) / 20.0)
    zm = cost["Zr"] + cost["Mo"]
    check(abs(min(zm) - N["CostZrMoLo"]) < 1e-9 and abs(max(zm) - N["CostZrMoHi"]) < 1e-9 and
          abs(min(cost["Nb"]) - N["CostNbLo"]) < 1e-9 and abs(max(cost["Nb"]) - N["CostNbHi"]) < 1e-9,
          f"solute costs (0-20 at.%, 1073-1273 K): Zr/Mo {min(zm):.2f}-{max(zm):.2f} %, Nb {min(cost['Nb']):.2f}-{max(cost['Nb']):.2f} % per at.%")


# ------------------------------------------------------------------------------------------------ 4
def refit(d):
    import models
    models.N_JOBS = 1
    from models import PhysGPR, PB
    from evalcore import random_split
    print("4. re-fit determinism (P1, split 0)")
    tr, te = random_split(d, 0)
    dtr, dte = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True)
    old = pickle.load(open("results/preds_P1.pkl", "rb"))
    opt = pickle.load(open("results/preds_opt_P1.pkl", "rb"))
    t = time.time(); p = PB("phys_nophase").fit(dtr).predict(dte)
    ref = old[("test", 0, "PB-np")]["pred"]
    dev = float(np.max(np.abs(p / ref - 1)))
    check(np.array_equal(old[("test", 0, "PB-np")]["idx"], te) and dev < 1e-6,
          f"PB-np re-fit, max relative deviation {dev:.1e}", f"{time.time() - t:.0f} s")
    t = time.time(); p = PhysGPR("phys_nophase", seed=0, fidelity=True, hetero=True).fit(dtr).predict(dte)
    ref = opt[("split", 0, None)]["pred"]["GPR-D-np-FH"]
    dev = float(np.max(np.abs(p / ref - 1)))
    check(dev < 1e-4, f"GP-FH re-fit, max relative deviation {dev:.1e}", f"{time.time() - t:.0f} s")


# ------------------------------------------------------------------------------------------------ 5
def manuscript():
    print("5. figures and manuscript")
    mt = open("manuscript/main.tex").read()           # sections in document order
    main = "\n".join([mt] + [open(f"manuscript/{f}" + ("" if f.endswith(".tex") else ".tex")).read()
                              for f in re.findall(r"\\input\{(sections/[^}]+)\}", mt)])
    supp = open("manuscript/supplementary.tex").read()
    newest_input = max(os.path.getmtime(f) for f in glob.glob("results/*") + ["scripts/figures.py", "scripts/figures_main.py"])
    for name, tex, pat in (("main text", main, r"figures/Figure_(\d+)_"), ("supplement", supp, r"figures/Figure_S(\d+)_")):
        figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{\.\./figures/([^}]+)\}", tex)
        missing = [f for f in figs if not os.path.exists(f"figures/{f}")]
        stale = [f for f in figs if f not in missing and os.path.getmtime(f"figures/{f}") < newest_input - 1]
        nums = [int(m) for m in re.findall(pat, "\n".join("figures/" + f for f in figs))]
        check(not missing and not stale, f"{name}: {len(figs)} figures exist and are newer than their inputs", ", ".join(missing + stale))
        check(nums == list(range(1, len(nums) + 1)) and len(nums) == len(figs), f"{name}: figure files numbered 1..n in order")
    cited = set(k.strip() for g in re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])?\{([^}]+)\}", main + supp) for k in g.split(","))
    bib = set(re.findall(r"@\w+\{([^,]+),", open("manuscript/references.bib").read()))
    check(cited <= bib, f"all {len(cited)} cited keys are in references.bib", ", ".join(sorted(cited - bib)))
    check(bib <= cited, "every references.bib entry is cited", ", ".join(sorted(bib - cited)))
    ab = open("manuscript/sections/abstract.tex").read()
    check("\\cite" not in ab and "Lu" not in ab, "abstract cites no reference and does not name Lu et al.")
    # the abstract states its numbers literally (no macros): each must equal the value computed from the results
    NUMS = json.load(open("manuscript/generated/numbers.json"))
    expect = {"94\\%": f"{NUMS['ElecFracURich']:.0f}" == "94", "795": f"{NUMS['NFiltered']:.0f}" == "795",
              "1.47\\%": f"{NUMS['PoneMAPEGPRDnpFH']:.2f}" == "1.47",
              "68\\%, 75\\% and 73\\%": (f"{NUMS['RedLitRMSE']:.0f}", f"{NUMS['RedLitMAE']:.0f}",
                                          f"{NUMS['RedLitMAPE']:.0f}") == ("68", "75", "73"),
              "by 38\\%": f"{NUMS['RedFidGivenPriorRMSE']:.0f}" == "38" and float(NUMS["PonePFidGivenPriorRMSE"]) < 0.05,
              "by 81\\%": f"{NUMS['RedPriorUnseenRMSE']:.0f}" == "81" and float(NUMS["PtwoPWilcoxGPRDnpFHvsGPFnoprior"]) < 0.05,
              "59\\%, 48\\% and 40\\% lower": (f"{NUMS['RedLitUnseenRMSE']:.0f}", f"{NUMS['RedLitUnseenMAE']:.0f}",
                                                f"{NUMS['RedLitUnseenMAPE']:.0f}") == ("59", "48", "40"),
              "0.8--1.0\\%": f"{NUMS['CostZrMoLo']:.1f}--{NUMS['CostZrMoHi']:.1f}" == "0.8--1.0",
              "0.6--0.8\\%": f"{NUMS['CostNbLo']:.1f}--{NUMS['CostNbHi']:.1f}" == "0.6--0.8"}
    bad = [k for k, ok in expect.items() if not ok or k.replace("\\\\", "\\") not in ab]
    check(not bad and "\\" + "Pone" not in ab, "abstract numbers (written literally) match the results", ", ".join(bad))
    hl = [l[2:].strip() for l in open("manuscript/highlights.txt") if l.startswith("- ")]
    check(3 <= len(hl) <= 5 and all(len(h) <= 85 for h in hl), f"{len(hl)} highlights, longest {max(map(len, hl))} characters")
    from PIL import Image
    w, h = Image.open("figures/graphical_abstract.png").size
    check(w >= 1328 and w > h, f"graphical abstract {w} x {h} px")
    for doc in ("main", "supplementary"):
        log = f"manuscript/{doc}.log"
        if os.path.exists(log):
            L = open(log, errors="replace").read()
            bad = re.findall(r"Undefined control sequence|Citation `[^']+' .*undefined|Reference `[^']+' .*undefined|^! .*", L, re.M)
            check(not bad, f"last LaTeX build of {doc}: no undefined macro, citation or reference", "; ".join(bad[:3]))
    if os.path.exists("manuscript/main.pdf") and shutil.which("pdftotext"):
        pages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", "manuscript/main.pdf"], capture_output=True, text=True).stdout).group(1))
        check(pages < 35, f"manuscript: {pages} pages (limit set for this paper: < 35)")
        txt = subprocess.run(["pdftotext", "-f", "1", "-l", "3", "manuscript/main.pdf", "-"], capture_output=True, text=True).stdout
        m = re.search(r"\nAbstract\n(.*?)\nKeywords", txt, re.S)
        if m:
            body = re.sub(r"∗\s*Corresponding author.*?\d{4}\n", "", m.group(1), flags=re.S)   # title-page footnote
            body = re.sub(r"([-–])\n\s*", lambda g: "" if g.group(1) == "-" else "–", body)        # line-end hyphens
            words = sum(1 for w in body.split() if re.search(r"\w", w))                          # tokens with a letter/digit
            check(words <= 250, f"abstract: {words} words (limit 250)")


if __name__ == "__main__":
    t0 = time.time()
    N = json.load(open("manuscript/generated/numbers.json"))
    d = data_integrity()
    headline_numbers(d, N)
    noise_estimates(d, N)
    controls_and_costs(d, N)
    if "--quick" not in sys.argv:
        refit(d)
    manuscript()
    print(f"\n{'ALL CHECKS PASSED' if not FAIL else f'{len(FAIL)} CHECK(S) FAILED'}  ({time.time() - t0:.0f} s)")
    sys.exit(1 if FAIL else 0)
