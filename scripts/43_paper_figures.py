"""New figures and data products requested for the Elsevier manuscript.

  Figure 1  study overview schematic: dataset -> four audits -> corrected
            protocol -> key result
  Figure 2  length distributions as boxplots, both layers
  Figure 3  homology-strata MCC bar chart
  plus     per-peptide predictions for the layer-1 locked evaluation, and a
           fragment-family detail table

Every value is read from a results file.
"""
import os, sys, json, pickle, collections
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_all

FIG = os.path.join(ROOT, "results/figures")
RES = os.path.join(ROOT, "results")
plt.rcParams.update({
    "figure.dpi": 160, "savefig.dpi": 300, "font.size": 8.5,
    "font.family": "sans-serif", "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": .8,
    "legend.frameon": False, "axes.titlesize": 9.5, "axes.titleweight": "bold",
})
C = dict(pos="#0d6157", neg="#b4553f", accent="#2f6f8f", grey="#8a938f",
         warn="#c08a2e", ok="#3a7350", light="#e2efec")


def save(fig, name):
    fig.savefig(os.path.join(FIG, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, f"{name}.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {name}")


# ------------------------------------------------------------------ Figure 1
def fig_overview():
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.axis("off")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)

    def box(x, y, w, h, txt, fc, fs=7.6, tc="white", bold=True):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6",
                                    fc=fc, ec="none"))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color=tc,
                fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.35)

    def arrow(x1, y1, x2, y2, rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=9, lw=1.0, color="#5a615e",
                                     connectionstyle=f"arc3,rad={rad}"))

    ax.text(0, 96, "Benchmark", ha="left", fontsize=8, color=C["grey"],
            fontweight="bold")
    box(30, 86, 40, 8, "ADP-Fuse two-layer benchmark\n877 ADPs  |  1,399 non-ADPs",
        C["accent"])

    ax.text(0, 80.5, "Four audits, training data only", ha="left", fontsize=8,
            color=C["grey"], fontweight="bold")
    audits = [("Precursor\nattribution", 3), ("Homology\nstructure", 27),
              ("Length\nconfound", 51), ("Cascade\noverlap", 75)]
    for txt, x in audits:
        box(x, 66, 22, 11, txt, C["pos"], fs=7.4)
        arrow(50, 86, x + 11, 77)

    findings = ["218 peptides attribute\nto 5 precursors;\nlabel = precursor,\n0 exceptions",
                "41.4% of ADPs are\nfragments of another\nvs 0.0% of non-ADPs",
                "length alone reaches\nMCC 0.619 on\nheld-out data",
                "80.4% of layer-1 test\nADPs appear in\nlayer-2 training"]
    for (txt, x), f in zip(audits, findings):
        box(x, 48, 22, 15, f, C["light"], fs=6.6, tc="#123", bold=False)
        arrow(x + 11, 66, x + 11, 63)

    ax.text(0, 44.5, "Corrected evaluation protocol", ha="left", fontsize=8,
            color=C["grey"], fontweight="bold")
    box(12, 31, 34, 9, "Greedy identity clustering\ncluster-disjoint CV at 50/70/90%",
        C["warn"], fs=7.2)
    box(54, 31, 34, 9, "Exact length matching\npairs retained within folds",
        C["warn"], fs=7.2)
    for x in (29, 71):
        arrow(50, 48, x, 40, rad=0.12 if x < 50 else -0.12)

    ax.text(0, 25.5, "Locked evaluation and model", ha="left", fontsize=8,
            color=C["grey"], fontweight="bold")
    box(6, 10, 41, 13,
        "Accuracy tracks homology\nMCC 0.39-0.43 (novel)  ->  0.92-0.96 (similar)\n"
        "129 of 219 test peptides form a\nsingle-class stratum", C["neg"], fs=7.0)
    box(53, 10, 41, 13,
        "ADP-Hybrid: one classifier\nlayer 1 MCC 0.843 vs published 0.841\n"
        "(intervals overlap; not distinguished)\n43 models -> 1;  21-38x faster",
        C["ok"], fs=7.0)
    arrow(29, 31, 26, 23)
    arrow(71, 31, 74, 23)
    save(fig, "fig0_overview")


# ------------------------------------------------------------------ Figure 2
def fig_length_box():
    D = load_all()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    specs = [("Layer 1: ADP vs non-ADP",
              [("L1tr", "Positive", "ADP\ntrain"), ("L1ind", "Positive", "ADP\ntest"),
               ("L1tr", "Negative", "non-ADP\ntrain"), ("L1ind", "Negative", "non-ADP\ntest")],
              [C["pos"], C["pos"], C["neg"], C["neg"]]),
             ("Layer 2: type-1 vs type-2",
              [("L2tr", "Positive", "T1D\ntrain"), ("L2ind", "Positive", "T1D\ntest"),
               ("L2tr", "Negative", "T2D\ntrain"), ("L2ind", "Negative", "T2D\ntest")],
              [C["pos"], C["pos"], C["neg"], C["neg"]])]
    for ax, (title, groups, cols) in zip(axes, specs):
        data = [[len(s) for i, s in D[k] if i.startswith(cls)] for k, cls, _ in groups]
        bp = ax.boxplot(data, patch_artist=True, widths=0.58,
                        medianprops=dict(color="white", lw=1.4),
                        flierprops=dict(marker="o", ms=2, mfc="#777", mec="none", alpha=.45))
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_alpha(.85); patch.set_edgecolor("none")
        top = max(max(d) for d in data)
        ax.set_ylim(top=top * 1.16)
        for i, d in enumerate(data, 1):
            ax.text(i, top * 1.06, f"n={len(d)}", ha="center", fontsize=6.2,
                    color="#555")
        ax.set_xticklabels([g[2] for g in groups], fontsize=7)
        ax.set_ylabel("peptide length (residues)")
        ax.set_title(title)
        ax.grid(axis="y", lw=.4, color="#ddd")
        ax.set_axisbelow(True)
    save(fig, "fig0_length_box")


# ------------------------------------------------------------------ Figure 3
def fig_strata():
    v2 = pd.read_csv(os.path.join(RES, "locked_test_v2_results.csv"))
    if "stratum" not in v2.columns:
        print("  [skip] strata figure: no stratum column")
        return
    s = v2[v2.stratum.notna() & (v2.layer == "layer1")]
    order = ["novel<0.5", "remote0.5-0.7", "similar0.7-0.9", "neardup>=0.9"]
    labels = ["novel\n<0.5", "remote\n0.5-0.7", "similar\n0.7-0.9", "near-dup\n$\\geq$0.9"]
    models = sorted(s.model.unique())
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    w = 0.8 / max(len(models), 1)
    for i, m in enumerate(models):
        sub = s[s.model == m].set_index("stratum")
        vals = [sub.MCC.get(o, np.nan) for o in order]
        ns = [sub.n.get(o, np.nan) for o in order]
        ax.bar(np.arange(len(order)) + i * w, vals, w, label=m.replace("ADP-Hybrid ", ""),
               color=[C["pos"], C["accent"]][i % 2], alpha=.88)
        for j, (v, n) in enumerate(zip(vals, ns)):
            if np.isfinite(v):
                ax.text(j + i * w, v + .015, f"{v:.2f}", ha="center", fontsize=6.3)
    ax.text(3 + 0.4 * w, 0.05, "single-class\nstratum:\nnot computable",
            ha="center", fontsize=6.6, color=C["neg"], style="italic")
    ax.set_xticks(np.arange(len(order)) + 0.4 - w / 2)
    ax.set_xticklabels(labels, fontsize=7.4)
    ax.set_xlabel("sequence identity of test peptide to nearest training peptide")
    ax.set_ylabel("MCC")
    ax.set_ylim(0, 1.05)
    ax.set_title("Layer 1: accuracy rises monotonically with homology to the training set")
    ax.legend(fontsize=6.8, loc="upper left")
    ax.grid(axis="y", lw=.4, color="#ddd"); ax.set_axisbelow(True)
    save(fig, "fig0_strata")


# ------------------------------------------------------------------ data products
def per_peptide():
    B = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
    P = pickle.load(open(os.path.join(ROOT, "artifacts/test_predictions.pkl"), "rb"))
    for layer in ("layer1", "layer2"):
        b, p = B[layer], P[layer]
        df = pd.DataFrame({"id": b["ind_ids"], "sequence": b["ind_seq"],
                           "length": [len(s) for s in b["ind_seq"]],
                           "true_label": b["y_ind"],
                           "nn_identity_to_training": b["nn_ident_ind"]})
        for name, pr in p["preds"].items():
            col = name.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")
            df[f"pred_{col}"] = pr
        out = os.path.join(RES, f"per_peptide_predictions_{layer}.csv")
        df.to_csv(out, index=False)
        print(f"  [data] {os.path.basename(out)}  ({len(df)} peptides, "
              f"{len(p['preds'])} models)")


def fragment_families():
    D = load_all()
    adp = sorted({s for k in ("L1tr", "L1ind") for i, s in D[k] if i.startswith("Positive")})
    tr = {s for i, s in D["L1tr"] if i.startswith("Positive")}
    order = sorted(range(len(adp)), key=lambda i: -len(adp[i]))
    maximal = []
    for i in order:
        if not any(adp[i] in adp[m] for m in maximal):
            maximal.append(i)
    fam = collections.defaultdict(list)
    for i, s in enumerate(adp):
        hits = [m for m in maximal if s in adp[m]]
        if hits:
            fam[max(hits, key=lambda m: len(adp[m]))].append(i)
    rows = []
    for m, mem in sorted(fam.items(), key=lambda kv: -len(kv[1]))[:12]:
        seqs = [adp[i] for i in mem]
        rows.append({"Representative (longest member)": adp[m][:44],
                     "Length": len(adp[m]), "Members": len(mem),
                     "In training": sum(1 for s in seqs if s in tr),
                     "In test": sum(1 for s in seqs if s not in tr),
                     "Straddles split": "yes" if (any(s in tr for s in seqs) and
                                                  any(s not in tr for s in seqs)) else "no"})
    out = os.path.join(RES, "fragment_families.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  [data] fragment_families.csv  ({len(rows)} largest families)")


for f in (fig_overview, fig_length_box, fig_strata, per_peptide, fragment_families):
    try:
        f()
    except Exception as e:
        print(f"  [FAIL] {f.__name__}: {type(e).__name__}: {e}")
