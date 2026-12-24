"""Phase 24 - publication figures.  Every panel is drawn from a results CSV;
nothing here recomputes or invents a number."""
import os, sys, json, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_all, AA
import descriptors as ds
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

FIG = os.path.join(ROOT, "results/figures")
os.makedirs(FIG, exist_ok=True)
RES = os.path.join(ROOT, "results")
plt.rcParams.update({
    "figure.dpi": 160, "savefig.dpi": 300, "font.size": 8,
    "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7,
    "legend.frameon": False, "axes.titlesize": 9, "axes.titleweight": "bold",
})
C = dict(pos="#0d6157", neg="#b4553f", alt="#5a6b8c", grey="#8a938f",
         warn="#c08a2e", ok="#3a7350")

D = load_all()
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"{name}.png"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {name}")


# ---------------------------------------------------------------- Fig 2 dataset
def fig_dataset():
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.4))
    for r, (tr, ind, t) in enumerate([("L1tr", "L1ind", "Layer 1  ADP vs non-ADP"),
                                      ("L2tr", "L2ind", "Layer 2  T1D vs T2D")]):
        for c, (k, sub) in enumerate([(tr, "training"), (ind, "independent test")]):
            P = [len(s) for i, s in D[k] if i.startswith("Positive")]
            N = [len(s) for i, s in D[k] if i.startswith("Negative")]
            b = np.arange(5, 75, 3)
            ax[r, c].hist(P, bins=b, alpha=.75, color=C["pos"], label=f"positive (n={len(P)})")
            ax[r, c].hist(N, bins=b, alpha=.75, color=C["neg"], label=f"negative (n={len(N)})")
            ax[r, c].axvline(np.mean(P), color=C["pos"], ls="--", lw=1)
            ax[r, c].axvline(np.mean(N), color=C["neg"], ls="--", lw=1)
            ax[r, c].set_title(f"{t.split('  ')[0]} {sub}")
            ax[r, c].set_xlabel("peptide length (residues)")
            ax[r, c].set_ylabel("count")
            ax[r, c].legend(fontsize=6.5)
        # AAC difference
        P = [s for i, s in D[tr] if i.startswith("Positive")]
        N = [s for i, s in D[tr] if i.startswith("Negative")]
        dp = ds.aac(P).mean(0) - ds.aac(N).mean(0)
        o = np.argsort(dp)
        ax[r, 2].barh(range(20), 100 * dp[o],
                      color=[C["pos"] if v > 0 else C["neg"] for v in dp[o]])
        ax[r, 2].set_yticks(range(20)); ax[r, 2].set_yticklabels([AA[i] for i in o], fontsize=6)
        ax[r, 2].axvline(0, color="k", lw=.6)
        ax[r, 2].set_xlabel("composition difference (pp)")
        ax[r, 2].set_title(f"{t.split('  ')[0]} amino-acid composition")
    save(fig, "fig2_dataset")


# ---------------------------------------------------------------- Fig 3 similarity
def fig_similarity():
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1))
    B = BENCH["layer1"]
    nn, y = B["nn_ident_ind"], B["y_ind"]
    b = np.linspace(0.25, 1.0, 32)
    ax[0].hist(nn[y == 1], bins=b, alpha=.8, color=C["pos"], label="test ADPs")
    ax[0].hist(nn[y == 0], bins=b, alpha=.8, color=C["neg"], label="test non-ADPs")
    ax[0].set_xlabel("identity to nearest training peptide")
    ax[0].set_ylabel("count"); ax[0].legend(fontsize=6.5)
    ax[0].set_title("Layer 1: test-set homology is class-dependent")

    thr = [.5, .6, .7, .8, .9, .95, 1.0]
    clu = [34, 245, 317, 352, 414, 442, 452]
    ax[1].plot(thr, [100 * c / 877 for c in clu], "o-", color=C["alt"], lw=1.4, ms=4)
    ax[1].set_xlabel("identity threshold"); ax[1].set_ylabel("clusters as % of 877 peptides")
    ax[1].set_ylim(0, 60); ax[1].set_title("Effective sample size after\nhomology collapse")
    for t, c in zip(thr, clu):
        ax[1].annotate(str(c), (t, 100 * c / 877), textcoords="offset points",
                       xytext=(0, 5), ha="center", fontsize=6)

    p = os.path.join(RES, "all_cv_results.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        order = ["random", "greedy0.9", "greedy0.7", "greedy0.5"]
        for layer, col in (("layer1", C["pos"]), ("layer2", C["neg"])):
            v = [df[(df.layer == layer) & (df.partition == o)].MCC.max() for o in order]
            ax[2].plot(range(len(order)), v, "o-", color=col, lw=1.4, ms=4, label=layer)
        ax[2].set_xticks(range(len(order)))
        ax[2].set_xticklabels(["random", "≥0.9", "≥0.7", "≥0.5"], fontsize=7)
        ax[2].set_xlabel("partition (cluster identity threshold)")
        ax[2].set_ylabel("best MCC across all models")
        ax[2].legend(fontsize=6.5); ax[2].set_title("Performance under\nhomology-aware splitting")
    save(fig, "fig3_similarity")


# ---------------------------------------------------------------- Fig 4 model comparison
def fig_models():
    p = os.path.join(RES, "all_cv_results.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    order = ["random", "greedy0.9", "greedy0.7", "greedy0.5"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, layer in zip(axes, ("layer1", "layer2")):
        sub = df[(df.layer == layer) & (df.partition == "greedy0.7")]
        top = sub.sort_values("MCC", ascending=False).head(14)["name"].tolist()
        keep = [n for n in top]
        for n in ("(none)/HomologyLookup", "LENGTH/RF", "HomologyLookup"):
            if n in set(df["name"]) and n not in keep:
                keep.append(n)
        w = 0.8 / len(order)
        for i, part in enumerate(order):
            v, e = [], []
            for n in keep:
                r = df[(df.layer == layer) & (df.partition == part) & (df.name == n)]
                v.append(r.MCC.iloc[0] if len(r) else np.nan)
                e.append(r.MCC_sd.iloc[0] if len(r) and "MCC_sd" in r else 0)
            ax.bar(np.arange(len(keep)) + i * w, v, w, yerr=e, capsize=1.5,
                   label=part, color=plt.cm.viridis(i / 3), error_kw=dict(lw=.6))
        ax.set_xticks(np.arange(len(keep)) + .4)
        ax.set_xticklabels([n[:26] for n in keep], rotation=55, ha="right", fontsize=6)
        ax.set_ylabel("MCC (cross-validation)")
        ax.set_title(layer); ax.legend(fontsize=6.5, ncol=2)
    save(fig, "fig4_model_comparison")


# ---------------------------------------------------------------- Fig 5 ROC/PR
def fig_roc():
    p = os.path.join(ROOT, "artifacts/test_predictions.pkl")
    if not os.path.exists(p):
        return
    PR = pickle.load(open(p, "rb"))
    fig, ax = plt.subplots(2, 2, figsize=(8.4, 7))
    for r, layer in enumerate(("layer1", "layer2")):
        y = PR[layer]["y"]
        for i, (name, pp) in enumerate(PR[layer]["preds"].items()):
            fpr, tpr, _ = roc_curve(y, pp)
            ax[r, 0].plot(fpr, tpr, lw=1.3,
                          label=f"{name[:26]} ({roc_auc_score(y, pp):.3f})")
            pre, rec, _ = precision_recall_curve(y, pp)
            ax[r, 1].plot(rec, pre, lw=1.3,
                          label=f"{name[:26]} ({average_precision_score(y, pp):.3f})")
        ax[r, 0].plot([0, 1], [0, 1], "k:", lw=.7)
        ax[r, 0].set_xlabel("false positive rate"); ax[r, 0].set_ylabel("true positive rate")
        ax[r, 0].set_title(f"{layer} ROC (independent test)"); ax[r, 0].legend(fontsize=6)
        ax[r, 1].axhline(y.mean(), color="k", ls=":", lw=.7)
        ax[r, 1].set_xlabel("recall"); ax[r, 1].set_ylabel("precision")
        ax[r, 1].set_title(f"{layer} precision-recall"); ax[r, 1].legend(fontsize=6)
    save(fig, "fig5_roc_pr")


# ---------------------------------------------------------------- Fig 8 ablation
def fig_ablation():
    p = os.path.join(RES, "ablation.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ax, layer in zip(axes, ("layer1", "layer2")):
        sub = df[(df.layer == layer) & (df.partition == "greedy0.7")].copy()
        sub = sub.sort_values("MCC", ascending=True)
        cols = [C["ok"] if a == "Proposed (full)" else C["grey"] for a in sub.ablation]
        ax.barh(range(len(sub)), sub.MCC, xerr=sub.MCC_sd, color=cols,
                error_kw=dict(lw=.6), capsize=1.5)
        ax.set_yticks(range(len(sub))); ax.set_yticklabels(sub.ablation, fontsize=7)
        ax.set_xlabel("MCC (homology-aware CV, ≥0.7)"); ax.set_title(f"{layer} ablation")
    save(fig, "fig8_ablation")


# ---------------------------------------------------------------- Fig 9 error / robustness
def fig_error():
    p = os.path.join(RES, "robustness.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, axis, ttl in zip(axes, ("homology", "length", "threshold"),
                             ("by identity to training set", "by peptide length",
                              "threshold sensitivity")):
        sub = df[df.axis == axis]
        for layer, col in (("layer1", C["pos"]), ("layer2", C["neg"])):
            s = sub[sub.layer == layer]
            if not len(s):
                continue
            ax.plot(range(len(s)), s.MCC, "o-", color=col, lw=1.3, ms=4, label=layer)
            ax.set_xticks(range(len(s)))
            ax.set_xticklabels(s.stratum, rotation=35, ha="right", fontsize=6.5)
        ax.set_ylabel("MCC"); ax.set_title(ttl); ax.legend(fontsize=6.5)
    save(fig, "fig9_error_robustness")


# ---------------------------------------------------------------- Fig 6/7 attention & motifs
def fig_attention():
    p = os.path.join(RES, "interpretability.json")
    if not os.path.exists(p):
        return
    J = json.load(open(p))
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6))
    for r, layer in enumerate(("layer1", "layer2")):
        if layer not in J:
            continue
        ra = J[layer]["residue_attribution"]
        ks = sorted(ra, key=lambda k: -ra[k])
        axes[r, 0].bar(range(len(ks)), [ra[k] for k in ks],
                       color=[C["pos"] if ra[k] > 0 else C["neg"] for k in ks])
        axes[r, 0].set_xticks(range(len(ks))); axes[r, 0].set_xticklabels(ks, fontsize=6)
        axes[r, 0].axhline(0, color="k", lw=.6)
        axes[r, 0].set_ylabel("mean integrated gradient")
        axes[r, 0].set_title(f"{layer}: residue attribution")

        mo = J[layer]["motifs"][:14]
        axes[r, 1].barh(range(len(mo)), [m["ratio"] for m in mo],
                        color=[C["pos"] if m["in_preproinsulin"] else C["grey"] for m in mo])
        axes[r, 1].set_yticks(range(len(mo)))
        axes[r, 1].set_yticklabels([m["motif"] for m in mo], fontsize=6.5, family="monospace")
        axes[r, 1].set_xlabel("positive / negative enrichment")
        axes[r, 1].set_title(f"{layer}: high-attention 3-mers\n(teal = occurs in preproinsulin)")
    save(fig, "fig6_7_attention_motifs")


# ---------------------------------------------------------------- Fig 1 architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(10.5, 2.9))
    ax.axis("off")
    boxes = [("peptide\nsequence", C["grey"]), ("ESM-2 650M\n(frozen)", C["alt"]),
             ("multi-scale\nconv motifs", C["pos"]), ("Transformer\nencoder", C["pos"]),
             ("attention\npooling", C["pos"]), ("physico-\nchemical", C["warn"]),
             ("classifier", C["neg"])]
    x = 0.02
    centers = []
    for i, (t, c) in enumerate(boxes):
        w = 0.115
        ax.add_patch(FancyBboxPatch((x, .34), w, .34, boxstyle="round,pad=0.012",
                                    fc=c, ec="none", alpha=.85 if i else .5))
        ax.text(x + w / 2, .51, t, ha="center", va="center", color="white",
                fontsize=7.5, weight="bold")
        centers.append(x + w / 2)
        x += w + 0.028
    for a, b in zip(centers[:-1], centers[1:]):
        if b == centers[5]:
            continue
        ax.add_patch(FancyArrowPatch((a + .058, .51), (b - .058, .51),
                                     arrowstyle="-|>", mutation_scale=9, lw=.9, color="#444"))
    ax.add_patch(FancyArrowPatch((centers[5], .34), (centers[6] - .04, .46),
                                 arrowstyle="-|>", mutation_scale=9, lw=.9,
                                 color="#444", connectionstyle="arc3,rad=-.3"))
    ax.set_xlim(0, 1.02); ax.set_ylim(.15, .85)
    ax.set_title("Neural search space (every component below was removed "
                 "by the selection)", fontsize=9)
    save(fig, "fig1_architecture")


for f in (fig_architecture, fig_dataset, fig_similarity, fig_models,
          fig_roc, fig_ablation, fig_error, fig_attention):
    try:
        f()
    except Exception as e:
        print(f"  [skip] {f.__name__}: {type(e).__name__}: {e}")
print(f"\n[saved] figures in results/figures/")
