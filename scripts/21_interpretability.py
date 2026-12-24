"""Phases 16-17 - what did the model learn, and can it be checked biologically?

Runs AFTER the lock.  Methods:
  attention weights            which positions the pooling layer reads
  integrated gradients         attribution w.r.t. the pLM input representation
  occlusion                    change in probability when a residue is masked
  in-silico alanine scanning   change in probability under substitution
  motif enrichment             high-attribution k-mers, positive vs negative
  parent-protein projection    attributions mapped onto preproinsulin coordinates

Attention and attribution show correspondence, never causation.  Mutation results
are computational predictions, not experimental evidence.
"""
import os, sys, json, pickle, warnings, collections
import numpy as np
import torch
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, AA
import descriptors as ds
import models as M

SEED = 0
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
ESM = pickle.load(open(os.path.join(ROOT, "artifacts/esm_esm2_t33_650M_UR50D.pkl"), "rb"))
EDIM = ESM["dim"]
LOCK = json.load(open(os.path.join(ROOT, "artifacts/locked_config.json")))
OUT = os.path.join(ROOT, "results")

PREPROINSULIN = ("MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQ"
                 "VGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN")
REGIONS = [(1, 24, "signal peptide"), (25, 54, "B-chain"), (55, 89, "C-peptide"),
           (90, 110, "A-chain")]


def tensors(seqs):
    n = len(seqs)
    per = np.zeros((n, M.MAXLEN, EDIM), dtype=np.float32)
    msk = np.ones((n, M.MAXLEN), dtype=bool)
    for i, s in enumerate(seqs):
        r = ESM["per_res"][s].astype(np.float32)
        L = min(len(s), M.MAXLEN)
        per[i, :L] = r[:L]
        msk[i, :L] = False
    return torch.tensor(per), torch.tensor(msk)


report = {}
for layer in ("layer1", "layer2"):
    B = BENCH[layer]
    seqs, y = list(B["train_seq"]) + list(B["ind_seq"]), np.concatenate([B["y_train"], B["y_ind"]])
    split = ["train"] * len(B["train_seq"]) + ["test"] * len(B["ind_seq"])
    pc = ds.physchem(B["train_seq"])
    mu, sg = pc.mean(0), pc.std(0) + 1e-8
    pc_all = torch.tensor(((ds.physchem(seqs) - mu) / sg).astype(np.float32))
    per, msk = tensors(seqs)

    cfg = LOCK[layer].get("proposed_kwargs", {})
    model = M.Proposed(EDIM, n_phys=pc.shape[1], **cfg).to(DEV)
    model.load_state_dict(torch.load(os.path.join(ROOT, f"artifacts/final_{layer}.pt"),
                                     map_location=DEV))
    model.eval()
    print(f"\n{'='*112}\n{layer.upper()} interpretability  (n={len(seqs)})\n{'='*112}", flush=True)

    # ---------- forward pass: probabilities and attention ----------
    P, A = [], []
    with torch.no_grad():
        for i in range(0, len(seqs), 128):
            sl = slice(i, i + 128)
            lg, a = model(per[sl].to(DEV), msk[sl].to(DEV), pc_all[sl].to(DEV))
            P.append(torch.sigmoid(lg).cpu().numpy())
            A.append(a.cpu().numpy() if a is not None else np.zeros((lg.shape[0], M.MAXLEN)))
    P, A = np.concatenate(P), np.concatenate(A)

    # ---------- integrated gradients w.r.t. the pLM representation ----------
    def integrated_gradients(idx, steps=32):
        x = per[idx:idx + 1].to(DEV)
        m = msk[idx:idx + 1].to(DEV)
        e = pc_all[idx:idx + 1].to(DEV)
        base = torch.zeros_like(x)
        total = torch.zeros_like(x)
        for k in range(1, steps + 1):
            xi = (base + (k / steps) * (x - base)).clone().requires_grad_(True)
            lg, _ = model(xi, m, e)
            g, = torch.autograd.grad(lg.sum(), xi)
            total += g
        ig = ((x - base) * total / steps).squeeze(0).sum(-1).detach().cpu().numpy()
        return ig

    # ---------- occlusion ----------
    def occlusion(idx):
        s = seqs[idx]
        L = len(s)
        x = per[idx:idx + 1].repeat(L, 1, 1).clone()
        m = msk[idx:idx + 1].repeat(L, 1).clone()
        for j in range(L):
            x[j, j] = 0.0
        with torch.no_grad():
            lg, _ = model(x.to(DEV), m.to(DEV), pc_all[idx:idx + 1].repeat(L, 1).to(DEV))
            p = torch.sigmoid(lg).cpu().numpy()
        return P[idx] - p                       # positive = residue supported the call

    # ---------- alanine scanning (recomputes ESM per variant is too costly;
    #            substitution is done in pLM space by swapping in A's residue state) ----------
    ala_state = None
    for s in seqs:
        j = s.find("A")
        if j >= 0:
            ala_state = ESM["per_res"][s][j].astype(np.float32)
            break

    def alanine_scan(idx):
        s = seqs[idx]
        L = len(s)
        x = per[idx:idx + 1].repeat(L, 1, 1).clone()
        m = msk[idx:idx + 1].repeat(L, 1).clone()
        for j in range(L):
            x[j, j] = torch.tensor(ala_state)
        with torch.no_grad():
            lg, _ = model(x.to(DEV), m.to(DEV), pc_all[idx:idx + 1].repeat(L, 1).to(DEV))
            p = torch.sigmoid(lg).cpu().numpy()
        return P[idx] - p

    # ---------- residue-level attribution, aggregated over confident positives ----------
    conf_pos = [i for i in np.argsort(-P) if y[i] == 1][:60]
    conf_neg = [i for i in np.argsort(P) if y[i] == 0][:60]

    res_attr = collections.defaultdict(list)
    pos_attr_by_seq = {}
    for i in conf_pos:
        ig = integrated_gradients(i)
        s = seqs[i]
        pos_attr_by_seq[i] = ig[:len(s)]
        for j, c in enumerate(s):
            res_attr[c].append(float(ig[j]))
    rank = sorted(((c, float(np.mean(v)), len(v)) for c, v in res_attr.items()),
                  key=lambda t: -t[1])
    print("\n  residue-level integrated-gradient attribution, averaged over the 60 "
          "highest-confidence positives")
    print(f"    {'residue':>8s} {'mean attr':>11s} {'n':>6s}")
    for c, v, n_ in rank[:8]:
        print(f"    {c:>8s} {v:11.4f} {n_:6d}")
    print("    ...")
    for c, v, n_ in rank[-4:]:
        print(f"    {c:>8s} {v:11.4f} {n_:6d}")

    # ---------- motif enrichment from high-attention windows ----------
    kmer_pos, kmer_neg = collections.Counter(), collections.Counter()
    for grp, cnt in ((conf_pos, kmer_pos), (conf_neg, kmer_neg)):
        for i in grp:
            s = seqs[i]
            a = A[i][:len(s)]
            if a.sum() == 0:
                continue
            top = np.argsort(-a)[:max(1, len(s) // 4)]
            for j in top:
                lo, hi = max(0, j - 1), min(len(s), j + 2)
                if hi - lo == 3:
                    cnt[s[lo:hi]] += 1
    enrich = []
    for k, c in kmer_pos.items():
        if c >= 3:
            enrich.append((k, c, kmer_neg.get(k, 0), (c + 1) / (kmer_neg.get(k, 0) + 1)))
    enrich.sort(key=lambda t: -t[3])
    print("\n  3-mers most enriched under high attention in positives vs negatives")
    print(f"    {'motif':>7s} {'pos':>5s} {'neg':>5s} {'ratio':>7s} {'in preproinsulin':>18s}")
    for k, cp, cn, r in enrich[:12]:
        print(f"    {k:>7s} {cp:5d} {cn:5d} {r:7.2f} {str(k in PREPROINSULIN):>18s}")

    # ---------- projection onto preproinsulin ----------
    frag = [(i, seqs[i]) for i in conf_pos if seqs[i] in PREPROINSULIN]
    cov = np.zeros(len(PREPROINSULIN))
    hit = np.zeros(len(PREPROINSULIN))
    for i, s in frag:
        st = PREPROINSULIN.find(s)
        ig = pos_attr_by_seq[i]
        if ig.std() > 0:
            z = (ig - ig.mean()) / ig.std()
        else:
            z = ig
        cov[st:st + len(s)] += 1
        hit[st:st + len(s)] += z
    print(f"\n  attribution projected onto human preproinsulin "
          f"({len(frag)} of the 60 confident positives are its fragments)")
    if len(frag):
        with np.errstate(invalid="ignore", divide="ignore"):
            prof = np.where(cov > 0, hit / np.maximum(cov, 1), np.nan)
        print(f"    {'region':<18s} {'residues':>10s} {'covered':>8s} {'mean z-attr':>12s}")
        for a_, b_, nm in REGIONS:
            seg = prof[a_ - 1:b_]
            c = cov[a_ - 1:b_]
            if np.isfinite(seg).any():
                print(f"    {nm:<18s} {f'{a_}-{b_}':>10s} {int((c>0).sum()):8d} "
                      f"{np.nanmean(seg):12.3f}")
        np.save(os.path.join(ROOT, f"artifacts/preproinsulin_profile_{layer}.npy"), prof)

    # ---------- in-silico perturbation on a handful of exemplars ----------
    print("\n  in-silico perturbation (computational evidence only, not experimental)")
    ex = conf_pos[:3]
    for i in ex:
        s = seqs[i]
        occ = occlusion(i).ravel()[:len(s)]
        ala = alanine_scan(i).ravel()[:len(s)]
        j = int(np.argmax(occ))
        print(f"    {s[:34]:<34s} p={P[i]:.3f}  most load-bearing residue "
              f"{s[j]}{j+1} (occlusion dP {occ[j]:+.3f}, Ala-substitution dP {ala[j]:+.3f})")

    report[layer] = dict(
        residue_attribution={c: v for c, v, _ in rank},
        motifs=[dict(motif=k, pos=cp, neg=cn, ratio=r, in_preproinsulin=k in PREPROINSULIN)
                for k, cp, cn, r in enrich[:25]],
        n_preproinsulin_fragments_in_top60=len(frag))

json.dump(report, open(os.path.join(OUT, "interpretability.json"), "w"), indent=2)
print(f"\n[saved] results/interpretability.json")
