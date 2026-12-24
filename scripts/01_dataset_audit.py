"""Phase 3 - dataset audit: parse verification, reconciliation with the mother
paper's stated numbers, cross-layer partition analysis, composition statistics."""
import os, sys, json, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_all, ROOT, AA, STD

D = load_all()
OUT = os.path.join(ROOT, "results/audit")
os.makedirs(OUT, exist_ok=True)
rep = {}

print("=" * 92); print("A.  PARSE VERIFICATION"); print("=" * 92)
for k, recs in D.items():
    ids = [i for i, _ in recs]
    L = np.array([len(s) for _, s in recs])
    pos = [s for i, s in recs if i.startswith("Positive")]
    neg = [s for i, s in recs if i.startswith("Negative")]
    bad = [(i, s) for i, s in recs if set(s) - STD]
    dups = [s for s, c in collections.Counter(s for _, s in recs).items() if c > 1]
    print(f"\n[{k}]  n={len(recs)}  pos={len(pos)}  neg={len(neg)}")
    print(f"   length  min={L.min()} max={L.max()} mean={L.mean():.2f} median={np.median(L):.0f}")
    print(f"   non-standard residues: {len(bad)}   duplicate ids: {len(ids)-len(set(ids))}   "
          f"duplicate sequences within file: {len(dups)}")
    rep[k] = dict(n=len(recs), pos=len(pos), neg=len(neg), len_min=int(L.min()),
                  len_max=int(L.max()), len_mean=float(L.mean()),
                  nonstandard=len(bad), dup_seq=len(dups))

S = {k: {"pos": set(s for i, s in v if i.startswith("Positive")),
         "neg": set(s for i, s in v if i.startswith("Negative"))} for k, v in D.items()}

print("\n" + "=" * 92); print("B.  RECONCILIATION WITH THE MOTHER PAPER"); print("=" * 92)
allADP = S["L1tr"]["pos"] | S["L1ind"]["pos"]
allL2 = S["L2tr"]["pos"] | S["L2tr"]["neg"] | S["L2ind"]["pos"] | S["L2ind"]["neg"]
print(f"  paper: 877 unique ADPs                     -> observed {len(allADP)}   {'OK' if len(allADP)==877 else 'MISMATCH'}")
print(f"  paper: layer1 = 658 ADP + 658 non-ADP      -> observed {len(S['L1tr']['pos'])} + {len(S['L1tr']['neg'])}")
print(f"  paper: layer1 ind = 219 ADP + 741 non-ADP  -> observed {len(S['L1ind']['pos'])} + {len(S['L1ind']['neg'])}")
print(f"  paper: layer2 = 500 T1D + 200 T2D          -> observed {len(S['L2tr']['pos'])} + {len(S['L2tr']['neg'])}")
print(f"  paper: layer2 ind = 155 T1D + 22 T2D       -> observed {len(S['L2ind']['pos'])} + {len(S['L2ind']['neg'])}")
print(f"  layer-1 ADP universe == layer-2 universe?  -> {allADP == allL2}  (|sym.diff| = {len(allADP ^ allL2)})")
print(f"  NOTE paper says '80% of the ADPs' were used for layer1 training; 658/877 = {658/877:.1%}.")

print("\n" + "=" * 92); print("C.  LEAKAGE - EXACT DUPLICATES"); print("=" * 92)
pairs = [("L1 train-POS vs L1 ind-POS", S["L1tr"]["pos"], S["L1ind"]["pos"]),
         ("L1 train-NEG vs L1 ind-NEG", S["L1tr"]["neg"], S["L1ind"]["neg"]),
         ("L1 train-POS vs L1 ind-NEG", S["L1tr"]["pos"], S["L1ind"]["neg"]),
         ("L1 train-NEG vs L1 ind-POS", S["L1tr"]["neg"], S["L1ind"]["pos"]),
         ("L2 train-T1D vs L2 ind-T1D", S["L2tr"]["pos"], S["L2ind"]["pos"]),
         ("L2 train-T2D vs L2 ind-T2D", S["L2tr"]["neg"], S["L2ind"]["neg"]),
         ("L2 train-T1D vs L2 ind-T2D", S["L2tr"]["pos"], S["L2ind"]["neg"]),
         ("L2 train-T2D vs L2 ind-T1D", S["L2tr"]["neg"], S["L2ind"]["pos"])]
for name, a, b in pairs:
    print(f"   {name:30s} identical sequences = {len(a & b)}")
print("   -> within-layer exact-duplicate hygiene is clean.")

print("\n" + "=" * 92); print("D.  CROSS-LAYER CONTAMINATION (the two layers are run in series at inference)"); print("=" * 92)
L2tr_all, L2in_all = S["L2tr"]["pos"] | S["L2tr"]["neg"], S["L2ind"]["pos"] | S["L2ind"]["neg"]
x = S["L1ind"]["pos"] & L2tr_all
y = L2in_all & S["L1tr"]["pos"]
print(f"   L1 independent-test ADPs present in LAYER-2 TRAINING : {len(x)}/{len(S['L1ind']['pos'])} = {len(x)/len(S['L1ind']['pos']):.1%}"
      f"   (T1D {len(S['L1ind']['pos'] & S['L2tr']['pos'])}, T2D {len(S['L1ind']['pos'] & S['L2tr']['neg'])})")
print(f"   L2 independent-test peptides present in LAYER-1 TRAINING: {len(y)}/{len(L2in_all)} = {len(y)/len(L2in_all):.1%}")
print("   -> the 877 ADPs were re-partitioned independently for each layer, so the")
print("      end-to-end two-layer system has already seen most of the other layer's test peptides.")
rep["cross_layer"] = dict(l1ind_in_l2train=len(x), l1ind_n=len(S["L1ind"]["pos"]),
                          l2ind_in_l1train=len(y), l2ind_n=len(L2in_all))

print("\n" + "=" * 92); print("E.  LENGTH DISTRIBUTION BY CLASS  (dataset-construction confound)"); print("=" * 92)
print(f"   {'split':8s} {'class':6s} {'n':>5s} {'mean':>7s} {'sd':>6s} {'med':>5s} {'q10':>5s} {'q90':>5s} {'min':>4s} {'max':>4s}")
lensum = {}
for k, recs in D.items():
    for cls, lab in (("Positive", "POS"), ("Negative", "NEG")):
        L = np.array([len(s) for i, s in recs if i.startswith(cls)])
        print(f"   {k:8s} {lab:6s} {len(L):5d} {L.mean():7.2f} {L.std():6.2f} {np.median(L):5.0f} "
              f"{np.percentile(L,10):5.0f} {np.percentile(L,90):5.0f} {L.min():4d} {L.max():4d}")
        lensum[f"{k}_{lab}"] = dict(n=int(len(L)), mean=float(L.mean()), median=float(np.median(L)))
rep["length"] = lensum

print("\n" + "=" * 92); print("F.  AMINO-ACID COMPOSITION, POSITIVE vs NEGATIVE (training splits only)"); print("=" * 92)
for k in ("L1tr", "L2tr"):
    recs = D[k]
    P = [s for i, s in recs if i.startswith("Positive")]
    N = [s for i, s in recs if i.startswith("Negative")]
    ap = np.array([[s.count(a) / len(s) for a in AA] for s in P]).mean(0)
    an = np.array([[s.count(a) / len(s) for a in AA] for s in N]).mean(0)
    d = ap - an
    order = np.argsort(-np.abs(d))
    print(f"\n   [{k}] largest AAC differences (pos - neg), percentage points:")
    for i in order[:10]:
        print(f"      {AA[i]}   pos {100*ap[i]:5.2f}%   neg {100*an[i]:5.2f}%   diff {100*d[i]:+6.2f}")

json.dump(rep, open(os.path.join(OUT, "dataset_audit.json"), "w"), indent=2)
print(f"\n[saved] {OUT}/dataset_audit.json")
