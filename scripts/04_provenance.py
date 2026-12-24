"""Phase 4 (cont.) - where do the 877 'unique' ADPs actually come from?

The nearest-neighbour audit showed that >50% of independent-test ADPs have a
100%-identity match in the training set under the shorter-sequence denominator.
That is the signature of a set built by tiling overlapping fragments of a small
number of parent proteins. This script tests that hypothesis directly.

Reference sequences are hard-coded from UniProt and must be re-verified before
any of these numbers enter a manuscript (see REQUIRES VERIFICATION below).
"""
import os, sys, json, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_all, ROOT

OUT = os.path.join(ROOT, "results/audit")
D = load_all()

# ---- REQUIRES VERIFICATION: check each against its UniProt entry before publishing ----
PARENTS = {
    "human preproinsulin (P01308)":
        "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQ"
        "VGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN",
    "human glucagon (P01275, 33-61)":
        "HSQGTFTSDYSKYLDSRRAQDFVQWLMNT",
    "human GLP-1(7-37) (P01275)":
        "HAEGTFTSDVSSYLEGQAAKEFIAWLVKGRG",
    "human GLP-2 (P01275)":
        "HADGSFSDEMNTILDNLAARDFINWLIQTKITD",
    "exendin-4 (P26349)":
        "HGEGTFTSDLSKQMEEEAVRLFIEWLKNGGPSSGAPPPS",
    "human IAPP / amylin (P10997, 34-70)":
        "KCNTATCATQRLANFLVHSSNNFGAILSSTNVGSNTY",
    "human GIP (P09681, 52-93)":
        "YAEGTFISDYSIAMDKIHQQDFVNWLLAQKGKKNDWKHNITQ",
}

pos = {"L1tr": [(i, s) for i, s in D["L1tr"] if i.startswith("Positive")],
       "L1ind": [(i, s) for i, s in D["L1ind"] if i.startswith("Positive")]}
neg = {"L1tr": [(i, s) for i, s in D["L1tr"] if i.startswith("Negative")],
       "L1ind": [(i, s) for i, s in D["L1ind"] if i.startswith("Negative")]}
all_adp = [s for k in pos for _, s in pos[k]]

print("=" * 104)
print("A.  ARE THE ADPs FRAGMENTS OF A HANDFUL OF PARENT PROTEINS?")
print("=" * 104)
hit = {}
covered = set()
for name, parent in PARENTS.items():
    m = [s for s in all_adp if s in parent]
    hit[name] = len(m)
    covered |= set(m)
    print(f"   {name:36s} exact substrings among the 877 ADPs: {len(m):4d}  ({100*len(m)/877:5.1f}%)")
print(f"\n   union of these {len(PARENTS)} parents: {len(covered)}/877 = {100*len(covered)/877:.1f}% of the ADP set")
print("   (exact substring containment only; homologues/variants of these parents are NOT counted)")

print("\n" + "=" * 104)
print("B.  FRAGMENT-OF-A-TRAINING-PEPTIDE LEAKAGE  (independent test -> training)")
print("=" * 104)
tr_pos = [s for _, s in pos["L1tr"]]
ind_pos = [s for _, s in pos["L1ind"]]
tr_neg = [s for _, s in neg["L1tr"]]
ind_neg = [s for _, s in neg["L1ind"]]


def containment(query, ref):
    """fraction of query sequences that are a substring of, or contain, some ref sequence"""
    n = 0
    for q in query:
        if any((q in r) or (r in q) for r in ref):
            n += 1
    return n


cp = containment(ind_pos, tr_pos)
cn = containment(ind_neg, tr_neg)
print(f"   independent-test ADPs that are a substring of (or contain) a TRAINING ADP:")
print(f"      {cp}/{len(ind_pos)} = {100*cp/len(ind_pos):.1f}%")
print(f"   independent-test non-ADPs that are a substring of (or contain) a TRAINING non-ADP:")
print(f"      {cn}/{len(ind_neg)} = {100*cn/len(ind_neg):.1f}%")
print("   -> the positive and negative halves of the 'independent' set are not comparably independent.")

# layer 2
l2 = {k: {"pos": [s for i, s in D[k] if i.startswith("Positive")],
          "neg": [s for i, s in D[k] if i.startswith("Negative")]} for k in ("L2tr", "L2ind")}
c1 = containment(l2["L2ind"]["pos"], l2["L2tr"]["pos"])
c2 = containment(l2["L2ind"]["neg"], l2["L2tr"]["neg"])
print(f"\n   layer2 independent T1D that are fragments of a training T1D: {c1}/{len(l2['L2ind']['pos'])}"
      f" = {100*c1/len(l2['L2ind']['pos']):.1f}%")
print(f"   layer2 independent T2D that are fragments of a training T2D: {c2}/{len(l2['L2ind']['neg'])}"
      f" = {100*c2/len(l2['L2ind']['neg']):.1f}%")

print("\n" + "=" * 104)
print("C.  T1D vs T2D - WHAT ACTUALLY SEPARATES THEM?")
print("=" * 104)
t1 = l2["L2tr"]["pos"]
t2 = l2["L2tr"]["neg"]
print(f"   T1D n={len(t1)} mean len {np.mean([len(s) for s in t1]):.1f}"
      f" | T2D n={len(t2)} mean len {np.mean([len(s) for s in t2]):.1f}")
pro1 = np.mean([s.count('P') / len(s) for s in t1])
pro2 = np.mean([s.count('P') / len(s) for s in t2])
print(f"   proline content   T1D {100*pro1:.2f}%   T2D {100*pro2:.2f}%   (ratio {pro2/pro1:.1f}x)")
ins1 = sum(1 for s in t1 if s in PARENTS["human preproinsulin (P01308)"])
ins2 = sum(1 for s in t2 if s in PARENTS["human preproinsulin (P01308)"])
print(f"   preproinsulin fragments   T1D {ins1}/{len(t1)} = {100*ins1/len(t1):.1f}%"
      f"   T2D {ins2}/{len(t2)} = {100*ins2/len(t2):.1f}%")
print("   -> the T1D class is largely insulin-derived; the T2D class is largely short")
print("      proline-rich peptides (the signature of food-derived DPP-IV inhibitors).")
print("      Layer 2 is therefore closer to a peptide-provenance classifier than to a")
print("      mechanism-of-action classifier.  REQUIRES VERIFICATION against BioDADPep annotations.")

json.dump(dict(parent_hits=hit, union_covered=len(covered),
               ind_pos_fragment_of_train=cp, ind_pos_n=len(ind_pos),
               ind_neg_fragment_of_train=cn, ind_neg_n=len(ind_neg),
               l2_ind_t1d_frag=c1, l2_ind_t2d_frag=c2,
               proline_t1d=float(pro1), proline_t2d=float(pro2)),
          open(os.path.join(OUT, "provenance.json"), "w"), indent=2)
print(f"\n[saved] {OUT}/provenance.json")
