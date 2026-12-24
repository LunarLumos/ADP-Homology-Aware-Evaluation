"""Phase 4 (final) - data-driven provenance of the 877 ADPs.

The earlier analysis tested a hand-picked list of candidate parent proteins.
This one makes no such assumption: it derives the fragment structure directly
from the data by finding maximal sequences (those contained in no other) and
measuring how much of the dataset they cover, then checks the largest families
against UniProt.

Reference sequences verified against UniProt on 2026-09-01:
  P01308 human insulin (preproinsulin), 110 aa -- exact match confirmed,
  feature table: signal 1-24, B chain 25-54, A chain 90-110 (C-peptide 55-89).
"""
import os, sys, json, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_all, ROOT

OUT = os.path.join(ROOT, "results/audit")
D = load_all()
P01308 = ("MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQ"
          "VGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN")
REGIONS = [(1, 24, "signal peptide"), (25, 54, "B chain"),
           (55, 89, "C-peptide"), (90, 110, "A chain")]

adp = sorted({s for k in ("L1tr", "L1ind") for i, s in D[k] if i.startswith("Positive")})
neg = sorted({s for k in ("L1tr", "L1ind") for i, s in D[k] if i.startswith("Negative")})
print(f"ADP universe: {len(adp)}   non-ADP universe: {len(neg)}")


def fragment_families(seqs):
    """Group sequences by substring containment; a family's 'parent' is a
    maximal sequence (contained in no other sequence in the set)."""
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    maximal = []
    for i in order:
        s = seqs[i]
        if not any(s in seqs[m] for m in maximal):
            maximal.append(i)
    fam = collections.defaultdict(list)
    orphan = []
    for i, s in enumerate(seqs):
        hits = [m for m in maximal if s in seqs[m]]
        if hits:
            fam[max(hits, key=lambda m: len(seqs[m]))].append(i)
        else:
            orphan.append(i)
    return maximal, fam, orphan


print("\n" + "=" * 104)
print("A.  FRAGMENT-FAMILY STRUCTURE (substring containment only -- no alignment, no database)")
print("=" * 104)
for tag, seqs in (("ADP (positives)", adp), ("non-ADP (negatives)", neg)):
    maximal, fam, orphan = fragment_families(seqs)
    sizes = sorted((len(v) for v in fam.values()), reverse=True)
    covered = sum(s for s in sizes if s > 1)
    print(f"\n  {tag}: n={len(seqs)}")
    print(f"    maximal sequences (parents): {len(maximal)}")
    print(f"    families with >1 member: {sum(1 for s in sizes if s > 1)}")
    print(f"    sequences that are a proper fragment of another: "
          f"{covered - sum(1 for s in sizes if s > 1)} "
          f"({100*(covered - sum(1 for s in sizes if s>1))/len(seqs):.1f}%)")
    print(f"    largest family sizes: {sizes[:10]}")
    if tag.startswith("ADP"):
        big = sorted(fam.items(), key=lambda kv: -len(kv[1]))[:8]
        print(f"\n    {'members':>8s}  {'parent sequence':<58s} {'in P01308':>10s}")
        for m, members in big:
            p = seqs[m]
            print(f"    {len(members):8d}  {p[:56]:<58s} {str(p in P01308):>10s}")
        adp_fam = fam

print("\n" + "=" * 104)
print("B.  COVERAGE BY HUMAN PREPROINSULIN (UniProt P01308, verified)")
print("=" * 104)
sub = [s for s in adp if s in P01308]
print(f"  exact substrings of P01308: {len(sub)}/{len(adp)} = {100*len(sub)/len(adp):.1f}%")
cov = np.zeros(len(P01308), dtype=int)
for s in sub:
    st = P01308.find(s)
    cov[st:st + len(s)] += 1
print(f"  residues of P01308 covered by at least one ADP: {(cov>0).sum()}/{len(P01308)} "
      f"({100*(cov>0).sum()/len(P01308):.0f}%)   max depth {cov.max()}x")
print(f"\n  {'region':<16s} {'span':>8s} {'covered':>9s} {'mean depth':>11s} {'ADP fragments':>14s}")
for a, b, nm in REGIONS:
    seg = cov[a - 1:b]
    n_frag = sum(1 for s in sub if a - 1 <= P01308.find(s) < b)
    print(f"  {nm:<16s} {f'{a}-{b}':>8s} {f'{(seg>0).sum()}/{len(seg)}':>9s} "
          f"{seg.mean():11.1f} {n_frag:14d}")

print("\n" + "=" * 104)
print("C.  THE SAME ANALYSIS SPLIT BY TRAIN / TEST  (why the split leaks)")
print("=" * 104)
tr = {s for i, s in D["L1tr"] if i.startswith("Positive")}
te = {s for i, s in D["L1ind"] if i.startswith("Positive")}
both = 0
for m, members in sorted(adp_fam.items(), key=lambda kv: -len(kv[1])):
    ss = [adp[i] for i in members]
    if any(s in tr for s in ss) and any(s in te for s in ss):
        both += 1
tot_fam = sum(1 for v in adp_fam.values() if len(v) > 1)
print(f"  multi-member ADP families: {tot_fam}")
print(f"  families whose members appear in BOTH the training and the independent set: {both}")
print(f"  -> {100*both/max(tot_fam,1):.0f}% of fragment families straddle the split.")
print(f"  For a peptide benchmark this is the exact situation redundancy reduction exists")
print(f"  to prevent, and the mother paper states it deliberately did not apply CD-HIT to")
print(f"  the positive class.")

json.dump(dict(adp_n=len(adp), p01308_substrings=len(sub),
               p01308_residue_coverage=int((cov > 0).sum()),
               families_straddling_split=both, multi_member_families=tot_fam),
          open(os.path.join(OUT, "provenance_v2.json"), "w"), indent=2)
print(f"\n[saved] results/audit/provenance_v2.json")
