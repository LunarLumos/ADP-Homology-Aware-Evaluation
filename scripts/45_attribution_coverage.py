"""Extend precursor attribution beyond exact substring containment.

Concern addressed: exact substring matching attributes only
24.9% of the ADP set, the attributed subset is not a random sample, and it cannot
be verified that the unattributed remainder behaves the same way. The manuscript
states 24.9% as a LOWER BOUND but does not quantify how much is missed.

This script answers the answerable part: how does attribution coverage grow as
the matching criterion is relaxed from exact containment to local alignment, and
does the label-precursor coincidence survive at each level?

Method. For each ADP and each candidate precursor, compute the best local
(Smith-Waterman) alignment. Attribution requires BOTH
    identity  >= tau   (over the aligned region)
    coverage  >= 0.8   (fraction of the peptide inside the alignment)
Coverage is required so that a short chance match inside a long protein does not
count. The nine negative-control proteins are carried through every threshold, so
specificity is measurable rather than assumed: if controls start absorbing
peptides, the criterion has become too permissive and the curve is reported only
up to that point.

TEST-SET DISCIPLINE: reads the peptide sequences and the precursor panel only.
No model is fitted; no independent-file predictions are produced or consulted.
"""
import os, sys, json, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_all
from Bio import Align

# the verified panel: five precursors cached from UniProt (lengths checked
# against main-text Table 2) and the nine negative controls, both imported from
# script 46 so the two analyses cannot drift apart
import json, importlib.util
_spec = importlib.util.spec_from_file_location("p46", os.path.join(ROOT, "scripts/46_parent_attribution.py"))
_seqs = json.load(open(os.path.join(ROOT, "artifacts/precursor_sequences.json")))
_src = open(os.path.join(ROOT, "scripts/46_parent_attribution.py")).read()
_ns = {}
exec(_src[_src.index("CONTROLS = {"):_src.index("D = load_all()")], _ns)
NAMES = {"P01308": "insulin", "P02666": "beta-casein", "P02754": "beta-lactoglobulin",
         "P02662": "alpha-S1-casein", "P10997": "amylin"}
TARGETS = {NAMES[a]: s for a, s in _seqs.items()}
CONTROLS = _ns["CONTROLS"]

aln = Align.PairwiseAligner(mode="local", match_score=1, mismatch_score=-1,
                            open_gap_score=-3, extend_gap_score=-1)

D = load_all()
adps = sorted({s for k in ("L1tr", "L1ind") for i, s in D[k] if i.startswith("Positive")})
lab = {}
for k in ("L2tr", "L2ind"):
    for i, s in D[k]:
        lab[s] = 1 if i.startswith("Positive") else 2

print(f"  {len(adps)} unique ADPs | {len(TARGETS)} candidate precursors | {len(CONTROLS)} negative controls")


def best_hit(pep, panel):
    """Return (name, identity_over_aligned, coverage_of_peptide) for the best hit."""
    best = (None, 0.0, 0.0)
    for name, prot in panel.items():
        try:
            a = aln.align(prot, pep)[0]
        except Exception:
            continue
        # aligned blocks on the peptide side give both identity and coverage
        tb, qb = a.aligned
        n_id = 0; n_al = 0
        for (ts, te), (qs, qe) in zip(tb, qb):
            seg_t, seg_q = prot[ts:te], pep[qs:qe]
            n_id += sum(1 for x, y in zip(seg_t, seg_q) if x == y)
            n_al += (te - ts)
        if n_al == 0:
            continue
        idn = n_id / n_al
        cov = sum(qe - qs for (_, _), (qs, qe) in zip(tb, qb)) / len(pep)
        if idn * cov > best[1] * best[2]:
            best = (name, idn, cov)
    return best

print("  computing best alignment per peptide against both panels ...", flush=True)
hits_t = {p: best_hit(p, TARGETS) for p in adps}
hits_c = {p: best_hit(p, CONTROLS) for p in adps}
print("  done", flush=True)

MINCOV = 0.8
rows = []
for tau in (1.00, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60):
    att = {p: h for p, h in hits_t.items() if h[1] >= tau and h[2] >= MINCOV}
    ctl = sum(1 for p, h in hits_c.items() if h[1] >= tau and h[2] >= MINCOV)
    lab_att = [(p, h[0]) for p, h in att.items() if p in lab]
    # does precursor identity still determine the layer-2 label?
    ins = [p for p, nm in lab_att if "insulin" in nm.lower() and "amylin" not in nm.lower()]
    milk = [p for p, nm in lab_att if any(w in nm.lower() for w in ("casein", "lactoglobulin"))]
    ins_t1 = sum(1 for p in ins if lab[p] == 1); milk_t2 = sum(1 for p in milk if lab[p] == 2)
    rows.append(dict(identity_threshold=tau, min_coverage=MINCOV,
                     attributed=len(att), pct_of_877=round(100 * len(att) / len(adps), 1),
                     control_hits=ctl,
                     insulin_frag=len(ins), insulin_type1=ins_t1,
                     milk_frag=len(milk), milk_type2=milk_t2,
                     exceptions=(len(ins) - ins_t1) + (len(milk) - milk_t2)))
    print(f"  id>={tau:.2f} cov>={MINCOV}: attributed {len(att):3d} ({100*len(att)/len(adps):4.1f}%)  "
          f"controls {ctl:2d}  insulin {ins_t1}/{len(ins)} type-1  milk {milk_t2}/{len(milk)} type-2  "
          f"exceptions {(len(ins)-ins_t1)+(len(milk)-milk_t2)}", flush=True)

import pandas as pd
out = os.path.join(ROOT, "results", "attribution_coverage.csv")
pd.DataFrame(rows).to_csv(out, index=False)
print(f"\n[saved] {out}")
