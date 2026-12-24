"""Regenerate the precursor-attribution table (main-text Table 2) from the
distributed benchmark and the cached UniProt panel.

Why this script exists. `results/audit/parent_proteins.json` backs Table 2, but
no surviving script produced it -- two scripts only read it. The reproducibility
statement claims that running the pipeline in order regenerates every results
file, and that was not true for this one. This script closes the gap, and asserts
that it reproduces the published counts exactly rather than merely producing
some counts.

Attribution is exact substring containment, as in the manuscript. The nine
negative-control proteins are carried through so that specificity is measured
rather than assumed.

TEST-SET DISCIPLINE: reads peptide sequences and the precursor panel only. No
model is fitted and no prediction is made.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_all

PANEL = json.load(open(os.path.join(ROOT, "artifacts/precursor_sequences.json")))
NAMES = {"P01308": "INS_HUMAN Insulin (P01308)",
         "P02666": "CASB_BOVIN Beta-casein (P02666)",
         "P02754": "LACB_BOVIN Beta-lactoglobulin (P02754)",
         "P02662": "CASA1_BOVIN Alpha-S1-casein (P02662)",
         "P10997": "IAPP_HUMAN Islet amyloid polypeptide (P10997)"}

# nine proteins expected to contribute nothing; if any of them absorbs peptides,
# substring attribution is not specific and the whole analysis is unsafe
CONTROLS = {
    "pro-glucagon (P01275)": "HSQGTFTSDYSKYLDSRRAQDFVQWLMNT",
    "GIP (P09681)": "YAEGTFISDYSIAMDKIHQQDFVNWLLAQKGKKNDWKHNITQ",
    "IGF-1 (P05019)": "GPETLCGAELVDALQFVCGDRGFYFNKPTGYGSSSRRAPQTGIVDECCFRSCDLRRLEMYCAPLKPAKSA",
    "IGF-2 (P01344)": "AYRPSETLCGGELVDTLQFVCGDRGFYFSRPASRVSRRSRGIVEECCFRSCDLALLETYCATPAKSE",
    "pancreatic polypeptide (P01298)": "APLEPVYPGDNATPEQMAQYAADLRRYINMLTRPRY",
    "vasopressin-neurophysin (P01185)": "CYFQNCPRGGKRAMSDLELRQCLPCGPGGKGRCFGPSICCADELGCFVGTAEALRCQEENYLPSPCQSGQKACGSGGRCAAFGVCCNDESCVTEPECREGFHRRARASDRSNATQLDGPAGALLLRLVQLAGAPEPFEPAQPDAY",
    "albumin fragment (P02768, 1-120)": "MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVKLVNEVTEFAKTCVADESAENCDKSLHTLFGDKLCTVATLRETYGEMADCCAKQEPERNECFLQHKDDNPNLPRLVRPEVDVMCTAFHDNEETFLKKYLYEIARRHPYFYAPELLFFAKRYKAAFTECCQAADKAACLLPKLDELRDEGKASSAKQRLKCASLQKFGERAFKAWAVARLSQRFPKAEFAEVSKLVTDLTKVHTECCHGDLLECADDRADLAKYICENQDSISSKLKECCEKPLLEKSHCIAEVENDEMPADLPSLAADFVESKDVCKNYAEAKDVFLGMFLYEYARRHPDYSVVLLLRLAKTYETTLEKCCAAADPHECYAKVFDEFKPLVEEPQNLIKQNCELFEQLGEYKFQNALLVRYTKKVPQVSTPTLVEVSRNLGKVGSKCCKHPEAKRMPCAEDYLSVVLNQLCVLHEKTPVSDRVTKCCTESLVNRRPCFSALEVDETYVPKEFNAETFTFHADICTLSEKERQIKKQTALVELVKHKPKATKEQLKAVMDDFAAFVEKCCKADDKETCFAEEGKKLVAASQAALGL",
    "haemoglobin beta (P68871)": "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH",
    "myoglobin (P02144)": "MGLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILKKKGHHEAEIKPLAQSHATKHKIPVKYLEFISEelaiihvlhsrhpgdfgadaqgamnkalelfrkdmasnykelgfqg".upper(),
}

D = load_all()
adps = sorted({s for k in ("L1tr", "L1ind") for i, s in D[k] if i.startswith("Positive")})
lab = {}
for k in ("L2tr", "L2ind"):
    for i, s in D[k]:
        lab[s] = 1 if i.startswith("Positive") else 2

print(f"  {len(adps)} unique ADPs, {len(PANEL)} precursors, {len(CONTROLS)} negative controls\n")

rows, attributed = [], {}
for acc, prot in PANEL.items():
    frags = [p for p in adps if p in prot]
    t1 = sum(1 for p in frags if lab.get(p) == 1)
    t2 = sum(1 for p in frags if lab.get(p) == 2)
    for p in frags:
        attributed.setdefault(p, acc)
    rows.append(dict(parent=NAMES[acc], length=len(prot), fragments=len(frags), t1d=t1, t2d=t2))
    print(f"  {NAMES[acc]:48s} len={len(prot):3d}  fragments={len(frags):3d}  type1={t1:3d}  type2={t2:3d}")

ctrl_hits = {n: sum(1 for p in adps if p in prot) for n, prot in CONTROLS.items()}
print(f"\n  negative controls: {sum(ctrl_hits.values())} total fragments across {len(CONTROLS)} proteins")
for n, c in ctrl_hits.items():
    if c: print(f"    ** {n}: {c}")

tot = len(attributed)
t1 = sum(1 for p in attributed if lab.get(p) == 1)
t2 = sum(1 for p in attributed if lab.get(p) == 2)
print(f"\n  attributable total: {tot}/{len(adps)} = {100*tot/len(adps):.1f}%   type-1 {t1}  type-2 {t2}")

# reproduce the published table exactly, or fail loudly
EXPECT = {"P01308": (110, 140, 140, 0), "P02666": (224, 61, 0, 61),
          "P02754": (178, 12, 0, 12), "P02662": (214, 3, 0, 3),
          "P10997": (89, 2, 2, 0)}
ok = True
for r, acc in zip(rows, PANEL):
    e = EXPECT[acc]
    got = (r["length"], r["fragments"], r["t1d"], r["t2d"])
    if got != e:
        print(f"  ** {acc}: reproduced {got}, Table 2 states {e}"); ok = False
assert sum(ctrl_hits.values()) == 0, "a negative control absorbed peptides - attribution is not specific"
assert (tot, t1, t2) == (218, 142, 76), f"totals {tot}/{t1}/{t2} != published 218/142/76"
print(f"\n  reproduces main-text Table 2 exactly: {ok and 'YES' or 'NO'}")
print("  negative controls contributed nothing, as published")

out = os.path.join(ROOT, "results/audit/parent_proteins.json")
json.dump(rows, open(out, "w"), indent=2)
print(f"\n[saved] {out}")
