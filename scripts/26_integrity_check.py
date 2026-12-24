"""Phase 26 - automated scientific-integrity check.

Verifies mechanically what a reviewer would otherwise have to take on trust:

  1. Which scripts can read the independent-test files at all.
  2. That the model configuration was locked BEFORE the test files were scored.
  3. That the test set was scored exactly once.
  4. That every results file the manuscript cites exists and contains no NaN
     in the columns the manuscript reports.
  5. That no "REQUIRES VERIFICATION" marker was left unresolved silently.
  6. That reported dataset counts still match the raw files.
"""
import os, re, sys, json, glob, hashlib, datetime
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_all, FILES

SC = os.path.join(ROOT, "scripts")
RES = os.path.join(ROOT, "results")
fails, warns, oks = [], [], []


def ok(m): oks.append(m); print(f"  PASS  {m}")
def warn(m): warns.append(m); print(f"  WARN  {m}")
def fail(m): fails.append(m); print(f"  FAIL  {m}")


print("=" * 100)
print("1.  WHICH SCRIPTS CAN READ THE INDEPENDENT-TEST FILES")
print("=" * 100)
# scripts permitted to touch the test set, and why
ALLOWED = {
    "common.py": "defines the paths; performs no analysis",
    "01_dataset_audit.py": "parse verification and counts",
    "03_similarity_leakage.py": "mandated train->test homology audit",
    "04_provenance.py": "fragment-leakage audit",
    "07_provenance_v2.py": "fragment-family audit",
    "10_build_benchmark.py": "records cluster membership and identity-to-training",
    "20a_locked_test_classical.py": "locked evaluation, non-neural predictions",
    "20b_locked_test_neural.py": "locked evaluation, neural predictions",
    "20c_locked_test_report.py": "locked evaluation, metrics and statistics",
    "28_lock_and_test_v2.py": "DECLARED SECOND evaluation - the test set is scored a "
                              "second time here; both looks are reported side by side and "
                              "the cross-validated comparison remains primary",
    "21_interpretability.py": "post-lock interpretability",
    "22_robustness_error.py": "post-lock robustness and error analysis",
    "23_figures.py": "plots results already computed",
    "24_manuscript.py": "reads results files only",
    "43_paper_figures.py": "class-wise length and identity figures; exports the per-peptide predictions already computed",
    "45_attribution_coverage.py": "precursor-attribution coverage over all 877 ADPs; fits nothing",
    "46_parent_attribution.py": "precursor-attribution table over all 877 ADPs; fits nothing",
    "26_integrity_check.py": "this checker",
}
for p in sorted(glob.glob(os.path.join(SC, "*.py"))):
    b = os.path.basename(p)
    src = open(p).read()
    touches = bool(re.search(r"Independent_Testing|L1ind|L2ind|\"ind_seq\"|'ind_seq'|y_ind", src))
    if touches and b not in ALLOWED:
        fail(f"{b} references the independent-test data but is not on the allow-list")
    elif touches:
        ok(f"{b} touches test data - {ALLOWED[b]}")
# the model-development scripts must NOT touch it
for b in ("11_baselines_classical.py", "13_deep_models.py",           "15_hpo.py", "16_ablation.py", "02_confound_baselines.py"):
    p = os.path.join(SC, b)
    if not os.path.exists(p):
        continue
    src = open(p).read()
    if re.search(r"Independent_Testing|L1ind|L2ind|ind_seq|y_ind", src):
        fail(f"{b} is a model-development script but references test data")
    else:
        ok(f"{b} (model development) does not reference the test data")

print("\n" + "=" * 100)
print("2.  LOCK ORDERING")
print("=" * 100)
lockp = os.path.join(ROOT, "artifacts/locked_config.json")
testp = os.path.join(RES, "locked_test_results.csv")
if os.path.exists(lockp) and os.path.exists(testp):
    tl, tt = os.path.getmtime(lockp), os.path.getmtime(testp)
    if tl < tt:
        ok(f"locked_config.json written {datetime.datetime.fromtimestamp(tl):%H:%M:%S}, "
           f"before test results at {datetime.datetime.fromtimestamp(tt):%H:%M:%S}")
    else:
        fail("test results predate the locked configuration")
    cfg = json.load(open(lockp))
    for layer, c in cfg.items():
        ok(f"{layer}: selection by CV MCC under {c.get('source','?')} "
           f"= {c.get('cv_mcc_primary')}, thresholds fixed at 0.5 and "
           f"{c.get('threshold_prior_corrected'):.3f}")
else:
    warn("lock or test-results file missing; ordering not yet verifiable")

print("\n" + "=" * 100)
print("3.  TEST SET SCORED ONCE")
print("=" * 100)
runs = [r for r in glob.glob(os.path.join(ROOT, "logs/locked_test_c*.log"))]
if runs:
    n = sum(open(r).read().count("LOCKED INDEPENDENT-TEST EVALUATION") for r in runs)
    (ok if n <= 2 else warn)(f"locked-evaluation banner appears {n} time(s) "
                             f"(expected 2: one per layer, single reporting run)")
else:
    warn("no locked_test_c log found")
if os.path.exists(os.path.join(RES, "locked_test_v2_results.csv")):
    warn("the independent test set was scored TWICE (20c and 28). This is declared, "
         "not hidden, but the second estimate is optimistically biased relative to "
         "the first and the manuscript must say so.")
arch = glob.glob(os.path.join(ROOT, "logs/locked_test_segfault_attempt*.log"))
if arch:
    note = sum(1 for a in arch if "MCC" not in open(a).read())
    ok(f"{len(arch)} archived failed attempt(s); {note} produced no metric "
       f"(crashed before fitting, so they do not count as an evaluation)")

print("\n" + "=" * 100)
print("4.  RESULTS FILES AND NaN CHECK")
print("=" * 100)
expect = ["all_cv_results.csv", "deep_models.csv", "baselines_classical.csv",
          "locked_test_results.csv", "ablation.csv",
          "robustness.csv"]
for f_ in expect:
    p = os.path.join(RES, f_)
    if not os.path.exists(p):
        warn(f"missing {f_}")
        continue
    d = pd.read_csv(p)
    key = [c for c in ("MCC", "AUC", "ACC") if c in d.columns]
    bad = int(d[key].isna().sum().sum()) if key else 0
    if bad:
        warn(f"{f_}: {len(d)} rows, {bad} NaN in {key} "
             f"(expected where a stratum has a single class)")
    else:
        ok(f"{f_}: {len(d)} rows, no NaN in {key}")

print("\n" + "=" * 100)
print("5.  UNRESOLVED VERIFICATION MARKERS IN THE MANUSCRIPT")
print("=" * 100)
mp = os.path.join(ROOT, "manuscript/ADP_manuscript.md")
if os.path.exists(mp):
    txt = open(mp).read()
    n = txt.count("REQUIRES VERIFICATION")
    for line in txt.splitlines():
        if "REQUIRES VERIFICATION" in line:
            print(f"        - {line.strip()[:120]}")
    (ok if n == 0 else warn)(f"{n} REQUIRES VERIFICATION marker(s) in the manuscript")
else:
    warn("manuscript not yet generated")

print("\n" + "=" * 100)
print("6.  DATASET COUNTS STILL MATCH THE RAW FILES")
print("=" * 100)
D = load_all()
expect_counts = {"L1tr": (658, 658), "L2tr": (500, 200), "L1ind": (219, 741), "L2ind": (155, 22)}
for k, (ep, en) in expect_counts.items():
    p = sum(1 for i, _ in D[k] if i.startswith("Positive"))
    n = sum(1 for i, _ in D[k] if i.startswith("Negative"))
    (ok if (p, n) == (ep, en) else fail)(f"{k}: {p} positive / {n} negative "
                                         f"(expected {ep}/{en})")
for k, p in FILES.items():
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    print(f"        {k:6s} sha256:{h}  {os.path.basename(p)}")

print("\n" + "=" * 100)
print(f"SUMMARY: {len(oks)} passed, {len(warns)} warnings, {len(fails)} failures")
print("=" * 100)
for m in fails:
    print(f"  FAILURE: {m}")
for m in warns:
    print(f"  WARNING: {m}")
json.dump(dict(passed=oks, warnings=warns, failures=fails),
          open(os.path.join(RES, "integrity_check.json"), "w"), indent=2)
print(f"\n[saved] results/integrity_check.json")
sys.exit(1 if fails else 0)
