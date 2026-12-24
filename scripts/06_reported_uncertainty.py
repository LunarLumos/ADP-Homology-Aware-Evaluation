"""Phase 15 pilot - re-analysis of the mother paper's REPORTED independent-test
numbers. No model is run; this only attaches uncertainty to published point
estimates, using the published test-set sizes.

ADP-Fuse reported (Basith et al. 2023):
  layer1 independent (219 ADP / 741 non-ADP): MCC 0.841, ACC 0.940, AUC 0.986
  layer2 independent (155 T1D /  22 T2D)    : MCC 0.858, ACC 0.966, Sn 0.968, Sp 0.954, AUC 0.993
"""
import numpy as np
from scipy.stats import norm


def wilson(k, n, alpha=0.05):
    if n == 0:
        return (np.nan, np.nan)
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    d = 1 + z**2 / n
    c = p + z**2 / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return ((c - h) / d, (c + h) / d)


print("=" * 96)
print("Wilson 95% CIs for the mother paper's reported independent-test rates")
print("=" * 96)
rows = [("layer2  Sp (T2D correctly called)", 0.954, 22),
        ("layer2  Sn (T1D correctly called)", 0.968, 155),
        ("layer2  ACC", 0.966, 177),
        ("layer1  ACC", 0.940, 960),
        ("layer1  Sn (219 ADPs)", None, 219)]
print(f"   {'quantity':36s} {'reported':>9s} {'k/n':>10s} {'95% CI':>22s} {'CI width':>9s}")
for name, p, n in rows:
    if p is None:
        continue
    k = round(p * n)
    lo, hi = wilson(k, n)
    print(f"   {name:36s} {p:9.3f} {f'{k}/{n}':>10s} {f'[{lo:.3f}, {hi:.3f}]':>22s} {hi-lo:9.3f}")

print("\n   The layer-2 specificity rests on 22 peptides. One additional error moves it")
print("   from 0.954 to 0.909; the interval spans roughly 20 percentage points.")

print("\n" + "=" * 96)
print("Effective sample size after homology collapse")
print("=" * 96)
print("   877 ADPs -> 34 single-linkage clusters at >=50% identity (3.9%)")
print("   -> a difference between two methods on this benchmark is supported by")
print("      of the order of tens, not hundreds, of independent observations.")
for n_eff in (34, 245, 452):
    se = np.sqrt(0.9 * 0.1 / n_eff)
    print(f"      n_eff={n_eff:4d}  ->  SE of a 0.90 accuracy ~ {se:.3f}  "
          f"(95% half-width ~ {1.96*se:.3f})")
