#!/bin/bash
# Post-review (Reviewer 1, comment 1): launch the nested cross-validation.
# One single-threaded worker per outer fold, all ten side by side, for each
# protocol in turn; then merge the per-fold checkpoints and write the summary.
# Usage: scripts/48_run_nested.sh [objective ...]      (default: greedy0.7 random)
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
OBJS=("$@"); [ ${#OBJS[@]} -eq 0 ] && OBJS=(greedy0.7 random)
mkdir -p logs
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NESTED_JOBS=1

for OBJ in "${OBJS[@]}"; do
  echo "[$(date '+%H:%M:%S')] $OBJ: starting 10 fold workers"
  for F in 0 1 2 3 4 5 6 7 8 9; do
    NESTED_WORKER=1 NESTED_TAG="_${OBJ}_f${F}" NESTED_OBJECTIVES="$OBJ" NESTED_FOLDS="$F" \
      NESTED_LAYERS=layer2,layer1 "$PY" scripts/48_nested_cv.py \
      > "logs/48_nested_${OBJ}_f${F}.log" 2>&1 &
  done
  wait
  echo "[$(date '+%H:%M:%S')] $OBJ: workers finished"
done

# merge every per-fold checkpoint, then let the script write the summary
"$PY" - <<'PYEOF'
import glob, pandas as pd
for stem in ("nested_cv", "nested_cv_oof"):
    parts = sorted(p for p in glob.glob(f"results/{stem}_*_f[0-9]_partial.csv")
                   if ("nested_cv_oof_" in p) == (stem == "nested_cv_oof"))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df = df.sort_values(["objective", "layer", "fold"], kind="stable")
    df.to_csv(f"results/{stem}_partial.csv", index=False)
    print(f"merged {len(parts)} files -> results/{stem}_partial.csv ({len(df)} rows)")
PYEOF
DONE=$(IFS=,; echo "${OBJS[*]}")
NESTED_OBJECTIVES="$DONE" NESTED_LAYERS=layer2,layer1 "$PY" scripts/48_nested_cv.py
