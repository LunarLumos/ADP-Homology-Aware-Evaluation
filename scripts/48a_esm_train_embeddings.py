"""Post-review (Reviewer 1, comment 1) - ESM-2 embeddings for TRAINING peptides only.

The nested cross-validation in 48_nested_cv.py repeats the hybrid search of
27_tune_hybrid.py inside every outer fold. That search may add frozen ESM-2 650M
mean-pooled embeddings, so the embeddings are needed again. The original cache
(written by 12_esm_embeddings.py) is a large regenerable artefact that is not
distributed, and that script embeds every peptide in the study.

This script embeds the training peptides and nothing else, so the nested analysis
can be shown to have read training data only. Pooling is identical to script 12:
final-layer (33) residue representations, BOS/EOS stripped, mean over residues.

Kept separate from 48_nested_cv.py for the same reason as 20a/20b: PyTorch and
LightGBM each ship their own OpenMP runtime and must not share a process on macOS.

Models are read from the local torch hub cache; nothing is downloaded.

TRAINING DATA ONLY.
"""
import os, sys, pickle, time
import numpy as np
import torch, esm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT

OUT = os.path.join(ROOT, "artifacts/esm_mean_train_650M.pkl")
if os.path.exists(OUT):
    print(f"[skip] {OUT} already exists")
    raise SystemExit(0)

BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
seqs = sorted({s for layer in ("layer1", "layer2") for s in BENCH[layer]["train_seq"]})
print(f"unique training peptides: {len(seqs)}   max length: {max(len(s) for s in seqs)}")

dev = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device: {dev}", flush=True)

NAME, LAYER, DIM = "esm2_t33_650M_UR50D", 33, 1280
t0 = time.time()
model, alphabet = getattr(esm.pretrained, NAME)()
model = model.to(dev).eval()
bc = alphabet.get_batch_converter()

mean_pool = {}
B = 16
with torch.no_grad():
    for i in range(0, len(seqs), B):
        chunk = seqs[i:i + B]
        _, _, toks = bc([(str(j), s) for j, s in enumerate(chunk)])
        out = model(toks.to(dev), repr_layers=[LAYER], return_contacts=False)
        rep = out["representations"][LAYER]
        for j, s in enumerate(chunk):
            r = rep[j, 1:len(s) + 1].float().cpu().numpy()      # strip BOS/EOS
            mean_pool[s] = r.mean(0).astype(np.float32)
        if i % 320 == 0:
            print(f"   {i}/{len(seqs)}  ({time.time()-t0:.0f}s)", flush=True)

pickle.dump(dict(mean=mean_pool, dim=DIM, model=NAME, scope="training peptides only"),
            open(OUT, "wb"), protocol=4)
print(f"[saved] artifacts/esm_mean_train_650M.pkl   n={len(mean_pool)}   dim={DIM}   "
      f"{time.time()-t0:.0f}s")
