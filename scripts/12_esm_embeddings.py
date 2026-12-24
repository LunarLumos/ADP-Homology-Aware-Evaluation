"""Extract ESM-2 representations for every peptide in the study.

Embedding extraction is a fixed, deterministic transform with no label
involvement and no fitting, so running it over every sequence does not touch the
test-set lock.  Independent-test embeddings are written to disk but are not read
by any script until the model is locked (script 20).

Models are read from the local torch hub cache; nothing is downloaded.
"""
import os, sys, pickle, time
import numpy as np
import torch, esm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_all, ROOT

OUT = os.path.join(ROOT, "artifacts")
os.makedirs(OUT, exist_ok=True)
D = load_all()

# every distinct peptide in the study
seqs = sorted({s for k in D for _, s in D[k]})
print(f"unique peptides: {len(seqs)}   max length: {max(len(s) for s in seqs)}")

dev = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device: {dev}")

SPECS = [("esm2_t33_650M_UR50D", 33, 1280), ("esm2_t30_150M_UR50D", 30, 640)]

for name, layer_i, dim in SPECS:
    path = os.path.join(OUT, f"esm_{name}.pkl")
    if os.path.exists(path):
        print(f"[skip] {name} already extracted")
        continue
    t0 = time.time()
    model, alphabet = getattr(esm.pretrained, name)()
    model = model.to(dev).eval()
    bc = alphabet.get_batch_converter()

    mean_pool, per_res = {}, {}
    B = 16
    with torch.no_grad():
        for i in range(0, len(seqs), B):
            chunk = seqs[i:i + B]
            _, _, toks = bc([(str(j), s) for j, s in enumerate(chunk)])
            toks = toks.to(dev)
            out = model(toks, repr_layers=[layer_i], return_contacts=False)
            rep = out["representations"][layer_i]
            for j, s in enumerate(chunk):
                r = rep[j, 1:len(s) + 1].float().cpu().numpy()   # strip BOS/EOS
                per_res[s] = r.astype(np.float16)
                mean_pool[s] = r.mean(0).astype(np.float32)
            if i % 320 == 0:
                print(f"   {name}: {i}/{len(seqs)}  ({time.time()-t0:.0f}s)", flush=True)
    pickle.dump(dict(mean=mean_pool, per_res=per_res, dim=dim),
                open(path, "wb"), protocol=4)
    print(f"[saved] artifacts/esm_{name}.pkl   dim={dim}   {time.time()-t0:.0f}s")
    del model
    torch.mps.empty_cache() if dev == "mps" else None
