"""Neural architectures and the shared training harness.

Deep baselines : CNN, BiLSTM, CNN-BiLSTM, Attention-BiLSTM
Candidates     : A small Transformer, B CNN+Transformer, C frozen-pLM head,
                 D pLM+Transformer, F pLM+physicochemical hybrid
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AA = "ACDEFGHIKLMNPQRSTVWY"
PAD, VOCAB = 0, len(AA) + 1
TOK = {a: i + 1 for i, a in enumerate(AA)}
MAXLEN = 72


def encode(seqs, maxlen=MAXLEN):
    X = np.zeros((len(seqs), maxlen), dtype=np.int64)
    for i, s in enumerate(seqs):
        t = [TOK[c] for c in s[:maxlen]]
        X[i, :len(t)] = t
    return X


def pad_mask(X):
    return X == PAD


# ------------------------------------------------------------------ pooling
class AttnPool(nn.Module):
    """Single-query additive attention pooling; returns pooled vector + weights."""
    def __init__(self, d):
        super().__init__()
        self.w = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))

    def forward(self, h, mask):
        a = self.w(h).squeeze(-1)
        # a row that is entirely masked would softmax to NaN; keep position 0 alive
        safe = mask.clone()
        safe[safe.all(dim=1), 0] = False
        a = a.masked_fill(safe, float("-inf"))
        a = torch.softmax(a, dim=1)
        a = torch.nan_to_num(a, nan=0.0)
        return (h * a.unsqueeze(-1)).sum(1), a


def masked_mean(h, mask):
    m = (~mask).float().unsqueeze(-1)
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


# ------------------------------------------------------------------ deep baselines
class CNN(nn.Module):
    def __init__(self, d=64, nf=128, ks=(3, 5, 7), drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d, padding_idx=PAD)
        self.convs = nn.ModuleList([nn.Conv1d(d, nf, k, padding=k // 2) for k in ks])
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(nf * len(ks), 1)

    def forward(self, x):
        m = pad_mask(x)
        h = self.emb(x).transpose(1, 2)
        z = [F.relu(c(h)).masked_fill(m.unsqueeze(1), -1e4).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(z, 1))).squeeze(-1), None


class BiLSTM(nn.Module):
    def __init__(self, d=64, h=128, drop=0.3, attn=False):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d, padding_idx=PAD)
        self.rnn = nn.LSTM(d, h, batch_first=True, bidirectional=True)
        self.attn = AttnPool(2 * h) if attn else None
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(2 * h, 1)

    def forward(self, x):
        m = pad_mask(x)
        h, _ = self.rnn(self.emb(x))
        if self.attn is not None:
            z, a = self.attn(h, m)
        else:
            z, a = masked_mean(h, m), None
        return self.fc(self.drop(z)).squeeze(-1), a


class CNNBiLSTM(nn.Module):
    def __init__(self, d=64, nf=128, h=128, drop=0.3, attn=False):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d, padding_idx=PAD)
        self.conv = nn.Conv1d(d, nf, 5, padding=2)
        self.rnn = nn.LSTM(nf, h, batch_first=True, bidirectional=True)
        self.attn = AttnPool(2 * h) if attn else None
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(2 * h, 1)

    def forward(self, x):
        m = pad_mask(x)
        c = F.relu(self.conv(self.emb(x).transpose(1, 2))).transpose(1, 2)
        h, _ = self.rnn(c)
        z, a = (self.attn(h, m) if self.attn is not None else (masked_mean(h, m), None))
        return self.fc(self.drop(z)).squeeze(-1), a


# ------------------------------------------------------------------ A / B
class PosEnc(nn.Module):
    def __init__(self, d, maxlen=MAXLEN):
        super().__init__()
        pe = torch.zeros(maxlen, d)
        pos = torch.arange(maxlen).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-np.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, h):
        return h + self.pe[:, :h.size(1)]


class ScratchTransformer(nn.Module):
    """Model A - amino-acid Transformer trained from scratch."""
    def __init__(self, d=64, heads=4, layers=2, ff=128, drop=0.3,
                 use_pe=True, use_attnpool=True, conv=False):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d, padding_idx=PAD)
        self.pe = PosEnc(d) if use_pe else None
        self.conv = nn.Conv1d(d, d, 5, padding=2) if conv else None
        enc = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True,
                                         norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers)
        self.pool = AttnPool(d) if use_attnpool else None
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(d, 1)

    def forward(self, x):
        m = pad_mask(x)
        h = self.emb(x)
        if self.conv is not None:
            h = F.gelu(self.conv(h.transpose(1, 2))).transpose(1, 2)
        if self.pe is not None:
            h = self.pe(h)
        h = self.enc(h, src_key_padding_mask=m)
        z, a = (self.pool(h, m) if self.pool is not None else (masked_mean(h, m), None))
        return self.fc(self.drop(z)).squeeze(-1), a


# ------------------------------------------------------------------ C / D / F
class PLMHead(nn.Module):
    """Model C - frozen pLM mean-pooled embedding into an MLP."""
    def __init__(self, d_in, hidden=256, drop=0.3, extra=0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in + extra), nn.Linear(d_in + extra, hidden), nn.GELU(),
            nn.Dropout(drop), nn.Linear(hidden, 1))

    def forward(self, z, extra=None):
        if extra is not None:
            z = torch.cat([z, extra], 1)
        return self.net(z).squeeze(-1), None


class PLMTransformer(nn.Module):
    """Model D - per-residue pLM states into a shallow trainable encoder."""
    def __init__(self, d_in, d=128, heads=4, layers=1, ff=256, drop=0.3,
                 use_attnpool=True, extra=0):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        enc = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True,
                                         norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers)
        self.pool = AttnPool(d) if use_attnpool else None
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(d + extra, 1)

    def forward(self, h, mask, extra=None):
        h = self.enc(self.proj(h), src_key_padding_mask=mask)
        z, a = (self.pool(h, mask) if self.pool is not None else (masked_mean(h, mask), None))
        z = self.drop(z)
        if extra is not None:
            z = torch.cat([z, extra], 1)
        return self.fc(z).squeeze(-1), a


# ------------------------------------------------------------------ harness
def train_eval(make_model, batches_tr, batches_va, batches_te, pos_weight,
               device, epochs=60, lr=1e-3, wd=1e-2, patience=10, seed=0):
    """Trains with early stopping on validation AUC; returns test probabilities."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight), dtype=torch.float32, device=device))
    best, best_state, bad = -1, None, 0

    from sklearn.metrics import roc_auc_score
    diverged = 0

    for ep in range(epochs):
        model.train()
        for batch in batches_tr:
            opt.zero_grad()
            *inp, yb = [b.to(device) for b in batch]
            logit, _ = model(*inp)
            loss = lossf(logit, yb.float())
            if not torch.isfinite(loss):
                diverged += 1
                continue                      # skip the update, keep the last good weights
            loss.backward()
            gn = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                opt.zero_grad()
                diverged += 1
                continue
            opt.step()
        sched.step()

        model.eval()
        pv, yv = [], []
        with torch.no_grad():
            for batch in batches_va:
                *inp, yb = [b.to(device) for b in batch]
                logit, _ = model(*inp)
                pv.append(torch.sigmoid(logit).cpu().numpy())
                yv.append(yb.cpu().numpy())
        pv, yv = np.concatenate(pv), np.concatenate(yv)
        # a diverged epoch scores -1 so it can never be selected as the best state
        if not np.isfinite(pv).all():
            score = -1.0
            diverged += 1
        elif len(set(yv.tolist())) > 1:
            score = roc_auc_score(yv, pv)
        else:
            score = 0.5
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    pt, yt, at = [], [], []
    with torch.no_grad():
        for batch in batches_te:
            *inp, yb = [b.to(device) for b in batch]
            logit, a = model(*inp)
            pt.append(torch.sigmoid(logit).cpu().numpy())
            yt.append(yb.cpu().numpy())
            if a is not None:
                at.append(a.cpu().numpy())
    p = np.concatenate(pt)
    if not np.isfinite(p).all():
        # never emit NaN: fall back to the uninformative constant and flag it
        p = np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0)
        diverged += 1
    return (p, np.concatenate(yt), np.concatenate(at) if at else None, model,
            dict(val_score=best, diverged_steps=diverged))


# ------------------------------------------------------------------ proposed
class Proposed(nn.Module):
    """The proposed architecture, with every component switchable so that the
    ablation in script 16 can remove exactly one thing at a time.

    per-residue pLM states
      -> [optional] depthwise multi-scale conv motif extractor
      -> [optional] shallow Transformer encoder
      -> attention pooling (or masked mean)
      -> [optional] concatenated physicochemical branch
      -> linear classifier
    """
    def __init__(self, d_in, d=128, heads=4, layers=1, ff=256, drop=0.3,
                 use_conv=True, use_encoder=True, use_attnpool=True,
                 use_physchem=True, n_phys=18, use_plm=True, vocab_dim=None):
        super().__init__()
        self.use_plm = use_plm
        if use_plm:
            self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        else:
            # ablation: replace the pretrained representation with a learned embedding
            self.emb = nn.Embedding(VOCAB, d, padding_idx=PAD)
            self.pe = PosEnc(d)
        self.convs = nn.ModuleList(
            [nn.Conv1d(d, d, k, padding=k // 2, groups=d) for k in (3, 5, 7)]) if use_conv else None
        self.mix = nn.Linear(3 * d, d) if use_conv else None
        if use_encoder:
            enc = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True,
                                             norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(enc, layers)
        else:
            self.enc = None
        self.pool = AttnPool(d) if use_attnpool else None
        self.use_physchem = use_physchem
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(d + (n_phys if use_physchem else 0), 1)

    def forward(self, x, mask, extra=None):
        if self.use_plm:
            h = self.proj(x)
        else:
            h = self.pe(self.emb(x))
            mask = pad_mask(x)
        if self.convs is not None:
            t = h.transpose(1, 2)
            h = h + self.mix(torch.cat([F.gelu(c(t)).transpose(1, 2) for c in self.convs], -1))
        if self.enc is not None:
            h = self.enc(h, src_key_padding_mask=mask)
        z, a = (self.pool(h, mask) if self.pool is not None else (masked_mean(h, mask), None))
        z = self.drop(z)
        if self.use_physchem and extra is not None:
            z = torch.cat([z, extra], 1)
        return self.fc(z).squeeze(-1), a
