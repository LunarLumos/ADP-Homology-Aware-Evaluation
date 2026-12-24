"""Sequence descriptor suite for the classical baselines.

Implements the descriptor families used by the mother paper that can be derived
from sequence alone: AAC, DPC, CTD (composition / transition / distribution),
PseAAC, and a physicochemical block.  Also provides a length-orthogonalised
variant of the physicochemical block, used to test whether any signal survives
after peptide length is projected out.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}

# Kyte-Doolittle hydropathy
HYD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2,
           I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9,
           Y=-1.3, V=4.2)
# Hopp-Woods hydrophilicity
HPHIL = dict(A=-0.5, R=3.0, N=0.2, D=3.0, C=-1.0, Q=0.2, E=3.0, G=0.0, H=-0.5,
             I=-1.8, L=-1.8, K=3.0, M=-1.3, F=-2.5, P=0.0, S=0.3, T=-0.4, W=-3.4,
             Y=-2.3, V=-1.5)
# residue monoisotopic-ish average masses (Da)
MASS = dict(A=89.09, R=174.20, N=132.12, D=133.10, C=121.16, Q=146.15, E=147.13,
            G=75.07, H=155.16, I=131.17, L=131.17, K=146.19, M=149.21, F=165.19,
            P=115.13, S=105.09, T=119.12, W=204.23, Y=181.19, V=117.15)
CHARGE = dict(D=-1, E=-1, K=1, R=1, H=0.1)
PKA_SIDE = dict(D=3.65, E=4.25, C=8.18, Y=10.07, H=6.00, K=10.53, R=12.48)

HYDROPHOBIC = set("AVILMFWC")
POLAR = set("STNQY")
CHARGED = set("DEKRH")
BASIC = set("KRH")
ACIDIC = set("DE")
AROMATIC = set("FWYH")
TINY = set("AGS")
ALIPHATIC = set("AVIL")

# CTD: 13 properties, each partitioning the 20 residues into 3 groups
CTD_GROUPS = {
    "hydrophobicity_PRAM900101": ("RKEDQN", "GASTPHY", "CLVIMFW"),
    "hydrophobicity_ARGP820101": ("QSTNGDE", "RAHCKMV", "LYPFIW"),
    "hydrophobicity_ZIMJ680101": ("QNGSWTDERA", "HMCKV", "LPFYI"),
    "hydrophobicity_PONP930101": ("KPDESNQT", "GRHA", "YMFWLCVI"),
    "hydrophobicity_CASG920101": ("KDEQPSRNTG", "AHYMLV", "FIWC"),
    "hydrophobicity_ENGD860101": ("RDKENQHYP", "SGTAW", "CVLIMF"),
    "hydrophobicity_FASG890101": ("KERSQD", "NTPG", "AYHWVMFLIC"),
    "normwaalsvolume": ("GASTPDC", "NVEQIL", "MHKFRYW"),
    "polarity": ("LIFWCMVY", "PATGS", "HQRKNED"),
    "polarizability": ("GASDT", "CPNVEQIL", "KMHFRYW"),
    "charge": ("KR", "ANCQGHILMFPSTWYV", "DE"),
    "secondarystruct": ("EALMQKRH", "VIYCWFT", "GNPSD"),
    "solventaccess": ("ALFCGIVW", "RKQEND", "MPSTHY"),
}


def _safe(x, n):
    return x / n if n else 0.0


def aac(seqs):
    return np.array([[s.count(a) / len(s) for a in AA] for s in seqs], dtype=np.float32)


def dpc(seqs):
    X = np.zeros((len(seqs), 400), dtype=np.float32)
    for r, s in enumerate(seqs):
        n = max(len(s) - 1, 1)
        for i in range(len(s) - 1):
            X[r, IDX[s[i]] * 20 + IDX[s[i + 1]]] += 1
        X[r] /= n
    return X


def kmer(seqs, k=3, top=None, vocab=None):
    """k-mer frequency; vocabulary restricted to the `top` most frequent k-mers."""
    from collections import Counter
    if vocab is None:
        c = Counter()
        for s in seqs:
            c.update(s[i:i + k] for i in range(len(s) - k + 1))
        vocab = [w for w, _ in c.most_common(top or 500)]
    v = {w: i for i, w in enumerate(vocab)}
    X = np.zeros((len(seqs), len(vocab)), dtype=np.float32)
    for r, s in enumerate(seqs):
        n = max(len(s) - k + 1, 1)
        for i in range(len(s) - k + 1):
            j = v.get(s[i:i + k])
            if j is not None:
                X[r, j] += 1
        X[r] /= n
    return X, vocab


def ctd(seqs):
    """CTDC (39) + CTDT (39) + CTDD (195) = 273 dimensions."""
    out = []
    for s in seqs:
        n = len(s)
        row = []
        for prop, groups in CTD_GROUPS.items():
            enc = []
            for ch in s:
                for gi, g in enumerate(groups):
                    if ch in g:
                        enc.append(gi)
                        break
                else:
                    enc.append(1)
            enc = np.array(enc)
            # composition
            row += [float((enc == g).sum()) / n for g in range(3)]
            # transition
            tr = [0, 0, 0]
            for i in range(n - 1):
                a, b = enc[i], enc[i + 1]
                if a != b:
                    pair = tuple(sorted((int(a), int(b))))
                    tr[{(0, 1): 0, (0, 2): 1, (1, 2): 2}[pair]] += 1
            d = max(n - 1, 1)
            row += [t / d for t in tr]
            # distribution: residue position of the 1st, 25th, 50th, 75th, 100th percentile
            for g in range(3):
                pos = np.where(enc == g)[0]
                if len(pos) == 0:
                    row += [0.0] * 5
                else:
                    for q in (0.0, 0.25, 0.50, 0.75, 1.0):
                        k = max(int(np.ceil(q * len(pos))) - 1, 0)
                        row.append((pos[k] + 1) / n)
        out.append(row)
    return np.array(out, dtype=np.float32)


def _norm(d):
    v = np.array([d[a] for a in AA], dtype=float)
    return (v - v.mean()) / v.std()


_H1, _H2, _M = _norm(HYD), _norm(HPHIL), _norm(MASS)


def pseaac(seqs, lam=5, w=0.05):
    """Chou's type-1 PseAAC with three physicochemical property series."""
    props = np.vstack([_H1, _H2, _M])
    out = []
    maxlam = lam
    for s in seqs:
        n = len(s)
        comp = np.array([s.count(a) / n for a in AA])
        idx = [IDX[c] for c in s]
        theta = []
        for l in range(1, maxlam + 1):
            if n - l <= 0:
                theta.append(0.0)
                continue
            vals = [np.mean((props[:, idx[i]] - props[:, idx[i + l]]) ** 2)
                    for i in range(n - l)]
            theta.append(float(np.mean(vals)))
        theta = np.array(theta)
        denom = 1 + w * theta.sum()
        out.append(np.concatenate([comp / denom, w * theta / denom]))
    return np.array(out, dtype=np.float32)


def physchem(seqs):
    """Interpretable global physicochemical block (18 dimensions)."""
    out = []
    for s in seqs:
        n = len(s)
        cnt = lambda S: sum(1 for c in s if c in S)
        gravy = np.mean([HYD[c] for c in s])
        mw = sum(MASS[c] for c in s) - 18.02 * (n - 1)
        net = sum(CHARGE.get(c, 0) for c in s)
        # Eisenberg-style hydrophobic moment at 100 deg (alpha-helix)
        ang = np.deg2rad(100.0)
        h = np.array([HYD[c] for c in s])
        k = np.arange(n)
        mu = np.sqrt((h * np.cos(k * ang)).sum() ** 2 + (h * np.sin(k * ang)).sum() ** 2) / n
        out.append([
            n, mw, gravy, mu, net, net / n,
            _safe(cnt(HYDROPHOBIC), n), _safe(cnt(POLAR), n), _safe(cnt(CHARGED), n),
            _safe(cnt(BASIC), n), _safe(cnt(ACIDIC), n), _safe(cnt(AROMATIC), n),
            _safe(cnt(TINY), n), _safe(cnt(ALIPHATIC), n),
            _safe(cnt(set("C")), n), _safe(cnt(set("P")), n), _safe(cnt(set("G")), n),
            len(set(s)) / n,
        ])
    return np.array(out, dtype=np.float32)


PHYSCHEM_NAMES = ["length", "mol_weight", "gravy", "hydrophobic_moment", "net_charge",
                  "charge_density", "frac_hydrophobic", "frac_polar", "frac_charged",
                  "frac_basic", "frac_acidic", "frac_aromatic", "frac_tiny",
                  "frac_aliphatic", "frac_cys", "frac_pro", "frac_gly", "residue_diversity"]


def length(seqs):
    return np.array([[len(s)] for s in seqs], dtype=np.float32)


def _length_design(L):
    return np.column_stack([np.ones(len(L)), L.ravel(), L.ravel() ** 2])


def fit_length_residualiser(X, L):
    """Fit the OLS coefficients that project length out of every column of X."""
    beta, *_ = np.linalg.lstsq(_length_design(L), X, rcond=None)
    return beta


def apply_length_residualiser(X, L, beta):
    """Apply PREVIOUSLY FITTED coefficients.

    Train and test must share one set of coefficients. Fitting them separately
    puts the two sets in different feature spaces and destroys the model: doing
    so dropped the locked layer-1 classical model from MCC 0.81 to 0.56, and to
    0.00 at the prior-corrected threshold.
    """
    return X - _length_design(L) @ beta


def residualise_length(X, L):
    """Fit and apply in one step. Only valid when X is a single self-contained
    set (e.g. a training matrix that is subsequently cross-validated); never use
    it to transform a held-out set -- use fit_/apply_ above."""
    return apply_length_residualiser(X, L, fit_length_residualiser(X, L))


def build(seqs, kmer_vocab=None):
    """All descriptor blocks for a sequence list."""
    L = length(seqs)
    k3, vocab = kmer(seqs, 3, top=400, vocab=kmer_vocab)
    return {
        "LENGTH": L,
        "AAC": aac(seqs),
        "DPC": dpc(seqs),
        "KMER3": k3,
        "CTD": ctd(seqs),
        "PseAAC": pseaac(seqs),
        "PhysChem": physchem(seqs),
    }, vocab


# ===================================================================
# Additional descriptor families (DDE, grouped composition, k-spaced
# pairs, conjoint triad, quasi-sequence-order, and fixed-length
# terminal encodings). Retained as general-purpose descriptors.
# ===================================================================

# Chou's 7 conjoint-triad / physicochemical residue groups
GROUPS7 = ["AGV", "ILFP", "YMTS", "HNQW", "RK", "DE", "C"]
G7 = {a: i for i, g in enumerate(GROUPS7) for a in g}
# 5 grouped classes used for GAAC / GDPC / CKSAAGP
GROUPS5 = {"aliphatic": "GAVLMI", "aromatic": "FYW", "postivecharge": "KRH",
           "negativecharge": "DE", "uncharge": "STCPNQ"}
G5 = {a: i for i, (_, g) in enumerate(GROUPS5.items()) for a in g}

BLOSUM62 = {
 'A':[4,-1,-2,-2,0,-1,-1,0,-2,-1,-1,-1,-1,-2,-1,1,0,-3,-2,0],
 'R':[-1,5,0,-2,-3,1,0,-2,0,-3,-2,2,-1,-3,-2,-1,-1,-3,-2,-3],
 'N':[-2,0,6,1,-3,0,0,0,1,-3,-3,0,-2,-3,-2,1,0,-4,-2,-3],
 'D':[-2,-2,1,6,-3,0,2,-1,-1,-3,-4,-1,-3,-3,-1,0,-1,-4,-3,-3],
 'C':[0,-3,-3,-3,9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
 'Q':[-1,1,0,0,-3,5,2,-2,0,-3,-2,1,0,-3,-1,0,-1,-2,-1,-2],
 'E':[-1,0,0,2,-4,2,5,-2,0,-3,-3,1,-2,-3,-1,0,-1,-3,-2,-2],
 'G':[0,-2,0,-1,-3,-2,-2,6,-2,-4,-4,-2,-3,-3,-2,0,-2,-2,-3,-3],
 'H':[-2,0,1,-1,-3,0,0,-2,8,-3,-3,-1,-2,-1,-2,-1,-2,-2,2,-3],
 'I':[-1,-3,-3,-3,-1,-3,-3,-4,-3,4,2,-3,1,0,-3,-2,-1,-3,-1,3],
 'L':[-1,-2,-3,-4,-1,-2,-3,-4,-3,2,4,-2,2,0,-3,-2,-1,-2,-1,1],
 'K':[-1,2,0,-1,-3,1,1,-2,-1,-3,-2,5,-1,-3,-1,0,-1,-3,-2,-2],
 'M':[-1,-1,-2,-3,-1,0,-2,-3,-2,1,2,-1,5,0,-2,-1,-1,-1,-1,1],
 'F':[-2,-3,-3,-3,-2,-3,-3,-3,-1,0,0,-3,0,6,-4,-2,-2,1,3,-1],
 'P':[-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4,7,-1,-1,-4,-3,-2],
 'S':[1,-1,1,0,-1,0,0,0,-1,-2,-2,0,-1,-2,-1,4,1,-3,-2,-2],
 'T':[0,-1,0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1,1,5,-2,-2,0],
 'W':[-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1,1,-4,-3,-2,11,2,-3],
 'Y':[-2,-2,-2,-3,-2,-1,-2,-3,2,-1,-1,-2,-1,3,-3,-2,-2,2,7,-1],
 'V':[0,-3,-3,-3,-1,-2,-2,-3,-3,3,1,-2,1,-1,-2,-2,0,-3,-1,4]}

# Z-scales (Sandberg et al. 1998): 5 principal physicochemical descriptors
ZSCALE = {
 'A':[0.24,-2.32,0.60,-0.14,1.30], 'R':[3.52,2.50,-3.50,1.99,-0.17],
 'N':[3.05,1.62,1.04,-1.15,1.61],  'D':[3.98,0.93,1.93,-2.46,0.75],
 'C':[0.84,-1.67,3.71,0.18,-2.65], 'Q':[1.75,0.50,-1.44,-1.34,0.66],
 'E':[3.11,0.26,-0.11,-3.04,-0.25],'G':[2.05,-4.06,0.36,-0.82,-0.38],
 'H':[2.47,1.95,0.26,3.90,0.09],   'I':[-3.89,-1.73,-1.71,-0.84,0.26],
 'L':[-4.28,-1.30,-1.49,-0.72,0.84],'K':[2.29,0.89,-2.49,1.49,0.31],
 'M':[-2.85,-0.22,0.47,1.94,-0.98],'F':[-4.22,1.94,1.06,0.54,-0.62],
 'P':[-1.66,0.27,1.84,0.70,2.00],  'S':[2.39,-1.07,1.15,-1.39,0.67],
 'T':[0.75,-2.18,-1.12,-1.46,-0.40],'W':[-4.36,3.94,0.59,3.44,-1.59],
 'Y':[-2.54,2.44,0.43,0.04,-1.47], 'V':[-2.59,-2.64,-1.54,-0.85,-0.02]}


def dde(seqs):
    """Dipeptide deviation from expected mean (400D)."""
    codons = dict(A=4,C=2,D=2,E=2,F=2,G=4,H=2,I=3,K=2,L=6,M=1,N=2,
                  P=4,Q=2,R=6,S=6,T=4,V=4,W=1,Y=2)
    tm = np.array([[codons[a]/61 * codons[b]/61 for b in AA] for a in AA]).ravel()
    D = dpc(seqs)
    out = np.zeros_like(D)
    for r, s in enumerate(seqs):
        n = max(len(s) - 1, 1)
        tv = tm * (1 - tm) / n
        out[r] = (D[r] - tm) / np.sqrt(tv + 1e-12)
    return out.astype(np.float32)


def gaac(seqs):
    """Grouped amino-acid composition (5D)."""
    X = np.zeros((len(seqs), 5), dtype=np.float32)
    for r, s in enumerate(seqs):
        for c in s:
            X[r, G5[c]] += 1
        X[r] /= len(s)
    return X


def gdpc(seqs):
    """Grouped dipeptide composition (25D)."""
    X = np.zeros((len(seqs), 25), dtype=np.float32)
    for r, s in enumerate(seqs):
        n = max(len(s) - 1, 1)
        for i in range(len(s) - 1):
            X[r, G5[s[i]] * 5 + G5[s[i + 1]]] += 1
        X[r] /= n
    return X


def cksaagp(seqs, gap=3):
    """Composition of k-spaced amino-acid group pairs (25 * (gap+1) D)."""
    X = np.zeros((len(seqs), 25 * (gap + 1)), dtype=np.float32)
    for r, s in enumerate(seqs):
        for g in range(gap + 1):
            n = max(len(s) - g - 1, 1)
            off = g * 25
            for i in range(len(s) - g - 1):
                X[r, off + G5[s[i]] * 5 + G5[s[i + g + 1]]] += 1
            X[r, off:off + 25] /= n
    return X


def ksc(seqs, gap=2):
    """k-spaced conjoint triad over Chou's 7 groups (343 * (gap+1) D, gap=0 used)."""
    X = np.zeros((len(seqs), 343), dtype=np.float32)
    for r, s in enumerate(seqs):
        n = max(len(s) - 2, 1)
        for i in range(len(s) - 2):
            X[r, G7[s[i]] * 49 + G7[s[i + 1]] * 7 + G7[s[i + 2]]] += 1
        X[r] /= n
    return X


def qso(seqs, lag=5):
    """Quasi-sequence-order using a Schneider-Wrede-style distance from Z-scales."""
    Z = np.array([ZSCALE[a] for a in AA])
    Dm = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    Dm /= Dm.max()
    out = []
    for s in seqs:
        n = len(s)
        idx = [IDX[c] for c in s]
        tau = []
        for l in range(1, lag + 1):
            tau.append(float(sum(Dm[idx[i], idx[i + l]] ** 2 for i in range(n - l))) if n > l else 0.0)
        tau = np.array(tau)
        comp = np.array([s.count(a) for a in AA], dtype=float)
        w = 0.1
        den = comp.sum() + w * tau.sum()
        out.append(np.concatenate([comp / den, w * tau / den]))
    return np.array(out, dtype=np.float32)


def _terminal10(s, k=5):
    """The mother paper's fixed-length trick: 5 N-terminal + 5 C-terminal residues."""
    if len(s) >= 2 * k:
        return s[:k] + s[-k:]
    return (s + "A" * (2 * k - len(s)))[:2 * k]


def binary_enc(seqs):
    """One-hot encoding of the 10 terminal residues (200D)."""
    X = np.zeros((len(seqs), 200), dtype=np.float32)
    for r, s in enumerate(seqs):
        for i, c in enumerate(_terminal10(s)):
            X[r, i * 20 + IDX[c]] = 1
    return X


def blosum_enc(seqs):
    """BLOSUM62 rows for the 10 terminal residues (200D)."""
    return np.array([[v for c in _terminal10(s) for v in BLOSUM62[c]]
                     for s in seqs], dtype=np.float32)


def zscale_enc(seqs):
    """Z-scales for the 10 terminal residues (50D)."""
    return np.array([[v for c in _terminal10(s) for v in ZSCALE[c]]
                     for s in seqs], dtype=np.float32)




# ===================================================================
# BIOPHYS block (Phase 4). Pure sequence physicochemistry: secondary
# structure propensity, ionisation, aliphatic and amphipathic indices.
#
# PROVENANCE SAFETY: every value below is a function of amino-acid
# composition and order only. Nothing references a parent protein, a
# database identifier, or a motif drawn from insulin / casein /
# lactoglobulin, so this block cannot reconstruct the layer-2 label by
# provenance rather than function.
# ===================================================================

# Chou-Fasman conformational parameters
CF_HELIX = dict(A=1.42,R=0.98,N=0.67,D=1.01,C=0.70,Q=1.11,E=1.51,G=0.57,H=1.00,
                I=1.08,L=1.21,K=1.16,M=1.45,F=1.13,P=0.57,S=0.77,T=0.83,W=1.08,
                Y=0.69,V=1.06)
CF_SHEET = dict(A=0.83,R=0.93,N=0.89,D=0.54,C=1.19,Q=1.10,E=0.37,G=0.75,H=0.87,
                I=1.60,L=1.30,K=0.74,M=1.05,F=1.38,P=0.55,S=0.75,T=1.19,W=1.37,
                Y=1.47,V=1.70)
CF_TURN  = dict(A=0.66,R=0.95,N=1.56,D=1.46,C=1.19,Q=0.98,E=0.74,G=1.56,H=0.95,
                I=0.47,L=0.59,K=1.01,M=0.60,F=0.60,P=1.52,S=1.43,T=0.96,W=0.96,
                Y=1.14,V=0.50)
# EMBOSS pKa values
PKA_POS = dict(K=10.8, R=12.5, H=6.5)
PKA_NEG = dict(D=3.9, E=4.1, C=8.5, Y=10.1)
PKA_NTERM, PKA_CTERM = 8.6, 3.6
# Radzicka & Wolfenden solubility (kcal/mol), for the Boman index
BOMAN = dict(A=-0.5,R=3.0,N=0.2,D=3.0,C=-1.0,Q=0.2,E=3.0,G=0.0,H=-0.5,I=-1.8,
             L=-1.8,K=3.0,M=-1.3,F=-2.5,P=0.0,S=0.3,T=-0.4,W=-3.4,Y=-2.3,V=-1.5)


def net_charge(s, ph=7.4):
    """Henderson-Hasselbalch net charge at a given pH."""
    pos = 1.0 / (1.0 + 10 ** (ph - PKA_NTERM))
    for a, pk in PKA_POS.items():
        pos += s.count(a) / (1.0 + 10 ** (ph - pk))
    neg = 1.0 / (1.0 + 10 ** (PKA_CTERM - ph))
    for a, pk in PKA_NEG.items():
        neg += s.count(a) / (1.0 + 10 ** (pk - ph))
    return pos - neg


def isoelectric_point(s, lo=0.0, hi=14.0, tol=1e-3):
    """pH at which net charge is zero, by bisection."""
    for _ in range(60):
        mid = (lo + hi) / 2
        c = net_charge(s, mid)
        if abs(c) < tol:
            return mid
        if c > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _moment(h, angle_deg, window=None):
    """Eisenberg hydrophobic moment; if window is set, return the maximum
    moment over all windows of that length."""
    ang = np.deg2rad(angle_deg)
    n = len(h)
    if window is None or window >= n:
        k = np.arange(n)
        return float(np.sqrt((h * np.cos(k * ang)).sum() ** 2 +
                             (h * np.sin(k * ang)).sum() ** 2) / n)
    best = 0.0
    for i in range(n - window + 1):
        seg = h[i:i + window]
        k = np.arange(window)
        m = np.sqrt((seg * np.cos(k * ang)).sum() ** 2 +
                    (seg * np.sin(k * ang)).sum() ** 2) / window
        best = max(best, float(m))
    return best


def biophys(seqs):
    """13-dimensional biophysical block."""
    out = []
    for s in seqs:
        n = len(s)
        h = np.array([HYD[c] for c in s])
        ph_helix = np.mean([CF_HELIX[c] for c in s])
        ph_sheet = np.mean([CF_SHEET[c] for c in s])
        ph_turn = np.mean([CF_TURN[c] for c in s])
        q74 = net_charge(s, 7.4)
        pi = isoelectric_point(s)
        # aliphatic index (Ikai)
        ali = (100.0 / n) * (s.count("A") + 2.9 * s.count("V") +
                             3.9 * (s.count("I") + s.count("L")))
        boman = sum(BOMAN[c] for c in s) / n
        out.append([
            ph_helix, ph_sheet, ph_turn,
            ph_helix / (ph_sheet + 1e-6),           # helix/sheet preference ratio
            q74, q74 / n, pi, ali, boman,
            _moment(h, 100.0),                       # global alpha-helical moment
            _moment(h, 100.0, window=11),            # max 11-residue helical moment
            _moment(h, 180.0),                       # beta-strand moment
            float(np.std(h)),                        # hydropathy dispersion
        ])
    return np.array(out, dtype=np.float32)


BIOPHYS_NAMES = ["helix_prop", "sheet_prop", "turn_prop", "helix_sheet_ratio",
                 "net_charge_pH7.4", "charge_density_pH7.4", "isoelectric_point",
                 "aliphatic_index", "boman_index", "moment_helix",
                 "moment_helix_max11", "moment_sheet", "hydropathy_sd"]
