import os

import numpy as np
import torch

from . import crnn as M

HERE = os.path.dirname(os.path.abspath(__file__))
FLIP_MARGIN = 0.035
CONF_GATE = 0.98


def decode_detail(lp):
    p = lp.exp().detach().cpu().numpy()
    out = []
    for b in range(p.shape[1]):
        a = p[:, b].argmax(-1)
        s, pr, t = [], [], 0
        while t < len(a):
            if a[t] != 0:
                k = t
                while k + 1 < len(a) and a[k + 1] == a[t]:
                    k += 1
                s.append(str(a[t] - 1))
                pr.append(float(p[t:k + 1, b, a[t]].max()))
                t = k + 1
            else:
                t += 1
        out.append(("".join(s), pr))
    return out


ID_LENGTH = 9


def constrained_decode(lp_col, length=ID_LENGTH):
    lp = np.asarray(lp_col, dtype=np.float64)
    T = lp.shape[0]
    NEG = -1e18
    S = np.full((length + 1, 11), NEG)
    S[0, 0] = lp[0, 0]
    for d in range(1, 11):
        S[1, d] = lp[0, d]
    back = []
    for t in range(1, T):
        N = np.full_like(S, NEG)
        B = np.zeros((length + 1, 11, 2), dtype=np.int64)
        for k in range(length + 1):
            for s in range(11):
                v = S[k, s]
                if v <= NEG / 2:
                    continue
                c = v + lp[t, 0]
                if c > N[k, 0]:
                    N[k, 0] = c
                    B[k, 0] = (k, s)
                for d in range(1, 11):
                    kk = k if s == d else k + 1
                    if kk > length:
                        continue
                    c = v + lp[t, d]
                    if c > N[kk, d]:
                        N[kk, d] = c
                        B[kk, d] = (k, s)
        S = N
        back.append(B)
    end = max(range(11), key=lambda s: S[length, s])
    if S[length, end] <= NEG / 2:
        return None
    path = []
    k, s = length, end
    for t in range(T - 1, 0, -1):
        path.append((k, s))
        k, s = back[t - 1][k, s]
    path.append((k, s))
    path.reverse()
    p = np.exp(lp)
    runs = {}
    for t, (k, s) in enumerate(path):
        if s != 0:
            runs.setdefault(k, []).append((t, s))
    digits, probs = [], []
    for k in sorted(runs):
        digits.append(str(runs[k][0][1] - 1))
        probs.append(float(max(p[t, s] for t, s in runs[k])))
    return "".join(digits), probs


def decode_both(lp):
    out = []
    free = M.decode(lp)
    detail = decode_detail(lp)
    for i in range(lp.shape[1]):
        v = constrained_decode(lp[:, i].numpy())
        if v is None:
            out.append((free[i][0], free[i][1], detail[i][1]))
        else:
            out.append((v[0], float(np.mean(v[1])), v[1]))
    return out


class CrnnEnsemble:
    def __init__(self, weights_dir=None, device="cpu", seeds=(0, 1, 2)):
        weights_dir = weights_dir or os.path.join(HERE, "weights")
        self.device = device
        self.nets = []
        for s in seeds:
            net = M.CRNN().to(device)
            net.load_state_dict(torch.load(os.path.join(weights_dir, f"reader_seed{s}.pt"), map_location=device))
            net.eval()
            self.nets.append(net)

    @torch.no_grad()
    def read(self, rgb):
        x = M.to_tensor([M.prep_array(rgb), M.prep_array(rgb[::-1, ::-1].copy())]).to(self.device)
        reads = []
        for net in self.nets:
            lp = net(x).float().cpu()
            (s0, c0, p0), (s1, c1, p1) = decode_both(lp)
            reads.append((s1, c1, p1) if c1 > c0 + FLIP_MARGIN else (s0, c0, p0))
        texts = [r[0] for r in reads]
        confs = [r[1] for r in reads]
        bi = max(range(len(reads)), key=lambda k: reads[k][1])
        return {"digits": reads[bi][0], "conf": float(min(confs)), "unanimous": len(set(texts)) == 1,
                "reads": texts, "digit_conf": [round(v, 3) for v in reads[bi][2]]}
