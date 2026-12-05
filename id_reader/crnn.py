"""Small CRNN + CTC whole-ID reader, trained from scratch (no pretrained weights)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2

H, W = 64, 256          # network input; 4x width downsampling -> T = 64 time steps (9 digits need >= 18)


def prep_array(rgb):
    """uint8 HxWx3 crop -> float32 (H,W): min-channel (dark for black/blue/red ink), resized to height 64, standardised, left-aligned."""
    g = rgb.min(axis=2).astype(np.float32)
    h, w = g.shape; s = H / h
    nw = min(W, max(8, int(round(w * s))))
    g = cv2.resize(g, (nw, H), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    g = (g - g.mean()) / (g.std() + 1e-3)
    out = np.zeros((H, W), np.float32); out[:, :nw] = g
    return out


def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class CRNN(nn.Module):
    def __init__(self, nclass=11, hid=128):
        super().__init__()
        self.cnn = nn.Sequential(block(1, 32), nn.MaxPool2d(2, 2), block(32, 64), nn.MaxPool2d(2, 2),
                                 block(64, 128), block(128, 128), nn.MaxPool2d((2, 1), (2, 1)),
                                 block(128, 256), block(256, 256), nn.MaxPool2d((2, 1), (2, 1)))     # (B,256,4,64)
        self.rnn = nn.LSTM(256, hid, num_layers=2, bidirectional=True, batch_first=True, dropout=0.25)
        self.drop = nn.Dropout(0.25); self.fc = nn.Linear(2 * hid, nclass)

    def forward(self, x):                      # x (B,1,H,W) -> log-probs (T,B,C)
        f = self.cnn(x).mean(2).permute(0, 2, 1)    # (B,T,256)
        o, _ = self.rnn(f)
        return F.log_softmax(self.fc(self.drop(o)), -1).permute(1, 0, 2)


def ctc_loss(lp, labels):
    """labels: list of digit strings."""
    T, B, _ = lp.shape
    tg = torch.tensor([int(c) + 1 for s in labels for c in s], dtype=torch.long)
    ln = torch.tensor([len(s) for s in labels], dtype=torch.long)
    return F.ctc_loss(lp.float().cpu(), tg, torch.full((B,), T, dtype=torch.long), ln, blank=0, zero_infinity=True)


def decode(lp):
    """greedy CTC -> list of (digit string, confidence). confidence = mean over emitted digits of the peak probability of its run."""
    p = lp.exp().detach().cpu().numpy()          # (T,B,C)
    out = []
    for b in range(p.shape[1]):
        a = p[:, b].argmax(-1); s = []; confs = []; t = 0
        while t < len(a):
            if a[t] != 0:
                k = t
                while k + 1 < len(a) and a[k + 1] == a[t]: k += 1
                s.append(str(a[t] - 1)); confs.append(float(p[t:k + 1, b, a[t]].max())); t = k + 1
            else: t += 1
        out.append(("".join(s), float(np.mean(confs)) if confs else 0.0))
    return out


def to_tensor(arrs): return torch.from_numpy(np.stack(arrs))[:, None]
