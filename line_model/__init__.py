import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from scipy.ndimage import uniform_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
H, W = 96, 384
LO, HI = 0.05, 0.95
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def orient(crop):
    x = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = cv2.GaussianBlur(x[..., 1], (0, 0), 1.5)
    L = cv2.GaussianBlur(x[..., 0], (0, 0), 1.5)
    h, w = a.shape
    red = a - np.median(a) + 0.3 * (np.median(L) - L)
    pc = uniform_filter1d(np.sort(red, 0)[-max(5, h // 4):].mean(0), 15)
    cx = int(np.argmax(pc[40:w - 40])) + 40
    if cx > w / 2:
        crop = crop[:, ::-1].copy()
        cx = w - 1 - cx
    return crop, cx


def strip(crop):
    cr, cx = orient(crop)
    h, w = cr.shape[:2]
    x0 = max(0, int(cx - 0.10 * w))
    x1 = min(w, int(cx + 0.75 * w))
    s = cv2.resize(cr[:, x0:x1], (W, H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(s, cv2.COLOR_BGR2RGB)


def make_net(kind="r18"):
    if kind == "eff":
        m = torchvision.models.efficientnet_b0()
        m.classifier[1] = nn.Linear(1280, 1)
    else:
        m = torchvision.models.resnet18()
        m.fc = nn.Linear(512, 1)
    return m


class LineEnsemble:
    def __init__(self, weights_dir=None, device="cpu", kinds=("eff", "r18"), seeds=(0, 1, 2)):
        weights_dir = weights_dir or os.path.join(HERE, "weights")
        self.device = device
        self.nets = []
        for kind in kinds:
            for s in seeds:
                net = make_net(kind)
                net.load_state_dict(torch.load(os.path.join(weights_dir, f"{kind}_seed{s}.pt"), map_location=device))
                self.nets.append(net.to(device).eval())

    @torch.no_grad()
    def prob_positive(self, crop):
        x = torch.tensor(strip(crop)[None]).permute(0, 3, 1, 2).float() / 255
        x = ((x - MEAN) / STD).to(self.device)
        return float(np.mean([torch.sigmoid(n(x)).item() for n in self.nets]))

    @staticmethod
    def control_position(crop):
        x = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        a = cv2.GaussianBlur(x[..., 1], (0, 0), 1.5)
        L = cv2.GaussianBlur(x[..., 0], (0, 0), 1.5)
        h, w = a.shape
        red = a - np.median(a) + 0.3 * (np.median(L) - L)
        pc = uniform_filter1d(np.sort(red, 0)[-max(5, h // 4):].mean(0), 15)
        return (int(np.argmax(pc[40:w - 40])) + 40) / w

    @staticmethod
    def decide(p, lo=LO, hi=HI):
        return "Positive" if p >= hi else ("Negative" if p <= lo else "Review")
