import argparse
import ctypes.util
import glob
import os
import re

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import label, median_filter, uniform_filter1d

if not getattr(ctypes.util.find_library, "_typhidot_patched", False):
    _orig_find_library = ctypes.util.find_library

    def _find_library(name):
        found = _orig_find_library(name)
        if found or name != "zbar":
            return found
        for pattern in ("/opt/homebrew/lib/libzbar*.dylib", "/usr/local/lib/libzbar*.dylib"):
            hits = sorted(glob.glob(pattern))
            if hits:
                return hits[0]
        return None

    _find_library._typhidot_patched = True
    ctypes.util.find_library = _find_library

try:
    from pyzbar.pyzbar import ZBarSymbol
    from pyzbar.pyzbar import decode as zbar_decode
    HAVE_ZBAR = True
except Exception:
    HAVE_ZBAR = False

try:
    import zxingcpp
    HAVE_ZXING = True
except Exception:
    HAVE_ZXING = False

IMG_EXT = (".jpg", ".jpeg", ".png", ".jfif")
W_STD = 1000
G_RANGE = (0.17, 0.33)
M_RANGE = (0.37, 0.63)
C_MIN = 3.0
FAINT = 1.2
CALL_FAINT = 1.6
STRONG = 3.0
EDGE_LO = 0.15
EDGE_HI = 0.85
BC_ANGLES = (0, 90, 180, 270, 10, -10, 20, -20)
CONFUSE = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "|": "1", "i": "1",
                         "Z": "2", "z": "2", "S": "5", "s": "5", "B": "8", "g": "9", "q": "9"})

TABLE = {
    ("absent", "absent"): ("Negative", "C only: no IgG or IgM line"),
    ("absent", "present"): ("Positive", "C + IgM: IgM line present"),
    ("present", "absent"): ("Positive", "C + IgG: IgG line present"),
    ("present", "present"): ("Positive", "C + IgG + IgM: IgG and IgM lines present"),
}


def digits_of(s):
    return re.sub(r"\D", "", s or "")


def to_digits(s):
    return re.sub(r"\D", "", (s or "").translate(CONFUSE))


def expand(box, fx, fy, shape):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    H, W = shape[:2]
    return [int(max(0, x1 - fx * w)), int(max(0, y1 - fy * h)), int(min(W, x2 + fx * w)), int(min(H, y2 + fy * h))]


def contain_ratio(small, big):
    ix = max(0.0, min(small[2], big[2]) - max(small[0], big[0]))
    iy = max(0.0, min(small[3], big[3]) - max(small[1], big[1]))
    a = max(1e-6, (small[2] - small[0]) * (small[3] - small[1]))
    return ix * iy / a


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def distinct_windows(dets, min_conf=0.4, max_iou=0.3):
    keep = []
    for d in sorted((x for x in dets if x["cls"] == "result_window" and x["conf"] >= min_conf), key=lambda x: -x["conf"]):
        if all(box_iou(d["box"], k["box"]) < max_iou for k in keep):
            keep.append(d)
    return keep


SAT_MAX = 0.01
DARK_MIN = 120
BLUR_MIN = 0.0036


INK_MAX = 0.01


def window_ink(crop):
    c = cv2.resize(crop, (384, 96), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    return float(((g < 90) & (c[:, :, 0].astype(int) >= c[:, :, 2].astype(int))).mean())


def window_quality(crop):
    g = cv2.cvtColor(cv2.resize(crop, (384, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float64)
    sat = float((g >= 250).mean())
    bright = float(g.mean())
    gb = cv2.GaussianBlur(g, (0, 0), 1.0)
    blur = float(cv2.Laplacian(gb, cv2.CV_64F).var() / (gb.var() + 1e-6))
    notes = []
    if sat >= SAT_MAX:
        notes.append("glare or overexposed window")
    if bright < DARK_MIN:
        notes.append("window too dark")
    if blur < BLUR_MIN:
        notes.append("window blurry")
    return sat, bright, blur, notes


def crop_window(img, box, pad=0.06):
    x1, y1, x2, y2 = [int(v) for v in box]
    p = int(pad * max(x2 - x1, y2 - y1))
    h, w = img.shape[:2]
    c = img[max(y1 - p, 0):min(y2 + p, h), max(x1 - p, 0):min(x2 + p, w)]
    if c.shape[0] > c.shape[1]:
        c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(c, (W_STD, int(c.shape[0] * W_STD / c.shape[1])), interpolation=cv2.INTER_CUBIC)


def line_scores(crop, return_cx=False):
    x = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = cv2.GaussianBlur(x[..., 1], (0, 0), 1.5)
    L = cv2.GaussianBlur(x[..., 0], (0, 0), 1.5)
    H, W = a.shape
    red = a - np.median(a) + 0.3 * (np.median(L) - L)
    pc = uniform_filter1d(np.sort(red, 0)[-max(5, H // 4):].mean(0), 15)
    cx = int(np.argmax(pc[40:W - 40])) + 40
    col = uniform_filter1d(red[:, max(cx - 6, 0):cx + 7].mean(1), 9)
    ys = np.where(col > col.max() * 0.5)[0]
    y0, y1 = int(ys.min()), int(ys.max())
    m = int(0.15 * (y1 - y0))
    y0, y1 = y0 + m, y1 - m
    if y1 - y0 < 8:
        y0, y1 = max(y0 - 4, 0), y1 + 4
    band = uniform_filter1d(a[y0:y1 + 1, :].mean(0), 9)
    p = band - median_filter(band, size=201, mode="nearest")
    bandr = uniform_filter1d(red[y0:y1 + 1, :].mean(0), 9)
    pr = bandr - median_filter(bandr, size=201, mode="nearest")
    d = 1 if cx < W / 2 else -1

    def peak(lo_f, hi_f, prof):
        lo, hi = sorted([int(cx + d * lo_f * W), int(cx + d * hi_f * W)])
        lo, hi = max(lo, 40), min(hi, W - 40)
        if hi <= lo:
            return 0.0
        i = int(np.argmax(prof[lo:hi])) + lo
        flank = np.r_[prof[max(i - 80, 0):max(i - 30, 0)], prof[i + 30:i + 80]]
        return float(prof[i] - np.median(flank))

    out = (peak(-0.01, 0.01, pr), peak(*G_RANGE, p), peak(*M_RANGE, p))
    return out + (cx / W,) if return_cx else out


THR_K = 2.0
THR_COV = 0.5
THR_G = (0.12, 0.38)
THR_M = (0.32, 0.68)
THR_FAINT = 1.5
THR_STRONG = 4.0
THR_C_MIN = 3.0


def line_scores_thresh(crop):
    x = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = cv2.GaussianBlur(x[..., 1], (0, 0), 1.2)
    L = cv2.GaussianBlur(x[..., 0], (0, 0), 1.2)
    red = a - np.median(a) + 0.3 * (np.median(L) - L)
    H, W = red.shape
    c = red[int(0.2 * H):int(0.8 * H)]
    R = c - median_filter(c, size=(1, 151), mode="nearest")
    sigma = max(1.4826 * np.median(np.abs(R - np.median(R))), 0.25)
    mask = R > THR_K * sigma
    cov = uniform_filter1d(mask.mean(0), 3)
    lab, n = label(cov >= THR_COV)
    cands = []
    for i in range(1, n + 1):
        xs = np.where(lab == i)[0]
        if len(xs) < 3 or len(xs) > 60 or not (20 < xs.mean() < W - 20):
            continue
        cands.append((float(xs.mean()), float(R[:, xs].mean() / sigma)))
    if not cands:
        return 0.0, 0.0, 0.0
    cx, cs = max(cands, key=lambda t: t[1])
    d = 1 if cx < W / 2 else -1

    def best(rng):
        lo, hi = sorted([cx + d * rng[0] * W, cx + d * rng[1] * W])
        v = [s for x_, s in cands if lo <= x_ <= hi and x_ != cx]
        return max(v) if v else 0.0

    return cs, best(THR_G), best(THR_M)


def interpret_thresh(cs, g, m):
    gg = "strong" if g >= THR_STRONG else ("faint" if g >= THR_FAINT else "absent")
    mg = "strong" if m >= THR_STRONG else ("faint" if m >= THR_FAINT else "absent")
    if cs < THR_C_MIN:
        return {"call": "Invalid", "pattern": "no C line", "IgG": gg, "IgM": mg}
    parts = ["C"] + [n_ for n_, v in (("IgG", gg), ("IgM", mg)) if v != "absent"]
    return {"call": "Positive" if len(parts) > 1 else "Negative", "pattern": " + ".join(parts), "IgG": gg, "IgM": mg}


def grade(v, faint_cut=None):
    cut = FAINT if faint_cut is None else faint_cut
    return "strong" if v >= STRONG else ("faint" if v >= cut else "absent")


def describe_lines(call, igg, igm):
    def lab(n, v):
        return ("faint " + n) if v == "faint" else n
    seen = [(n, v) for n, v in (("IgG", igg), ("IgM", igm)) if v in ("faint", "strong")]
    names = " + ".join(lab(n, v) for n, v in seen)
    if call == "Negative":
        return "C only", "C only: no IgG or IgM line"
    if call == "Positive":
        if not seen:
            return "C + antibody line (IgG / IgM not separated)", "Line model sees an antibody line, IgG or IgM not separated: check the window"
        return "C + " + names, "Antibody line present: " + " + ".join(n for n, _ in seen)
    return None, None


def interpret(c_score, g_score, m_score):
    gg, mg = grade(g_score), grade(m_score)
    if c_score < C_MIN:
        return {"call": "Invalid", "decision": "Invalid", "pattern": "no C line", "meaning": "Control line missing, test not valid, repeat",
                "IgG": gg, "IgM": mg, "faint": False}
    cg, cm = grade(g_score, CALL_FAINT), grade(m_score, CALL_FAINT)
    key = ("absent" if cg == "absent" else "present", "absent" if cm == "absent" else "present")
    call, meaning = TABLE[key]
    parts = ["C"] + [n for n, v in (("IgG", gg), ("IgM", mg)) if v != "absent"]
    faint = "faint" in (gg, mg)
    if "strong" in (gg, mg):
        decision = "Positive"
    elif faint:
        decision = "Review"
    else:
        decision = "Negative"
    return {"call": call, "decision": decision, "pattern": " + ".join(parts) + (" (faint)" if faint else ""), "meaning": meaning,
            "IgG": gg, "IgM": mg, "faint": faint}


class TyphidotPipeline:
    def __init__(self, detector_path, use_trocr=False, trocr_path="microsoft/trocr-base-handwritten", conf=0.25, imgsz=1024, hw_backend=None, line_backend=None, hw_weights_dir=None):
        from ultralytics import YOLO
        self.model = YOLO(detector_path)
        self.names = self.model.names
        self.conf, self.imgsz = conf, imgsz
        self.trocr = None
        self.crnn = None
        self.last_hw = {}
        self.last = {}
        self.hw_backend = hw_backend or ("trocr" if use_trocr else None)
        if self.hw_backend == "crnn":
            import sys
            import torch
            here = os.path.dirname(os.path.abspath(__file__))
            if here not in sys.path:
                sys.path.insert(0, here)
            from id_reader import CrnnEnsemble
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.crnn = CrnnEnsemble(weights_dir=hw_weights_dir, device=self.device)
        self.line_net = None
        if line_backend == "cnn":
            import sys
            import torch
            here = os.path.dirname(os.path.abspath(__file__))
            if here not in sys.path:
                sys.path.insert(0, here)
            from line_model import LineEnsemble
            self.line_net = LineEnsemble(device="cuda" if torch.cuda.is_available() else "cpu")
        if self.hw_backend == "trocr":
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            self.trocr_proc = TrOCRProcessor.from_pretrained(trocr_path)
            self.trocr = VisionEncoderDecoderModel.from_pretrained(trocr_path).to(self.device).eval()

    def detect(self, img):
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        dets = []
        for b, k, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
            dets.append({"cls": self.names[k], "box": [float(v) for v in b], "conf": float(c)})
        return dets

    def pick(self, dets, cls, within=None):
        cand = [d for d in dets if d["cls"] == cls]
        if within is not None:
            inside = [d for d in cand if contain_ratio(d["box"], within) > 0.6]
            cand = inside or cand
        return max(cand, key=lambda d: d["conf"]) if cand else None

    def decode_barcode(self, img, box):
        if not (HAVE_ZBAR or HAVE_ZXING):
            return ""
        x1, y1, x2, y2 = expand(box, 0.08, 0.20, img.shape)
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return ""
        from PIL import Image
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        up = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        variants = (gray, up, cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(up))
        if HAVE_ZBAR:
            syms = [ZBarSymbol.CODE128, ZBarSymbol.CODE39, ZBarSymbol.CODE93, ZBarSymbol.I25]
            for g in variants:
                pil = Image.fromarray(g)
                for ang in BC_ANGLES:
                    out = zbar_decode(pil if ang == 0 else pil.rotate(ang, expand=True, fillcolor=255), symbols=syms)
                    for o in out:
                        d = digits_of(o.data.decode("utf-8", "ignore"))
                        if len(d) >= 6:
                            return d
        if HAVE_ZXING:
            for g in variants:
                for ang in BC_ANGLES:
                    gg = g if ang == 0 else np.array(Image.fromarray(g).rotate(ang, expand=True, fillcolor=255))
                    for r in zxingcpp.read_barcodes(gg, try_rotate=True, try_downscale=True, try_invert=True):
                        d = digits_of(r.text)
                        if len(d) >= 6:
                            return d
        return self.decode_barcode_rescue(img, box)

    def decode_barcode_rescue(self, img, box):
        if not HAVE_ZXING:
            return ""
        from PIL import Image
        x1, y1, x2, y2 = expand(box, 0.05, 0.0, img.shape)
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return ""
        g0 = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        h0 = g0.shape[0]

        def rot(g, a):
            h, w = g.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1)
            c, s = abs(M[0, 0]), abs(M[0, 1])
            nw, nh = int(h * s + w * c), int(h * c + w * s)
            M[0, 2] += nw / 2 - w / 2
            M[1, 2] += nh / 2 - h / 2
            return cv2.warpAffine(g, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=255)

        def shear(g, k):
            h, w = g.shape
            M = np.float32([[1, k, -k * h / 2], [0, 1, 0]])
            return cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        for top, bot in ((0.1, 0.7), (0.0, 0.75), (0.0, 1.0)):
            g = g0[int(h0 * top):int(h0 * bot)]
            if g.size == 0:
                continue
            for sc in (2, 4):
                up = cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
                for pre in ("clahe", "unsharp", "raw"):
                    if pre == "clahe":
                        v = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(up)
                    elif pre == "unsharp":
                        v = cv2.addWeighted(up, 2.0, cv2.GaussianBlur(up, (0, 0), 3), -1.0, 0)
                    else:
                        v = up
                    for a in np.arange(-15, 16, 1.5):
                        for k in (0, -0.2, 0.2, -0.4, 0.4):
                            t = rot(v, float(a)) if a else v
                            if k:
                                t = shear(t, k)
                            t = cv2.copyMakeBorder(t, 30, 30, 60, 60, cv2.BORDER_CONSTANT, value=int(np.median(t)))
                            for r in zxingcpp.read_barcodes(t, try_rotate=True, try_downscale=True, try_invert=True):
                                d = digits_of(r.text)
                                if len(d) >= 6:
                                    return d
        return ""

    def read_handwritten(self, img, box):
        if self.crnn is not None:
            h, w = img.shape[:2]
            x1, y1, x2, y2 = box
            s = 2048.0 / max(h, w)
            pad = max(int(12 / s), int(0.10 * max(x2 - x1, y2 - y1)))
            crop = img[max(0, int(y1) - pad):min(h, int(y2) + pad), max(0, int(x1) - pad):min(w, int(x2) + pad)]
            if crop.size == 0:
                self.last_hw = {"digits": "", "conf": 0.0, "unanimous": False, "reads": []}
                return "", 0.0
            rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            self.last_hw = self.crnn.read(rgb)
            if crop.shape[0] > 1.3 * crop.shape[1]:
                best = self.last_hw
                for code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
                    alt = self.crnn.read(np.ascontiguousarray(cv2.rotate(rgb, code)))
                    if alt["conf"] * min(1.0, len(alt["digits"]) / 9) > best["conf"] * min(1.0, len(best["digits"]) / 9):
                        best = alt
                self.last_hw = best
            return self.last_hw["digits"], self.last_hw["conf"]
        if self.trocr is None:
            return "", 0.0
        from PIL import Image
        x1, y1, x2, y2 = expand(box, 0.05, 0.10, img.shape)
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return "", 0.0
        h, w = crop.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        angles = [0, 180] + ([90, 270] if h > 1.5 * w else [])
        pv = self.trocr_proc(images=[pil.rotate(a, expand=True) for a in angles], return_tensors="pt").pixel_values.to(self.device)
        torch = self.torch
        with torch.no_grad():
            gen = self.trocr.generate(pv, output_scores=True, return_dict_in_generate=True, max_new_tokens=20)
        texts = self.trocr_proc.batch_decode(gen.sequences, skip_special_tokens=True)
        probs = torch.stack(gen.scores, dim=1).softmax(-1).max(-1).values
        best = None
        for i, t in enumerate(texts):
            conf = float(probs[i].mean())
            d = to_digits(t)
            score = conf * min(1.0, len(d) / 9)
            if best is None or score > best[0]:
                best = (score, d, conf)
        return best[1], best[2]

    def decide_id(self, barcode, handwritten, hw_unanimous, hw_conf, hw_boxes):
        full = len(handwritten) == 9
        if self.crnn is None:
            return ("BARCODE", barcode, "barcode") if barcode else ("NO_ID", "", "")
        if barcode and full and handwritten == barcode:
            return "AUTO_AGREE", barcode, "barcode, confirmed by handwriting"
        if barcode:
            return "REVIEW_BARCODE_UNCONFIRMED", barcode, "barcode"
        if full and hw_unanimous and hw_conf >= 0.98 and hw_boxes == 1:
            return "AUTO_HANDWRITING", handwritten, "handwriting, all 3 readers agree"
        if handwritten:
            return "REVIEW_HANDWRITING_UNSURE", "", ""
        return "NO_ID", "", ""

    @staticmethod
    def cross_check(barcode, handwritten, filename_id=""):
        ids = {k: v for k, v in (("barcode", barcode), ("handwritten", handwritten), ("filename", filename_id)) if len(v) >= 6}
        if len(ids) < 2:
            return "unverified", "fewer than two IDs could be read"
        vals = list(ids.values())
        if len(set(vals)) == 1:
            return "match", "all readable IDs agree"
        if barcode and filename_id and barcode == filename_id:
            return "match_barcode_filename", "barcode and filename agree, handwritten ID differs"
        return "mismatch", "readable IDs disagree: " + ", ".join(f"{k}={v}" for k, v in ids.items())

    def process(self, path, draw=None):
        img = cv2.imread(path)
        fname = os.path.basename(path)
        m = re.match(r"(\d{6,9})", fname)
        fid = m.group(1) if m else ""
        row = {"file": fname, "filename_id": fid, "call": "No window found", "decision": "Review", "pattern": "", "meaning": "", "IgG": "", "IgM": "",
               "cnn_p": np.nan, "call_rule": "", "decision_rule": "", "call_thr": "", "pattern_thr": "", "C_thr": np.nan, "IgG_thr": np.nan, "IgM_thr": np.nan, "C_score": np.nan, "IgG_score": np.nan, "IgM_score": np.nan, "window_conf": np.nan, "flag": "",
               "barcode_id": "", "handwritten_id": "", "hw_conf": np.nan, "hw_unanimous": "", "hw_reads": "", "n_windows": 0, "n_cassettes": 0, "n_cards": 0, "hw_boxes": 0, "id_check": "", "id_note": "", "id_decision": "", "specimen_id": "", "specimen_id_source": "", "needs_review": True, "final_result": "Review", "final_reason": "", "win_sat": np.nan, "win_bright": np.nan, "win_blur": np.nan, "win_ink": np.nan, "quality_note": ""}
        if img is None:
            row["flag"] = "unreadable image"
            return row
        dets = self.detect(img)
        row["n_windows"] = sum(d["cls"] == "result_window" for d in dets)
        row["n_cassettes"] = sum(d["cls"] == "test_cassette" for d in dets)
        cas = self.pick(dets, "test_cassette")
        win = self.pick(dets, "result_window", cas["box"] if cas else None)
        rotated = ""
        if win is None:
            best = None
            for name, code in (("rotated 90 clockwise", cv2.ROTATE_90_CLOCKWISE), ("rotated 90 counter-clockwise", cv2.ROTATE_90_COUNTERCLOCKWISE)):
                img2 = cv2.rotate(img, code)
                dets2 = self.detect(img2)
                cas2 = self.pick(dets2, "test_cassette")
                win2 = self.pick(dets2, "result_window", cas2["box"] if cas2 else None)
                if win2 is not None and (best is None or win2["conf"] > best[3]["conf"]):
                    best = (name, img2, dets2, win2, cas2)
            if best is not None:
                rotated, img, dets, win, cas = best[0], best[1], best[2], best[3], best[4]
                row["n_windows"] = sum(d["cls"] == "result_window" for d in dets)
                row["n_cassettes"] = sum(d["cls"] == "test_cassette" for d in dets)
        row["n_cards"] = len(distinct_windows(dets))
        if win is None:
            row["flag"] = "result window not detected: retake or review"
        else:
            sat, bright, blur, qnotes = window_quality(crop_window(img, win["box"]))
            row.update({"win_sat": round(sat, 3), "win_bright": round(bright, 1), "win_blur": round(blur, 4), "win_ink": round(window_ink(crop_window(img, win["box"])), 4), "quality_note": "; ".join(qnotes)})
            if qnotes:
                row["flag"] = "photo quality: " + ", ".join(qnotes)
            cs, g, mm, cxf = line_scores(crop_window(img, win["box"]), return_cx=True)
            r = interpret(cs, g, mm)
            row.update({"call": r["call"], "decision": r["decision"], "pattern": r["pattern"], "meaning": r["meaning"], "IgG": r["IgG"], "IgM": r["IgM"],
                        "C_score": round(cs, 2), "IgG_score": round(g, 2), "IgM_score": round(mm, 2), "window_conf": round(win["conf"], 2)})
            if r["faint"]:
                row["flag"] = (row["flag"] + "; " if row["flag"] else "") + "faint line: manual review"
            if rotated:
                row["flag"] = (row["flag"] + "; " if row["flag"] else "") + "photo " + rotated + " to find the window"
            if self.line_net is not None:
                row["call_rule"], row["decision_rule"] = row["call"], row["decision"]
                pp = self.line_net.prob_positive(crop_window(img, win["box"]))
                row["cnn_p"] = round(pp, 3)
                if r["decision"] != "Invalid":
                    cd = self.line_net.decide(pp)
                    row["call"] = "Positive" if pp >= 0.5 else "Negative"
                    if cd == "Review":
                        row["decision"] = "Review"
                        row["flag"] = (row["flag"] + "; " if row["flag"] else "") + "line model uncertain: manual review"
                    elif r["decision"] in ("Positive", "Negative") and r["decision"] != cd:
                        row["decision"] = "Review"
                        row["flag"] = (row["flag"] + "; " if row["flag"] else "") + "line model and profile reader disagree: manual review"
                    else:
                        row["decision"] = cd
                    if row["call"] == "Positive" and r["call"] == "Negative":
                        row["meaning"] = "Line model sees an antibody line, IgG or IgM not separated: check the window"
                    elif row["call"] == "Negative" and r["call"] == "Positive":
                        row["meaning"] = "Line model sees no clear antibody line, profile reader did: check the window"
            if cxf < EDGE_LO or cxf > EDGE_HI:
                row["flag"] = (row["flag"] + "; " if row["flag"] else "") + "control line found near the strip edge: check the window"
                if row["decision"] in ("Positive", "Negative"):
                    row["decision"] = "Review"
            tc, tg, tm = line_scores_thresh(crop_window(img, win["box"]))
            rt = interpret_thresh(tc, tg, tm)
            row.update({"call_thr": rt["call"], "pattern_thr": rt["pattern"], "C_thr": round(tc, 2), "IgG_thr": round(tg, 2), "IgM_thr": round(tm, 2)})
            if row["call"] != rt["call"]:
                row["flag"] = (row["flag"] + "; " if row["flag"] else "") + "two readers disagree: manual review"
            if row["call"] in ("Positive", "Negative"):
                pat, mean = describe_lines(row["call"], row["IgG"], row["IgM"])
                row["pattern"] = pat
                if not row["meaning"].startswith(("Line model sees",)):
                    row["meaning"] = mean
        bc = self.pick(dets, "barcode")
        hw = self.pick(dets, "handwritten_id", cas["box"] if cas else None)
        row["barcode_id"] = self.decode_barcode(img, bc["box"]) if bc else ""
        if hw:
            row["handwritten_id"], row["hw_conf"] = self.read_handwritten(img, hw["box"])
            if self.crnn is not None:
                row["hw_unanimous"] = bool(self.last_hw.get("unanimous"))
                row["hw_reads"] = "|".join(self.last_hw.get("reads", []))
        if row["n_windows"] > 1 or row["n_cassettes"] > 1:
            row["flag"] = (row["flag"] + "; " if row["flag"] else "") + "more than one window or cassette: check the right one was read"
        row["id_check"], row["id_note"] = self.cross_check(row["barcode_id"], row["handwritten_id"], fid)
        row["hw_boxes"] = sum(d["cls"] == "handwritten_id" for d in dets)
        row["id_decision"], row["specimen_id"], row["specimen_id_source"] = self.decide_id(
            row["barcode_id"], row["handwritten_id"], row["hw_unanimous"] is True, row["hw_conf"] if row["hw_conf"] == row["hw_conf"] else 0.0, row["hw_boxes"])
        if row["n_cards"] > 1:
            row["decision"] = "Review"
            row["flag"] = (row["flag"] + "; " if row["flag"] else "") + "several cards in the photo: check which card was read"
        row["needs_review"] = row["decision"] in ("Review", "Invalid") or not row["id_decision"].startswith(("AUTO", "BARCODE"))
        row["final_result"], row["final_reason"] = final_result(row)
        self.last = {"img": img, "dets": dets, "win": win, "cas": cas, "bc": bc, "hw": hw}
        if draw:
            self.draw(img, dets, row, os.path.join(draw, fname.rsplit(".", 1)[0] + ".jpg"))
        return row

    def annotated_rgb(self, row):
        ex = self.last
        im = ex["img"].copy()
        t = max(3, im.shape[1] // 350)
        for key, color in (("cas", (0, 200, 0)), ("win", (0, 0, 255)), ("bc", (255, 140, 0)), ("hw", (255, 120, 0))):
            d = ex.get(key)
            if d:
                x1, y1, x2, y2 = [int(v) for v in d["box"]]
                cv2.rectangle(im, (x1, y1), (x2, y2), color, t if key != "win" else t + 1)
        label = row["final_result"].upper()
        cv2.putText(im, label, (20, 20 + int(im.shape[1] / 18)), cv2.FONT_HERSHEY_SIMPLEX, im.shape[1] / 1100, (0, 0, 255) if label != "REVIEW" else (0, 140, 255), t)
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    def window_rgb(self):
        ex = self.last
        if not ex.get("win"):
            return None
        return cv2.cvtColor(crop_window(ex["img"], ex["win"]["box"]), cv2.COLOR_BGR2RGB)

    @staticmethod
    def draw(img, dets, row, out_path):
        col = {"test_cassette": (0, 200, 0), "result_window": (0, 0, 255), "sample_well": (200, 200, 0),
               "barcode": (255, 140, 0), "handwritten_id": (0, 140, 255)}
        im = img.copy()
        t = max(2, im.shape[1] // 400)
        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d["box"]]
            cv2.rectangle(im, (x1, y1), (x2, y2), col.get(d["cls"], (255, 255, 255)), t)
        cv2.putText(im, f"{row['call']}: {row['pattern']}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, im.shape[1] / 900, (0, 0, 255), t)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cv2.imwrite(out_path, im)


ID_REASON = {"REVIEW_BARCODE_UNCONFIRMED": "specimen ID: barcode not confirmed by handwriting", "REVIEW_HANDWRITING_UNSURE": "specimen ID: handwriting unsure and no barcode", "NO_ID": "specimen ID: none found"}


def final_result(row):
    reasons = []
    d = row["decision"]
    if row["call"] == "No window found":
        reasons.append("no result window found")
    elif d == "Review":
        p = row.get("cnn_p")
        if p == p and p is not None and 0.35 <= p <= 0.65:
            reasons.append("image model unsure")
        elif row.get("decision_rule") == "Review":
            reasons.append("faint or unclear line")
        elif row.get("call_rule") and row.get("call_rule") != row.get("call"):
            reasons.append("two line readers disagree")
        else:
            reasons.append("line result not clear")
    if "glare or overexposed window" in row.get("quality_note", ""):
        reasons.append("glare or overexposed window")
    if "control line found near the strip edge" in row["flag"]:
        reasons.append("control line near the strip edge")
    if row["n_cards"] > 1:
        reasons.append("several cards in the photo")
    if not row["id_decision"].startswith(("AUTO", "BARCODE")):
        reasons.append(ID_REASON.get(row["id_decision"], "specimen ID not verified"))
    if d == "Invalid" and row["call"] != "No window found":
        ink = row.get("win_ink")
        if ink == ink and ink is not None and ink >= INK_MAX:
            return "Review", "; ".join(["control line not found, handwriting over the window: check the card"] + reasons)
        return "Invalid", "; ".join(["no control line"] + reasons)
    if reasons:
        return "Review", "; ".join(reasons)
    return d, "line result clear and specimen ID verified"


def evaluate(df, gt_path):
    gt = pd.read_csv(gt_path, encoding="utf-8-sig")
    gt = gt.rename(columns={"ground_truth_label": "truth"})[["file", "truth"]]
    res = df.merge(gt, on="file", how="left")
    n = len(res)
    rel = res[res.final_result.isin(["Positive", "Negative"])]
    right = int((rel.final_result == rel.truth).sum())
    print("images:", n)
    print("one final result per photo (line reading and specimen ID must both pass):")
    print(res.final_result.value_counts().to_string())
    print("released as Positive/Negative: %d of %d   correct: %d of %d (%.1f%%)" % (len(rel), n, right, len(rel), 100 * right / len(rel) if len(rel) else 0))
    print(pd.crosstab(res.truth, res.final_result))
    rv = res[res.final_result == "Review"]
    if len(rv):
        print("reasons for review:")
        for r, c in rv.final_reason.str.split("; ").explode().value_counts().items():
            print("   %2d  %s" % (c, r))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="typhidot_results.csv")
    ap.add_argument("--truth")
    ap.add_argument("--draw")
    ap.add_argument("--trocr", action="store_true")
    ap.add_argument("--crnn", action="store_true")
    ap.add_argument("--cnn", action="store_true")
    ap.add_argument("--trocr_path", default="microsoft/trocr-base-handwritten")
    a = ap.parse_args()
    pipe = TyphidotPipeline(a.weights, use_trocr=a.trocr, trocr_path=a.trocr_path, hw_backend="crnn" if a.crnn else None, line_backend="cnn" if a.cnn else None)
    files = sorted(p for p in glob.glob(os.path.join(a.images, "**", "*"), recursive=True) if p.lower().endswith(IMG_EXT))
    assert files, f"no images in {a.images}"
    df = pd.DataFrame([pipe.process(p, a.draw) for p in files])
    df.to_csv(a.out, index=False)
    if a.truth:
        evaluate(df, a.truth).to_csv(a.out, index=False)
    print("saved", a.out)
