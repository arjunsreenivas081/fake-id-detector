"""Individual forensic / consistency checks. Each returns a Check."""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config as C, ocr, utils
from .template import reference_card, render_value_mask


@dataclass
class Check:
    id: str
    title: str
    status: str                 # pass | warn | fail | skip
    risk: float                 # 0 (clean) .. 1 (strong evidence of forgery)
    weight: float
    detail: str
    regions: list = field(default_factory=list)   # region names to highlight
    critical: bool = False       # a fail on its own forces "Fake"
    data: dict = field(default_factory=dict)

    def to_dict(self):
        return {"id": self.id, "title": self.title, "status": self.status, "risk": round(self.risk, 3),
                "weight": self.weight, "detail": self.detail, "regions": self.regions,
                "critical": self.critical, "data": self.data}


def _crop(img, name, pad=0):
    x0, y0, x1, y1 = C.REGIONS[name]
    return img[max(y0 - pad, 0):y1 + pad, max(x0 - pad, 0):x1 + pad]


def _lab(img_bgr):
    return cv2.cvtColor(img_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def _delta_e(a_bgr, b_bgr):
    la, lb = _lab(a_bgr).reshape(-1, 3), _lab(b_bgr).reshape(-1, 3)
    d = np.median(la, 0) - np.median(lb, 0)
    return float(np.sqrt((0.4 * d[0]) ** 2 + d[1] ** 2 + d[2] ** 2))


def _scale(x, lo, hi):
    """0 at lo, 1 at hi."""
    return float(np.clip((x - lo) / (hi - lo), 0, 1))


def white_balance(card):
    ref = reference_card()
    reg = (400, 124, 640, 150)
    a = card[reg[1]:reg[3], reg[0]:reg[2]].reshape(-1, 3)
    b = ref[reg[1]:reg[3], reg[0]:reg[2]].reshape(-1, 3)
    gain = np.clip(np.median(b, 0) / np.maximum(np.median(a, 0), 1), 0.6, 1.7)
    return np.clip(card.astype(np.float32) * gain, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ quality / geometry
def sharpness(card):
    g = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    x0, y0, x1, y1 = 140, 24, 830, 60                   # header title text
    return float(cv2.Laplacian(g[y0:y1, x0:x1], cv2.CV_32F).var())


def check_quality(info, card):
    s = sharpness(card)
    blur = 1 - _scale(s, 250, 1100)                    # calibrated on the samples
    width = info.get("card_px_width", 0)
    notes, risk = [], 0.0
    if not info.get("card_found", True):
        return Check("quality", "Image quality", "warn", 0.6, 0.6,
                     "No card outline could be found in the image - the whole frame was analysed, so results are unreliable. Retake the photo on a plain background.",
                     data={"sharpness": s}), 0.0
    if width < 520:
        notes.append(f"card is only {int(width)} px wide")
        risk = max(risk, 0.35)
    if blur > 0.5:
        notes.append("image is blurry, fine security features cannot be verified")
        risk = max(risk, 0.2 + 0.4 * blur)
    status = "pass" if risk < 0.2 else "warn"
    detail = "Image sharp enough for analysis." if not notes else "; ".join(notes).capitalize() + ". Rescan or retake the photo."
    return Check("quality", "Image quality", status, risk, 0.6, detail, data={"sharpness": round(s, 1), "blur": round(blur, 2)}), blur


# ------------------------------------------------------------------ template / security features
def check_template(card):
    ref = reference_card()
    wb = card
    h = _delta_e(_crop(wb, "header_flat"), _crop(ref, "header_flat"))
    f = _delta_e(wb[503:510, 10:846], ref[503:510, 10:846])
    # logo structure
    rg = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
    cg = cv2.GaussianBlur(cv2.cvtColor(wb, cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
    x0, y0, x1, y1 = C.REGIONS["logo"]
    tpl = rg[y0 + 6:y1 - 6, x0 + 6:x1 - 6]
    win = cg[y0 - 8:y1 + 8, x0 - 8:x1 + 8]
    logo = float(cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED).max())
    risk = max(_scale(h, 12, 28), _scale(f, 12, 28), _scale(0.75 - logo, 0.0, 0.45))
    bad = []
    if h > 18: bad.append(f"header colour is off (distance {h:.0f})")
    if f > 18: bad.append(f"footer colour is off (distance {f:.0f})")
    if logo < 0.5: bad.append(f"institute logo does not match (similarity {logo:.2f})")
    status = "fail" if risk > 0.6 else "warn" if risk > 0.3 else "pass"
    detail = ("Card design does not match the official template: " + "; ".join(bad) + ".") if bad else \
        "Header, footer and logo match the official template."
    return Check("template", "Card template", status, risk, 0.9, detail,
                 regions=["header", "footer"] if bad else [], data={"header_dE": round(h, 1), "footer_dE": round(f, 1), "logo_ncc": round(logo, 2)})


def check_seal(card):
    x0, y0, x1, y1 = C.REGIONS["seal"]
    crop = card[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
    r = (xx.shape[1]) / 2
    disk = np.hypot(xx - r, yy - crop.shape[0] / 2) < r * 0.88
    sat = hsv[..., 1][disk]
    hue = hsv[..., 0][disk]
    colourful = sat > 70
    frac = float(colourful.mean())
    bins = np.histogram(hue[colourful], bins=12, range=(0, 180))[0] if colourful.sum() > 50 else np.zeros(12)
    coverage = float((bins > 0.03 * disk.sum()).sum() / 12)
    ok = frac > 0.45 and coverage > 0.6
    risk = max(_scale(0.6 - coverage, 0, 0.5), _scale(0.5 - frac, 0, 0.4))
    return Check("seal", "Colour-shift seal", "pass" if ok else "fail", 0.0 if ok else max(risk, 0.7), 0.6,
                 "Multi-colour security seal present." if ok else
                 f"Security seal is missing or has lost its colours (only {coverage*12:.0f}/12 hues) - typical of photocopies or fake templates.",
                 regions=[] if ok else ["seal"], data={"hue_coverage": round(coverage, 2), "colour_fraction": round(frac, 2)})


def check_band(card, q):
    ref = reference_card()

    def bp(g):
        g = g.astype(np.float32)
        return cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 3.0)
    x0, y0, x1, y1 = C.REGIONS["band"]
    rg = bp(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY))
    cg = bp(cv2.cvtColor(card, cv2.COLOR_BGR2GRAY))
    tpl = rg[y0 + 6:y1 - 6, x0 + 6:x1 - 6]
    win = cg[y0 - 3:y1 + 3, x0 - 6:x1 + 6]
    ncc = float(cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED).max())
    risk = _scale(0.55 - ncc, 0, 0.45) * q
    status = "fail" if risk > 0.6 else "warn" if risk > 0.3 else "pass"
    return Check("band", "Guilloche security band", status, risk, 0.6,
                 "Fine-line guilloche pattern matches the original." if status == "pass" else
                 f"The fine-line security pattern is missing or degraded (match {ncc:.2f}) - consistent with a copy, re-print or fabricated card.",
                 regions=[] if status == "pass" else ["band"], data={"ncc": round(ncc, 2)})


# ------------------------------------------------------------------ QR code
_DET = None


def _decode_qr(card, original):
    global _DET
    if _DET is None:
        _DET = [cv2.QRCodeDetector()]
        if hasattr(cv2, "QRCodeDetectorAruco"):
            _DET.append(cv2.QRCodeDetectorAruco())
    x0, y0, x1, y1 = C.REGIONS["qr"]
    crop = cv2.cvtColor(card[max(y0 - 24, 0):y1 + 24, max(x0 - 24, 0):x1 + 24], cv2.COLOR_BGR2GRAY)
    variants = []
    for k in (1, 2, 3):
        c = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else crop
        variants.append(c)
        variants.append(cv2.createCLAHE(2.0, (4, 4)).apply(c))
        variants.append(cv2.threshold(c, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
        variants.append(cv2.adaptiveThreshold(c, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 8))
    variants.append(cv2.cvtColor(card, cv2.COLOR_BGR2GRAY))
    variants.append(cv2.cvtColor(original, cv2.COLOR_BGR2GRAY))
    for v in variants:
        for d in _DET:
            try:
                s, _, _ = d.detectAndDecode(v)
            except cv2.error:
                continue
            if s:
                return s
    return None


def check_qr(card, original):
    txt = _decode_qr(card, original)
    if txt is None:
        crop = cv2.cvtColor(_crop(card, "qr"), cv2.COLOR_BGR2GRAY)
        blank = crop.std() < 14
        if blank:
            return Check("qr", "QR code", "fail", 0.85, 1.0,
                         "The QR code area is blank - every genuine card carries a signed QR code.",
                         regions=["qr"], data={"missing": 1}), None
        return Check("qr", "QR code", "warn", 0.45, 1.0,
                     "A QR code seems present but could not be read, so the card could not be cryptographically verified. Rescan with better focus/lighting.",
                     regions=["qr"]), None
    fields, ok = utils.parse_payload(txt)
    if fields is None:
        return Check("qr", "QR code", "fail", 0.95, 1.0,
                     "The QR code was not issued by this institute (unknown format).", regions=["qr"], critical=True,
                     data={"raw": txt[:60]}), None
    if not ok:
        return Check("qr", "QR code", "fail", 1.0, 1.0,
                     "The QR code's digital signature is INVALID - its content was not issued by the institute's system.",
                     regions=["qr"], critical=True, data=fields), fields
    return Check("qr", "QR code", "pass", 0.0, 1.0,
                 "QR code decoded and its digital signature is valid.", data=fields), fields


# ------------------------------------------------------------------ OCR + consistency
def read_fields(card):
    raw = {k: ocr.read_field(card, k) for k in C.FIELD_ORDER}
    return {"name": utils.norm_name(raw["name"]), "roll": ocr.clean_roll(raw["roll"]),
            "dept": utils.norm_name(raw["dept"]), "valid": ocr.clean_date(raw["valid"])}, raw


def check_fields(fields, qr):
    if ocr.engine_name() == "none":
        return [Check("ocr", "Printed text", "skip", 0.0, 0.0, "No OCR engine available (install Tesseract or rapidocr-onnxruntime).")]
    out = []
    # format
    problems = []
    if not re.fullmatch(C.ROLL_RE, fields["roll"]): problems.append(f"roll number '{fields['roll']}' is not in the institute format")
    if not re.fullmatch(C.DATE_RE, fields["valid"]): problems.append(f"validity date '{fields['valid']}' is unreadable/invalid")
    if len(fields["name"]) < 3: problems.append("name could not be read")
    out.append(Check("format", "Text format", "warn" if problems else "pass", 0.45 if problems else 0.0, 0.5,
                     ("Printed data looks wrong: " + "; ".join(problems) + ".") if problems else "Roll number, name and date are in the expected format.",
                     regions=["roll", "valid", "name"] if problems else []))
    # QR cross-check
    if qr:
        bad, warn = [], []
        ns = utils.similarity(fields["name"], utils.norm_name(qr["name"]))
        if ns < 0.55: bad.append(f"printed name '{fields['name']}' differs from the signed name '{qr['name']}'")
        elif ns < 0.85: warn.append("name partly differs from the signed record")
        ed = utils.edit_distance(fields["roll"], qr["roll"])
        wf_roll = bool(re.fullmatch(C.ROLL_RE, fields["roll"]))
        if ed >= 2 or (ed == 1 and wf_roll): bad.append(f"printed roll number '{fields['roll']}' differs from signed '{qr['roll']}'")
        elif ed == 1: warn.append(f"roll number differs by one character ('{fields['roll']}' vs signed '{qr['roll']}')")
        if fields["valid"] != qr["valid"]:
            ed = utils.edit_distance(fields["valid"], qr["valid"])
            (bad if ed >= 2 or re.fullmatch(C.DATE_RE, fields["valid"]) else warn).append(f"printed validity '{fields['valid']}' differs from signed '{qr['valid']}'")
        regs = [r for r, t in (("name", ns < 0.85), ("roll", ed >= 1 and utils.edit_distance(fields['roll'], qr['roll']) >= 1),
                               ("valid", fields["valid"] != qr["valid"])) if t]
        if bad:
            out.append(Check("match", "Printed text vs QR record", "fail", 0.95, 1.0,
                             "Printed text was altered after issue: " + "; ".join(bad) + ".", regions=regs, critical=True,
                             data={"name_sim": round(ns, 2)}))
        elif warn:
            out.append(Check("match", "Printed text vs QR record", "warn", 0.6, 1.0,
                             "Small mismatch between printed text and signed record: " + "; ".join(warn) + ".", regions=regs))
        else:
            out.append(Check("match", "Printed text vs QR record", "pass", 0.0, 1.0,
                             "Name, roll number and validity match the signed QR record."))
    return out


def check_expiry(fields, qr):
    v = (qr or {}).get("valid") or fields.get("valid", "")
    m = re.fullmatch(r"(\d{2})/(\d{4})", v or "")
    if not m:
        return Check("expiry", "Validity", "skip", 0.0, 0.0, "Validity date unavailable.")
    mm, yy = int(m.group(1)), int(m.group(2))
    t = dt.date.today()
    if (yy, mm) < (t.year, t.month):
        return Check("expiry", "Validity", "warn", 0.6, 0.7, f"Card expired in {v}.", regions=["valid"])
    return Check("expiry", "Validity", "pass", 0.0, 0.7, f"Card valid until {v}.")


def check_typography(card, fields, qr, q):
    items = []
    if qr:
        items += [("name", utils.norm_name(qr["name"])), ("roll", qr["roll"]), ("valid", qr["valid"])]
    elif ocr.engine_name() != "none":
        items += [("name", fields["name"]), ("roll", fields["roll"]), ("valid", fields["valid"])]
    items = [(k, t) for k, t in items if t]
    if not items:
        return Check("typography", "Font / text rendering", "skip", 0, 0, "Nothing to compare.")
    g = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY).astype(np.float32)
    scores = {}
    for k, t in items:
        x0, y0, x1, y1 = C.REGIONS[k]
        crop = g[y0:y1, x0:x1]
        bg, dk = np.percentile(crop, 90), np.percentile(crop, 3)
        d = np.clip((bg - crop) / max(bg - dk, 20), 0, 1)
        m = cv2.GaussianBlur(render_value_mask(t, k), (0, 0), 0.8)
        dp = cv2.copyMakeBorder(d, 6, 6, 6, 6, cv2.BORDER_REPLICATE)
        scores[k] = float(cv2.matchTemplate(dp, m, cv2.TM_CCOEFF_NORMED).max())
    worst = min(scores, key=scores.get)
    s = scores[worst]
    risk = _scale(0.62 - s, 0, 0.35) * q
    bad = [k for k, v in scores.items() if v < 0.45]
    status = "fail" if risk > 0.6 else "warn" if risk > 0.3 else "pass"
    return Check("typography", "Font / text rendering", status, risk, 0.7,
                 "Printed text uses the institute's font, size and position." if status == "pass" else
                 f"Text in the {', '.join(bad or [worst])} field does not match the institute's typeface/placement (match {s:.2f}) - likely edited with another font.",
                 regions=[] if status == "pass" else (bad or [worst]), data={k: round(v, 2) for k, v in scores.items()})


# ------------------------------------------------------------------ photo
_FACE = None


def check_photo(card, qr, q):
    global _FACE
    if _FACE is None:
        try:
            _FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if _FACE.empty():
                _FACE = False
        except (AttributeError, TypeError, cv2.error):          # e.g. OpenCV 5 build without cascades
            _FACE = False
    out = []
    ph = _crop(card, "photo")
    g = cv2.equalizeHist(cv2.cvtColor(ph, cv2.COLOR_BGR2GRAY))
    if _FACE is False:
        out.append(Check("face", "Photo", "skip", 0.0, 0.0,
                         "Face detector unavailable (install opencv-python-headless==4.10.0.84)."))
        faces = None
    else:
        faces = _FACE.detectMultiScale(g, 1.08, 4, minSize=(50, 50))
    if faces is None:
        pass
    elif len(faces) == 0 and q > 0.5:
        out.append(Check("face", "Photo", "warn", 0.3, 0.4, "No face found in photo area (image may be too blurry).", regions=["photo"]))
    elif len(faces) == 0:
        out.append(Check("face", "Photo", "fail", 0.7, 0.6, "No clear frontal face found in the photo area.", regions=["photo"]))
    else:
        out.append(Check("face", "Photo", "pass", 0.0, 0.6, "A frontal face is present in the photo area."))
    if qr:
        h = utils.phash(ph[6:-6, 6:-6])
        d = utils.hamming_hex(h, qr["photo_hash"])
        risk = _scale(d, 14, 26) * (0.4 + 0.6 * q)
        status = "fail" if risk > 0.6 else "warn" if risk > 0.3 else "pass"
        out.append(Check("photo_hash", "Photo vs enrolled photo", status, risk, 1.0,
                         "Photo matches the enrolled photo fingerprint in the signed QR." if status == "pass" else
                         f"The photo on the card is different from the one enrolled by the institute (fingerprint distance {d}/63) - possible photo swap.",
                         regions=[] if status == "pass" else ["photo"], data={"hamming": d}))
    return out


# ------------------------------------------------------------------ tamper / recapture / metadata
def _mad_std(x):
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def check_texture(card, q, rec_risk=0.0):
    """Patched/overwritten text leaves a background with different noise/texture than its surroundings.
    Each field's blank background is compared with the blank gaps directly above and below it."""
    g = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY).astype(np.float32)
    R = g - cv2.GaussianBlur(g, (0, 0), 4)
    gaps = [(420, 126, 650, 148), (420, 205, 650, 220), (420, 270, 650, 285), (420, 335, 650, 350), (420, 399, 650, 410)]
    gstd = [_mad_std(R[y0:y1, x0:x1]) for x0, y0, x1, y1 in gaps]
    ratios = {}
    for i, k in enumerate(C.FIELD_ORDER):
        x0, y0, x1, y1 = C.REGIONS[k]
        x0, y0, x1, y1 = x0 - 2, y0 - 2, x1 + 2, y1 + 2
        reg = g[y0:y1, x0:x1]
        if (reg >= 250).mean() > 0.2:                      # over-exposed: no texture left to judge
            continue
        bg = np.median(reg)
        text = cv2.dilate((reg < bg - 35).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        vals = R[y0:y1, x0:x1][~text]
        if vals.size < 400:
            continue
        ref = 0.5 * (gstd[i] + gstd[i + 1]) + 1e-3
        ratios[k] = max(_mad_std(vals), 1e-3) / ref
    bad = {k: r for k, r in ratios.items() if r < 0.55 or r > 1.9}
    worst = max((abs(np.log(r)) for r in ratios.values()), default=0)
    risk = _scale(worst, np.log(1.5), np.log(2.6)) * (0.3 + 0.7 * q) * (0.3 if rec_risk > 0.3 else 1.0)
    status = "fail" if risk > 0.6 else "warn" if risk > 0.3 else "pass"
    return Check("texture", "Background texture continuity", status, risk, 0.8,
                 "Background texture and noise are uniform across all text fields." if status == "pass" else
                 f"The background behind the {', '.join(bad) or 'text'} field has different texture/noise than the rest of the card - a sign of patching or overwriting.",
                 regions=[] if status == "pass" else list(bad), data={k: round(float(v), 2) for k, v in ratios.items()})


def check_recapture(card):
    """Photos of screens / re-prints show periodic moire in areas that should be flat colour.
    Measured as the amplitude (grey levels) of the strongest periodic component in the header strip."""
    x0, y0, x1, y1 = C.REGIONS["header_flat"]
    g = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rows = g[0:30, x0:x1].mean(axis=1)
    below = np.where(rows < 110)[0]
    edge = int(below[0]) if below.size and below[0] > 0 else 0           # card top edge if the crop has a margin
    y0 = y0 + edge + 1
    y1 = y0 + 9
    g = (g - cv2.GaussianBlur(g, (0, 0), 5))[y0:y1, x0:x1]               # remove gradients/lighting
    win = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
    F = np.abs(np.fft.fft2(g * win, s=(64, 1024)))
    F[:, :12] = 0; F[:, -12:] = 0; F[:3] = 0; F[-3:] = 0
    amp = float(2 * F.max() / win.sum())
    risk = _scale(amp, 1.0, 1.4)
    status = "fail" if risk > 0.6 else "warn" if risk > 0.3 else "pass"
    return Check("recapture", "Screen / re-capture patterns", status, risk, 0.6,
                 "No moire or pixel-grid patterns detected." if status == "pass" else
                 f"Periodic interference patterns found in flat areas (amplitude {amp:.1f}) - the card may be a photo of a screen or a re-printed copy.",
                 regions=[] if status == "pass" else ["header"], data={"amplitude": round(amp, 2)})


EDITORS = ("photoshop", "gimp", "canva", "pixlr", "paint", "affinity", "picsart", "snapseed", "lightroom", "illustrator", "editor", "figma")


def check_metadata(pil_exif):
    sw = ""
    try:
        sw = str(pil_exif.get(0x0131, "") or "")
    except Exception:
        pass
    if any(e in sw.lower() for e in EDITORS):
        return Check("metadata", "File metadata", "warn", 0.65, 0.6,
                     f"Image file was saved by editing software ({sw}).", data={"software": sw})
    return Check("metadata", "File metadata", "pass", 0.0, 0.6, "No image-editing software traces in the file metadata.")