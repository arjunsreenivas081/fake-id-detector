"""End-to-end analysis: image -> verdict + reasons + annotated card."""
from __future__ import annotations

import io
import time

import cv2
import numpy as np
from PIL import Image

from . import checks as K, config as C

COLORS = {"pass": (80, 170, 60), "warn": (0, 150, 255), "fail": (40, 40, 220), "skip": (150, 150, 150)}


def decode_image(data: bytes):
    """bytes -> (BGR image, exif)."""
    pil = Image.open(io.BytesIO(data))
    exif = pil.getexif()
    from PIL import ImageOps
    pil = ImageOps.exif_transpose(pil).convert("RGB")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR), exif


def combine(checks):
    p = 1.0
    for c in checks:
        if c.status != "skip":
            p *= 1 - min(1.0, c.risk) * c.weight
    return 1 - p


# evidence that becomes unreliable when the image is blurry / low quality
BLUR_SENSITIVE = {"quality", "qr", "format", "match", "texture", "band", "typography", "photo_hash", "face", "recapture"}


def verdict_from(checks, risk, blur=0.0, misaligned=False):
    qr = next((c for c in checks if c.id == "qr"), None)
    crit = [c for c in checks if c.critical and c.status == "fail"]
    notes = []
    if crit:
        return "Fake", notes
    flagged = [c for c in checks if c.status in ("warn", "fail")]
    if risk >= C.FAKE_AT:
        if blur > 0.6 and all(c.id in BLUR_SENSITIVE and not c.data.get("missing") for c in flagged):
            notes.append("The image is too blurry to verify security features. This is not proof of forgery - please rescan or retake the photo.")
            return "Suspicious", notes
        if misaligned:
            notes.append("The card outline could not be located reliably, so layout-based checks are unreliable. Retake the photo flat on a plain background.")
            return "Suspicious", notes
        return "Fake", notes
    if risk >= C.SUSPICIOUS_AT:
        return "Suspicious", notes
    if not qr or qr.status != "pass":
        notes.append("Everything checked looks normal, but the signed QR code could not be verified, so the card cannot be confirmed as genuine.")
        return "Suspicious", notes
    return "Genuine", notes


def annotate(card, checks):
    img = card.copy()
    want = {}
    for c in checks:
        if c.status in ("warn", "fail"):
            for r in c.regions:
                if r in C.REGIONS:
                    prev = want.get(r)
                    if prev is None or (c.status == "fail"):
                        want[r] = (c.status, c.title)
    for r, (st, title) in want.items():
        x0, y0, x1, y1 = C.REGIONS[r]
        cv2.rectangle(img, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), COLORS[st], 3)
        (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = y0 - 6 if y0 > 24 else y1 + th + 8
        cv2.rectangle(img, (x0 - 3, ty - th - 4), (x0 + tw + 3, ty + 4), COLORS[st], -1)
        cv2.putText(img, title, (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def draw_outline(original, quad, verdict):
    img = original.copy()
    col = {"Genuine": (80, 170, 60), "Suspicious": (0, 150, 255), "Fake": (40, 40, 220)}[verdict]
    cv2.polylines(img, [quad.astype(np.int32)], True, col, max(3, img.shape[1] // 250), cv2.LINE_AA)
    return img


def analyze(data: bytes) -> dict:
    t0 = time.time()
    original, exif = decode_image(data)
    warped, quad, info = __import__("idcheck.geometry", fromlist=["x"]).find_card(original)
    card = K.white_balance(warped)

    qc, blur = K.check_quality(info, card)
    q = 1 - blur                                   # reliability of fine-detail evidence
    qr_check, qr = K.check_qr(card, original)

    rec = K.check_recapture(card)
    cs = [qc, K.check_template(card), K.check_seal(card), K.check_band(card, q), qr_check]
    fields, raw = K.read_fields(card)
    fc = K.check_fields(fields, qr)
    fmt_ok = all(c.status == "pass" for c in fc if c.id == "format")
    if blur > 0.5:                                   # OCR is unreliable on blurry text: don't convict on small diffs
        for c in fc:
            if c.status == "fail" and (not fmt_ok or c.data.get("name_sim", 0) >= 0.55):
                c.status, c.critical, c.risk = "warn", False, min(c.risk, 0.5)
                c.detail += " (OCR may be unreliable because the image is blurry.)"
    cs += fc
    cs.append(K.check_expiry(fields, qr))
    cs.append(K.check_typography(card, fields, qr, q))
    cs += K.check_photo(card, qr, q)
    cs += [K.check_texture(card, q, rec.risk), rec, K.check_metadata(exif)]

    if info.get("align_err", 0) > 0.8:
        cs.append(K.Check("alignment", "Card outline", "warn", 0.35, 0.5,
                          "The card edges could not be located reliably (partly out of frame, cluttered background or low contrast). Retake the photo.",
                          data={"align_err": round(info["align_err"], 2)}))
    risk = combine(cs)
    verdict, notes = verdict_from(cs, risk, blur, info.get("align_err", 0) > 0.8)
    order = {"fail": 0, "warn": 1, "pass": 2, "skip": 3}
    flagged = sorted([c for c in cs if c.status in ("fail", "warn")], key=lambda c: (order[c.status], -c.risk))
    reasons = [{"severity": c.status, "title": c.title, "text": c.detail} for c in flagged]
    if notes and verdict == "Suspicious" and not flagged:
        reasons = [{"severity": "warn", "title": "Not verified", "text": n} for n in notes]
    passed = [{"title": c.title, "text": c.detail} for c in cs if c.status == "pass"]
    if verdict == "Genuine":
        reasons = []
    return {
        "verdict": verdict, "risk": round(risk, 3), "authenticity": round(1 - risk, 3),
        "reasons": reasons, "passed": passed, "checks": [c.to_dict() for c in cs],
        "fields": {"ocr": fields, "qr": qr}, "ocr_engine": K.ocr.engine_name(),
        "seconds": round(time.time() - t0, 2),
        "images": {"outline": draw_outline(original, quad, verdict), "card": annotate(card, cs), "rectified": warped},
    }
