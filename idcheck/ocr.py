"""OCR for the four printed fields. Prefers Tesseract (fast) and falls back to RapidOCR (pip-only)."""
import re
import shutil

import cv2
import numpy as np

from . import config as C

_ENGINE = None

WHITELIST = {
    "name": "ABCDEFGHIJKLMNOPQRSTUVWXYZ .",
    "roll": "GITCSEMOLN0123456789",
    "dept": "ABCDEFGHIJKLMNOPQRSTUVWXYZ .&",
    "valid": "0123456789/",
}


def engine_name() -> str:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = ("tesseract", None)
        try:
            import pytesseract  # noqa
            if shutil.which("tesseract") is None:
                raise ImportError
        except ImportError:
            try:
                from rapidocr_onnxruntime import RapidOCR
                _ENGINE = ("rapidocr", RapidOCR())
            except Exception:
                _ENGINE = ("none", None)
    return _ENGINE[0]


def _prep(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    g = cv2.resize(g, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    g = cv2.copyMakeBorder(g, 12, 12, 12, 12, cv2.BORDER_REPLICATE)
    return g


def read_field(card: np.ndarray, field: str) -> str:
    eng = engine_name()
    if eng == "none":
        return ""
    x0, y0, x1, y1 = C.REGIONS[field]
    crop = card[max(y0 - 3, 0):y1 + 3, max(x0 - 3, 0):x1 + 3]
    g = _prep(crop)
    if eng == "tesseract":
        import pytesseract
        cfg = f"--psm 7 -c tessedit_char_whitelist='{WHITELIST[field]}'"
        txt = pytesseract.image_to_string(g, config=cfg)
    else:
        res, _ = _ENGINE[1](cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
        txt = " ".join(r[1] for r in res) if res else ""
    return re.sub(r"\s+", " ", txt).strip().upper()


_D2L = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G"}
_L2D = {"O": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2", "G": "6", "Q": "0", "D": "0"}


def clean_roll(s: str) -> str:
    """Repair typical OCR confusions using the known GITyyDDnnnn structure."""
    s = re.sub(r"[^A-Z0-9]", "", s.upper())
    if len(s) == 12:                                   # spurious extra glyph: try dropping each char
        order = sorted(range(12), key=lambda i: (s[i] not in "1IL", -i))   # drop look-alike glyphs first
        for i in order:
            cand = clean_roll(s[:i] + s[i + 1:])
            if re.fullmatch(C.ROLL_RE, cand):
                return cand
    if len(s) != 11:
        return s
    out = []
    for i, ch in enumerate(s):
        if i in (3, 4, 7, 8, 9, 10):
            ch = _L2D.get(ch, ch)
        elif i in (0, 1, 2, 5, 6):
            ch = _D2L.get(ch, ch)
        out.append(ch)
    return "".join(out)


def clean_date(s: str) -> str:
    s = s.upper().replace("O", "0").replace(" ", "")
    m = re.search(r"(\d{2})/?(\d{4})", s)
    return f"{m.group(1)}/{m.group(2)}" if m else s
