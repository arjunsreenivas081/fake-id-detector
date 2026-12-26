"""Small helpers shared by the generator and the detector."""
import hashlib
import hmac
import re

import cv2
import numpy as np

from . import config as C


# ---------- perceptual hash of the card photo (DCT pHash, 64 bit) ----------
def phash(img_bgr: np.ndarray) -> str:
    g = img_bgr if img_bgr.ndim == 2 else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    d = cv2.dct(g)[:8, :8].flatten()
    bits = d[1:] > np.median(d[1:])             # drop DC term -> 63 bits
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return f"{v:016X}"


def hamming_hex(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


# ---------- signed QR payload ----------
def _sig(body: str) -> str:
    return hmac.new(C.SECRET, body.encode(), hashlib.sha256).hexdigest()[:12].upper()


def make_payload(roll: str, name: str, valid: str, photo_hash: str, secret_ok: bool = True) -> str:
    """valid is 'MM/YYYY'. Payload is upper-case so the QR can use compact alphanumeric mode."""
    body = "/".join([C.PREFIX, roll, name.upper(), valid.replace("/", "-"), photo_hash.upper()])
    sig = _sig(body) if secret_ok else _sig(body + "forged")
    return f"{body}/{sig}"


def parse_payload(text: str):
    """Returns (fields_dict | None, signature_ok: bool)."""
    parts = text.strip().split("/")
    if len(parts) != 6 or parts[0] != C.PREFIX:
        return None, False
    prefix, roll, name, valid, ph, sig = parts
    if not re.fullmatch(r"[0-9A-F]{16}", ph):
        return None, False
    body = "/".join(parts[:5])
    ok = hmac.compare_digest(_sig(body), sig)
    return {"roll": roll, "name": name, "valid": valid.replace("-", "/"), "photo_hash": ph}, ok


# ---------- text normalisation / similarity ----------
_CONFUSE = str.maketrans({"O": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2"})


def norm_name(s: str) -> str:
    return re.sub(r"[^A-Z ]", "", s.upper()).strip()


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    return 1 - edit_distance(a, b) / max(len(a), len(b), 1)
